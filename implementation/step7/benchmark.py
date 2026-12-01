"""Freeze eight seed-0 models, calibrate on a separate split, evaluate a locked test subset."""
import argparse,csv,gc,hashlib,importlib.metadata,json,os,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torchvision import datasets,transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from scipy.optimize import minimize_scalar
import timm
from storage import read_artifact
from data_tools import CORRUPTIONS,MD5


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path=Path(path);tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+'\n');os.replace(tmp,path)


def hash_obj(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(path)+'.tmp')
    with tmp.open('wb') as f:np.savez(f,**arrays)
    os.replace(tmp,path)


def subset_ids(labels,per_class=20,seed=12):
    labels=np.asarray(labels);rng=np.random.default_rng(seed);ids=[]
    if not 1<=per_class<=100:raise ValueError('per_class must be 1..100')
    for c in range(100):
        available=np.flatnonzero(labels==c)
        if len(available)!=100:raise ValueError('Expected 100 official test images per class')
        ids.extend(rng.permutation(available)[:per_class].tolist())
    return np.asarray(sorted(ids),dtype=np.int64)


def nll(logits,labels,temperature):
    z=np.asarray(logits,dtype=np.float64)/temperature;z=z-z.max(1,keepdims=True)
    return float((-z[np.arange(len(labels)),labels]+np.log(np.exp(z).sum(1))).mean())


def fit_temperature(logits,labels):
    result=minimize_scalar(lambda v:nll(logits,labels,np.exp(v)),bounds=(np.log(.05),np.log(20)),method='bounded',options={'xatol':1e-7})
    if not result.success:raise RuntimeError('Temperature fit failed: '+str(result.message))
    candidates=[1.,.05,20.,float(np.exp(result.x))]
    best=min(candidates,key=lambda t:nll(logits,labels,t));temp=float(np.float32(best))
    if nll(logits,labels,temp)>nll(logits,labels,1.)+1e-10:temp=1.
    return dict(temperature=temp,nll_before=nll(logits,labels,1.),nll_after=nll(logits,labels,temp),
                boundary=bool(np.isclose(temp,.05,atol=1e-5) or np.isclose(temp,20.,atol=1e-4)))


class Images(Dataset):
    def __init__(self,array,labels,ids,tf,offset=0):self.array=array;self.labels=labels;self.ids=ids;self.tf=tf;self.offset=offset
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        index=int(self.ids[i]);return self.tf(Image.fromarray(self.array[self.offset+index])),int(self.labels[index])


def infer(model,data,batch,workers):
    values=[];labels=[];model.eval()
    with torch.inference_mode():
        for x,y in DataLoader(data,batch_size=batch,shuffle=False,num_workers=workers,pin_memory=True):
            z=model(x.cuda(non_blocking=True))
            if not torch.isfinite(z).all():raise RuntimeError('Nonfinite inference logits')
            values.append(z.cpu().numpy());labels.append(y.numpy())
    return np.concatenate(values),np.concatenate(labels)


def load_model(path):
    state,metadata=read_artifact(path);name=metadata['extra']['model_name']
    model=timm.create_model(name,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda().eval()
    model.load_state_dict({n:torch.from_numpy(v.copy()) for n,v in state.items()});return model


def source_artifacts(root,seed):
    base=root/'baseline_exports'/f'seed_{seed}';rec=root/'pruning_recovery'/f'seed_{seed}';rgp=root/'rgp_development'/f'seed_{seed}';students=root/'student_runs'/f'seed_{seed}'
    s3=json.loads((base/'step3_summary.json').read_text());sr=json.loads((rec/'recovery_summary.json').read_text());sp=json.loads((students/'paired_summary.json').read_text());sg=json.loads((rgp/'step6_summary.json').read_text())
    if sg['protocol']['protocol']!='post_recovery_forward_only_reallocation_v1':raise RuntimeError('Expected documented revised RGP protocol')
    if sr['status']!='GLOBAL_PRUNING_RECOVERY_COMPLETE' or sp['status']!='PAIRED_STUDENTS_COMPLETE':raise RuntimeError('Training stages incomplete')
    entries={'dense':s3['dense'],'global_pruning':sr['recovered_export'],'ptq':s3['ptq'],
             'ce_tiny':sp['ce']['export'],'kd_tiny':sp['kd']['export'],
             'rgp':sg['arms']['rgp']['export'],'clean_control':sg['arms']['clean']['export'],'random_control':sg['arms']['random']['export']}
    out={}
    for name,entry in entries.items():
        path=Path(entry['path'])
        if not path.exists() or sha(path)!=entry['sha256']:raise RuntimeError('Artifact changed/missing: '+name)
        out[name]=dict(path=str(path),sha256=entry['sha256'],storage_bytes=path.stat().st_size,
                       matched='reference' if name=='dense' else str(bool(entry.get('matched',False))).lower())
    return out,sg['protocol']


def check_saved(path,ids,labels,artifact_sha,lock_sha):
    with np.load(path,allow_pickle=False) as d:
        if d['logits'].shape!=(len(ids),100) or not np.isfinite(d['logits']).all():raise RuntimeError('Invalid cached logits: '+str(path))
        if not np.array_equal(d['ids'],ids) or not np.array_equal(d['labels'],labels):raise RuntimeError('Cached labels/IDs changed')
        if str(d['artifact_sha256'].item())!=artifact_sha or str(d['lock_sha256'].item())!=lock_sha:raise RuntimeError('Cached logits belong to another model/protocol')


def write_manifest(path,rows):
    tmp=Path(str(path)+'.tmp')
    fields=['path','model','seed','condition','severity','storage_bytes','matched','temperature']
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def main(a):
    if not torch.cuda.is_available():raise RuntimeError('Use GPU for benchmark inference; later analysis is CPU-only')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(a.root);arrays=Path(a.arrays);out=root/'final_evaluation'/f'seed_{a.seed}';out.mkdir(parents=True,exist_ok=True)
    versions={p:importlib.metadata.version(p) for p in ('torch','torchvision','timm','numpy','Pillow')}
    teacher_cfg=json.loads((root/'teacher_runs'/f'seed_{a.seed}'/'config.json').read_text())
    if versions!=teacher_cfg['versions']:raise RuntimeError('Use the teacher recorded environment')
    split_path=root/'manifests'/'cifar100_split_seed12.json'
    if sha(split_path)!=teacher_cfg['split_sha256']:raise RuntimeError('Training/development split changed')
    split=json.loads(split_path.read_text());artifacts,rgp_protocol=source_artifacts(root,a.seed)
    clean=datasets.CIFAR100(str(root/'data'),train=False,download=False)
    if clean.classes!=json.loads((root/'manifests'/'classes.json').read_text()):raise RuntimeError('Class order changed')
    official_labels=np.asarray(clean.targets,dtype=np.int64);ids=subset_ids(official_labels,a.per_class,12)
    y=official_labels[ids]
    if not (arrays/'verified_archive.json').exists() or json.loads((arrays/'verified_archive.json').read_text())['md5']!=MD5:raise RuntimeError('Run official dataset preparation/checksum first')
    corruption_labels=np.load(arrays/'labels.npy',allow_pickle=False)
    if corruption_labels.shape==(10000,):
        if not np.array_equal(corruption_labels,official_labels):raise RuntimeError('Corruption label order differs from clean test')
    elif corruption_labels.shape==(50000,):
        if not all(np.array_equal(corruption_labels[s*10000:(s+1)*10000],official_labels) for s in range(5)):raise RuntimeError('Corruption label blocks differ from clean test order')
    else:raise RuntimeError('Unexpected corruption labels shape')
    for c in CORRUPTIONS:
        array=np.load(arrays/(c+'.npy'),mmap_mode='r',allow_pickle=False)
        if array.shape!=(50000,32,32,3) or array.dtype!=np.uint8:raise RuntimeError('Unexpected corruption array: '+c)
        del array
    plan=dict(protocol='locked_cifar100c_evaluation_v1',seed=a.seed,test_scope='full' if a.per_class==100 else 'class_balanced_subset',
        test_images=len(ids),per_class=a.per_class,subset_seed=12,test_ids=ids.tolist(),test_labels_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        artifacts=artifacts,training_split_sha256=sha(split_path),rgp_protocol=rgp_protocol,
        corruptions=list(CORRUPTIONS),severities=[1,2,3,4,5],heldout=list(CORRUPTIONS[7:]),
        metric_rule='macro-average separately calculated conditions; 15 right-closed ECE bins; unnormalized Brier; discrete AURC',
        versions=versions,scipy_version=importlib.metadata.version('scipy'),batch=a.batch,workers=a.workers,
        code_sha256=sha(__file__),archive_md5=MD5,temperature_fit='development-only clean training partition of 1500 images; logT bounded [.05,20]; not an independent test calibration split; no test fitting')
    lock=out/'EXPERIMENT_LOCK.json'
    if lock.exists():
        if json.loads(lock.read_text())!=plan:raise RuntimeError('Experiment already locked with another configuration. Do not change scope/models after test inspection.')
    else:save(lock,plan)
    print(f'EXPERIMENT LOCKED: {len(artifacts)} models, seed{a.seed}, {len(ids)} images/condition, all75 corruption conditions.',flush=True)
    tf=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    development=datasets.CIFAR100(str(root/'data'),train=True,download=False);temp_ids=np.asarray(split['temperature'])
    temp_labels=np.asarray(development.targets)[temp_ids];temperatures={};cal_dir=out/'calibration';cal_dir.mkdir(exist_ok=True)
    # Fit all temperatures BEFORE any test-model forward pass.
    for name,entry in artifacts.items():
        record_path=cal_dir/(name+'.json');prediction_path=cal_dir/(name+'_logits.npz');tfile=cal_dir/(name+'.f32')
        if record_path.exists():
            record=json.loads(record_path.read_text())
            if record['artifact_sha256']!=entry['sha256'] or record['training_split_sha256']!=sha(split_path) or record.get('calibration_ids_sha256')!=hashlib.sha256(temp_ids.tobytes()).hexdigest() or record.get('logits_sha256')!=sha(prediction_path) or record.get('temperature_file_sha256')!=sha(tfile):raise RuntimeError('Calibration parent/files changed')
            if not prediction_path.exists() or sha(prediction_path)!=record['logits_sha256'] or not tfile.exists() or sha(tfile)!=record['temperature_file_sha256']:raise RuntimeError('Cached calibration files changed')
        else:
            print('Fitting clean temperature:',name,flush=True);model=load_model(entry['path'])
            z,labels=infer(model,Images(development.data,np.asarray(development.targets),temp_ids,tf),a.batch,a.workers)
            if not np.array_equal(labels,temp_labels):raise RuntimeError('Temperature label order mismatch')
            fit=fit_temperature(z,labels);np.asarray([fit['temperature']],dtype=np.float32).tofile(tfile)
            save_npz(prediction_path,logits=z,labels=labels,ids=temp_ids)
            record=dict(**fit,artifact_sha256=entry['sha256'],training_split_sha256=sha(split_path),calibration_ids_sha256=hashlib.sha256(temp_ids.tobytes()).hexdigest(),
                logits_sha256=sha(prediction_path),temperature_file_sha256=sha(tfile),fit_n=len(temp_ids),calibration_partition='training_manifest_temperature_partition_development_only')
            save(record_path,record);del model;gc.collect();torch.cuda.empty_cache()
        temperatures[name]=record
    calibration_lock=out/'TEMPERATURE_LOCK.json'
    if calibration_lock.exists() and json.loads(calibration_lock.read_text())!=temperatures:raise RuntimeError('Frozen temperatures changed')
    save(calibration_lock,temperatures);lock_sha=hash_obj(dict(experiment=plan,temperatures=temperatures))
    raw_rows=[];scaled_rows=[];conditions=[('clean',0)]+[(c,s) for c in CORRUPTIONS for s in range(1,6)]
    started=time.perf_counter();new_count=0
    for name,entry in artifacts.items():
        print('BENCHMARK MODEL:',name,flush=True);model=None
        for condition,severity in conditions:
            relative=Path('logits')/name/f'{condition}_{severity}.npz';path=out/relative
            if path.exists():check_saved(path,ids,y,entry['sha256'],lock_sha)
            else:
                if model is None:model=load_model(entry['path'])
                if condition=='clean':data=Images(clean.data,official_labels,ids,tf)
                else:
                    array=np.load(arrays/(condition+'.npy'),mmap_mode='r',allow_pickle=False)
                    data=Images(array,official_labels,ids,tf,offset=(severity-1)*10000)
                z,labels=infer(model,data,a.batch,a.workers)
                if not np.array_equal(labels,y):raise RuntimeError('Test labels changed')
                save_npz(path,logits=z,labels=labels,ids=ids,artifact_sha256=np.asarray(entry['sha256']),lock_sha256=np.asarray(lock_sha))
                new_count+=1
            row=dict(path=str(relative),model=name,seed=a.seed,condition=condition,severity=severity,
                     storage_bytes=entry['storage_bytes'],matched=entry['matched'],temperature=1.)
            raw_rows.append(row);scaled_rows.append(dict(row,temperature=temperatures[name]['temperature'],storage_bytes=entry['storage_bytes']+4))
            write_manifest(out/'raw_manifest.csv',raw_rows);write_manifest(out/'scaled_manifest.csv',scaled_rows)
            print(f'  saved/verified {condition} severity{severity} ({len(raw_rows)}/{len(artifacts)*76})',flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    summary=dict(status='LOCKED_BENCHMARK_INFERENCE_COMPLETE',gpu=torch.cuda.get_device_name(0),seed=a.seed,model_count=len(artifacts),
        images_per_condition=len(ids),test_scope=plan['test_scope'],corruption_conditions=75,
        total_model_conditions=len(raw_rows),new_conditions_this_execution=new_count,
        inference_seconds_this_execution=time.perf_counter()-started,
        temperatures={name:r['temperature'] for name,r in temperatures.items()},lock_sha256=lock_sha,
        official_test_evaluated=True,raw_manifest=str(out/'raw_manifest.csv'),scaled_manifest=str(out/'scaled_manifest.csv'),
        next_step='Run CPU analysis to generate actual tables/plots. Do not change selected models/method from these test scores.')
    save(out/'inference_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--arrays',default='/content/cifar100c')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--per-class',type=int,default=20);p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();main(a)
