"""Development-only post-recovery RGP pilot: fixed budget, no extra training, no test use."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import datasets,transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from PIL import Image
import timm
from storage import write_artifact,read_artifact
from allocation_search import search

NAME='deit_small_patch16_224.fb_in1k'
PROTOCOL='post_recovery_forward_only_reallocation_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()


def save(path,obj):
    path=Path(path);tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n');os.replace(tmp,path)


class ArrayImages(Dataset):
    def __init__(self,images,labels,tf):self.images=images;self.labels=labels;self.tf=tf
    def __len__(self):return len(self.labels)
    def __getitem__(self,i):return self.tf(Image.fromarray(self.images[i])),int(self.labels[i])


def main(a):
    if not torch.cuda.is_available():raise RuntimeError('GPU needed for candidate probing; results-reading cell can run on CPU')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(a.root);seed=a.seed;base=root/'baseline_exports'/f'seed_{seed}';rec=root/'pruning_recovery'/f'seed_{seed}';td=root/'teacher_runs'/f'seed_{seed}'
    rs=json.loads((rec/'recovery_summary.json').read_text());ts=json.loads((td/'training_summary.json').read_text());s3=json.loads((base/'step3_summary.json').read_text())
    if rs['status']!='GLOBAL_PRUNING_RECOVERY_COMPLETE' or not rs['reload_logits_verified']:raise RuntimeError('Complete verified global recovery first')
    if not rs['recovered_export']['matched']:raise RuntimeError('Recovered baseline must satisfy the fixed storage budget')
    teacher_path=td/'best.pt';recover_path=rec/'best.pt'
    if sha(teacher_path)!=ts['best_checkpoint_sha256'] or sha(recover_path)!=rs['best_checkpoint_sha256']:raise RuntimeError('Parent checkpoint hash changed')
    teacher=torch.load(teacher_path,map_location='cpu',weights_only=False);recovered=torch.load(recover_path,map_location='cpu',weights_only=False)
    if recovered.get('kind')!='global_pruning_selected_weights':raise RuntimeError('Wrong recovered checkpoint kind')
    versions={p:importlib.metadata.version(p) for p in ('torch','torchvision','timm','numpy','Pillow')}
    if versions!=teacher['config']['versions']:raise RuntimeError('Use recorded teacher environment')
    if recovered['config']['teacher_sha256']!=ts['best_checkpoint_sha256']:raise RuntimeError('Recovery used another teacher')
    out=root/'rgp_development'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    protocol=dict(protocol=PROTOCOL,seed=seed,batch=a.batch,workers=a.workers,code_sha256=sha(__file__),helper_sha256=sha(Path(__file__).with_name('allocation_search.py')),teacher_sha256=sha(teacher_path),recovered_checkpoint_sha256=sha(recover_path),
        version_note='Replaces the earlier pre-recovery search plan; do not mix the two protocols in the paper.',
        training='All three searched arms reuse the same ten-epoch global-recovery parent; no further updates.',
        weight_pool='Recovered values for initial survivors; original dense-teacher values for initially masked weights; other tensors remain recovered.',
        ranking='Original dense-teacher absolute magnitude, deterministic tensor-name/flattened-index ties within each block.',
        objective='RGP worst seven-condition Brier; clean-only clean Brier; random feasible scheduled swaps.',
        floor='Recovered baseline clean search500 accuracy minus one percentage point; fixed from initial parent.',
        capacity='Available nonzero entries in the fixed candidate value pool; actual exported nonzeros audited.',
        groups='clean + noise sigma .03/.06/.09 + blur sigma .5/1/1.5 with 7-pixel reflect kernel; native32 uint8 transforms before resize',
        versions=versions,official_test_evaluated=False)
    if (out/'step6_summary.json').exists():
        prior=json.loads((out/'step6_summary.json').read_text())
        if prior['protocol']!=protocol:raise RuntimeError('Existing development run uses a different protocol')
        for arm in ('rgp','clean','random'):
            x=prior['arms'][arm]['export']
            if not Path(x['path']).exists() or sha(x['path'])!=x['sha256']:raise RuntimeError('Completed allocation export changed')
        print(json.dumps(prior,indent=2),flush=True);return
    if (out/'PROTOCOL_REVISION.json').exists() and json.loads((out/'PROTOCOL_REVISION.json').read_text())!=protocol:raise RuntimeError('Protocol/code changed inside an existing development run; preserve it and use a documented new run version')
    save(out/'PROTOCOL_REVISION.json',protocol)
    names=sorted(recovered['masks']);initial_masks={n:t.numpy().astype(bool) for n,t in recovered['masks'].items()}
    rec_state={n:t.numpy().copy() for n,t in recovered['model'].items()};teacher_state={n:t.numpy().copy() for n,t in teacher['model'].items()}
    if len(names)!=48:raise RuntimeError('Expected 48 prunable attention/MLP matrices')
    pool={n:w.copy() for n,w in rec_state.items()}
    for n in names:pool[n]=np.where(initial_masks[n],rec_state[n],teacher_state[n]).astype(np.float32)
    blocks={};capacity=[];counts=[];rank={};pool_flat={}
    for l in range(12):
        block_names=[n for n in names if n.startswith(f'blocks.{l}.')];blocks[l]=block_names
        importance=np.concatenate([np.abs(teacher_state[n]).ravel() for n in block_names])
        values=np.concatenate([pool[n].ravel() for n in block_names]);pool_flat[l]=values
        available=values!=0
        # Exclude exact-zero pool entries so selected mask counts equal actual exported nonzeros.
        rank[l]=np.argsort(np.where(available,-importance,np.inf),kind='stable')
        capacity.append(int(available.sum()));counts.append(sum(int(initial_masks[n].sum()) for n in block_names))
    k=sum(counts);p=sum(pool[n].size for n in names);delta=max(1,int(.001*p))
    if k!=recovered['k']:raise RuntimeError('Recovered survivor count mismatch')
    def state_for(allocation):
        if sum(allocation)!=k:raise RuntimeError('Candidate survivor sum changed')
        state={n:w for n,w in rec_state.items()}
        for l in range(12):
            count=int(allocation[l])
            if not 0<=count<=capacity[l]:raise RuntimeError('Invalid block count')
            mask=np.zeros(len(pool_flat[l]),dtype=bool);mask[rank[l][:count]]=True;start=0
            for n in blocks[l]:
                size=pool[n].size;state[n]=np.where(mask[start:start+size].reshape(pool[n].shape),pool[n],np.float32(0));start+=size
        return state
    reconstructed=state_for(counts)
    if not all(np.array_equal(reconstructed[n],rec_state[n]) for n in rec_state):raise RuntimeError('Initial reconstruction differs from recovered baseline; do not proceed')
    data=datasets.CIFAR100(str(root/'data'),train=True,download=False)
    ids=np.asarray(json.loads((base/'search500_ids.json').read_text()));labels=np.asarray(data.targets)[ids]
    split_file=root/'manifests'/'cifar100_split_seed12.json'
    if sha(split_file)!=teacher['split_sha256']:raise RuntimeError('Split manifest changed')
    split=json.loads(split_file.read_text())
    if len(ids)!=500 or not set(ids).issubset(split['search']):raise RuntimeError('Search500 IDs not from search partition')
    images=data.data[ids];groups={'clean':images.copy()}
    for i,sigma in enumerate((.03,.06,.09)):
        noise=np.random.default_rng(12+i).normal(0,sigma,images.shape)
        groups[f'noise_{sigma}']=np.rint(np.clip(images.astype(np.float32)/255+noise,0,1)*255).astype(np.uint8)
    for sigma in (.5,1.,1.5):
        groups[f'blur_{sigma}']=np.stack([np.asarray(TF.gaussian_blur(Image.fromarray(im),[7,7],[sigma,sigma])) for im in images])
    np.savez(out/'development_images32.npz',ids=ids,labels=labels,**groups)
    protocol['development_images_sha256']=sha(out/'development_images32.npz')
    # Avoid changing the protocol equality on resume: record cache fingerprint separately.
    protocol.pop('development_images_sha256');save(out/'development_cache.json',dict(sha256=sha(out/'development_images32.npz'),ids=ids.tolist(),groups=list(groups)))
    tf=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    loaders={g:DataLoader(ArrayImages(im,labels,tf),batch_size=a.batch,shuffle=False,num_workers=a.workers,pin_memory=True) for g,im in groups.items()}
    model=timm.create_model(NAME,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda().eval()
    def load(state):model.load_state_dict({n:torch.from_numpy(v.copy()) for n,v in state.items()});model.eval()
    def score(names_to_score,keep_logits=False):
        metrics={};saved={}
        with torch.inference_mode():
            for g in names_to_score:
                zs=[]
                for x,y in loaders[g]:zs.append(model(x.cuda(non_blocking=True)).cpu().numpy())
                z=np.concatenate(zs).astype(np.float64)
                if not np.isfinite(z).all():raise RuntimeError('Nonfinite candidate logits')
                z=z-z.max(1,keepdims=True);logp=z-np.log(np.exp(z).sum(1,keepdims=True));probs=np.exp(logp)
                metrics[g]=dict(accuracy=100*float((probs.argmax(1)==labels).mean()),nll=float(-logp[np.arange(len(labels)),labels].mean()),
                    brier=float((np.square(probs).sum(1)-2*probs[np.arange(len(labels)),labels]+1).mean()))
                if keep_logits:saved[g]=np.concatenate(zs)
        return metrics,saved
    def pack(m):
        return dict(clean_accuracy=m['clean']['accuracy'],clean_nll=m['clean']['nll'],clean_brier=m['clean']['brier'],
                    worst_brier=max(v['brier'] for v in m.values()),conditions=m)
    load(rec_state);initial_metrics,_=score(list(groups))
    expected=float(rs['after_recovery_search500']['search500_accuracy'])
    if abs(initial_metrics['clean']['accuracy']-expected)>1e-8:raise RuntimeError('Recomputed baseline search accuracy differs from Step4')
    print(f'Recovered search baseline={expected:.2f}%; accuracy floor={expected-1:.2f}%; K={k:,}; delta={delta:,}',flush=True)
    print('Development-only protocol revision; no extra training or official test evaluation.',flush=True)
    results={};cache_path=out/'probe_cache.json';cache=json.loads(cache_path.read_text()) if cache_path.exists() else {};evaluation_count=0;started=time.perf_counter()
    for arm in ('rgp','clean','random'):
        print('SEARCH ARM:',arm,flush=True)
        groups_for_arm=list(groups) if arm=='rgp' else ['clean']
        arm_evals=0
        def evaluator(allocation):
            nonlocal evaluation_count,arm_evals
            key=json.dumps([list(allocation),groups_for_arm],separators=(',',':'))
            if key not in cache:
                load(state_for(allocation));m,_=score(groups_for_arm);cache[key]=pack(m);evaluation_count+=1;arm_evals+=1
                if arm_evals%8==0:
                    save(cache_path,cache);print(f'  {arm}: {arm_evals} new unique probes (cache saved)',flush=True)
            return cache[key]
        result=search(counts,capacity,delta,evaluator,mode=arm)
        save(cache_path,cache)
        state=state_for(result['selected_counts']);load(state);final_metrics,final_logits=score(list(groups),True)
        actual=sum(int(np.count_nonzero(state[n])) for n in names)
        if actual!=k:raise RuntimeError('Candidate actual nonzero budget changed')
        export=write_artifact(out/f'{arm}_csr.npz',state,'global_csr_fp32_int32',sparse_names=names,
            extra=dict(model_name=NAME,num_classes=100,seed=seed,teacher_sha256=ts['best_checkpoint_sha256']))
        decoded,_=read_artifact(export['path'])
        if not all(np.array_equal(state[n],decoded[n]) for n in state):raise RuntimeError('Allocation export altered weights')
        load(decoded);reload_clean,reload_logits=score(['clean'],True)
        np.testing.assert_allclose(reload_logits['clean'],final_logits['clean'],rtol=1e-5,atol=1e-6)
        lo,hi=s3['accepted_interval_bytes'];export['matched']=lo<=export['bytes']<=hi;export['sha256']=sha(export['path']);export['compression_ratio']=s3['reference_bytes']/export['bytes']
        for g,z in final_logits.items():np.savez(out/f'{arm}_{g}_logits.npz',logits=z,labels=labels,ids=ids)
        result.update(export=export,all_development_conditions=final_metrics,actual_nonzeros=actual,
            extra_training_epochs=0,unique_candidate_probes=arm_evals,reload_verified=True)
        save(out/f'{arm}_search.json',result);results[arm]=result
    summary=dict(status='RGP_DEVELOPMENT_SEARCH_COMPLETE',protocol=protocol,parent_search500=initial_metrics,
        survivor_budget=k,delta=delta,arms=results,seconds=time.perf_counter()-started,
        new_unique_probes_this_execution=evaluation_count,total_cached_unique_probes=len(cache),official_test_evaluated=False,
        note='Development-selected metrics are optimistic; no held-out corruption improvement is established. No accepted RGP move is a valid null result.')
    save(out/'step6_summary.json',summary)
    print('Status:',summary['status'],flush=True)
    for arm in ('rgp','clean','random'):
        print(arm,'accepted moves:',len(results[arm]['accepted_moves']),'clean accuracy:',results[arm]['all_development_conditions']['clean']['accuracy'],'matched:',results[arm]['export']['matched'],flush=True)
    print('STEP6 COMPLETE. Inspect accepted moves/clean floor and update the report to this revised method before locked test evaluation.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=2);main(p.parse_args())
