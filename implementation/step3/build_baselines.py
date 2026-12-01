"""Freeze seed-0 teacher and build actual-storage dense/global-pruning/INT8 baselines."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms
from torchvision.transforms import InterpolationMode
import timm
from storage import write_artifact,read_artifact,make_global_masks,apply_masks

NAME='deit_small_patch16_224.fb_in1k'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def save_json(path,value):Path(path).write_text(json.dumps(value,indent=2,default=str)+'\n')


def evaluate(model,data,indices,batch,workers):
    model.eval();zs=[];ys=[]
    with torch.inference_mode():
        for x,y in DataLoader(Subset(data,indices),batch_size=batch,shuffle=False,num_workers=workers,pin_memory=True):
            z=model(x.cuda(non_blocking=True))
            if not torch.isfinite(z).all():raise ValueError('Nonfinite logits')
            zs.append(z.cpu());ys.append(y)
    logits=torch.cat(zs).numpy();labels=torch.cat(ys).numpy()
    z=logits.astype(np.float64);z=z-z.max(1,keepdims=True);logp=z-np.log(np.exp(z).sum(1,keepdims=True));p=np.exp(logp)
    conf=p.max(1);correct=p.argmax(1)==labels;bins=np.clip(np.ceil(conf*15).astype(int)-1,0,14)
    ece=sum(np.mean(bins==b)*abs(correct[bins==b].mean()-conf[bins==b].mean()) for b in range(15) if np.any(bins==b))
    return dict(n=len(labels),accuracy=100*correct.mean(),nll=float(-logp[np.arange(len(labels)),labels].mean()),
        brier=float((np.square(p).sum(1)-2*p[np.arange(len(labels)),labels]+1).mean()),ece_pp=100*float(ece)),logits,labels


def load_state(model,state):
    model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in state.items()},strict=True);model.eval()


def probe(model,state,x):
    load_state(model,state)
    with torch.inference_mode():return model(x).cpu()


def main(a):
    if not torch.cuda.is_available():raise RuntimeError('Use a Colab GPU runtime')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(a.root);teacher_dir=root/'teacher_runs'/f'seed_{a.seed}'
    summary=json.loads((teacher_dir/'training_summary.json').read_text())
    if summary['status']!='TEACHER_TRAINING_COMPLETE' or not summary['best_reload_verified']:
        raise ValueError('Step2 teacher is not complete/reload-verified')
    teacher_path=teacher_dir/'best.pt';teacher_hash=digest(teacher_path)
    if teacher_hash!=summary['best_checkpoint_sha256']:raise ValueError('Teacher SHA256 differs from the completed Step2 summary')
    ckpt=torch.load(teacher_path,map_location='cpu',weights_only=False)
    if ckpt.get('kind')!='teacher_selected_weights':raise ValueError('This is not the selected teacher; do not use smoke or last.pt here')
    cfg=ckpt['config']
    for package in ('torch','torchvision','timm','numpy','Pillow'):
        if importlib.metadata.version(package)!=cfg['versions'][package]:raise ValueError('Use the Step2 package version for '+package)
    splits_path=root/'manifests'/'cifar100_split_seed12.json'
    if digest(splits_path)!=ckpt['split_sha256']:raise ValueError('Split manifest changed')
    splits=json.loads(splits_path.read_text())
    tf=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    data=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=tf)
    # Allocation/development information uses search images, never the selection/temperature/test partitions.
    labels=np.asarray(data.targets);search=np.asarray(splits['search'])
    ids=sorted(np.concatenate([np.sort(search[labels[search]==c])[:5] for c in range(100)]).tolist())
    assert len(ids)==500 and not set(ids).intersection(splits['select']) and not set(ids).intersection(splits['temperature'])
    out=root/'baseline_exports'/f'seed_{a.seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'step3_summary.json').exists():
        old=json.loads((out/'step3_summary.json').read_text())
        if old['teacher_sha256']!=teacher_hash:raise ValueError('Existing exports belong to another teacher')
        for key in ('dense','global_initial','ptq'):
            artifact=Path(old[key]['path'])
            if not artifact.exists() or digest(artifact)!=old[key]['sha256']:raise ValueError('Existing artifact is missing/changed: '+str(artifact))
        print('Existing completed Step3 exports found and their SHA256 hashes verified. No overwrite performed.',flush=True)
        print(json.dumps(old,indent=2),flush=True);return
    save_json(out/'search500_ids.json',ids)
    model=timm.create_model(NAME,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda().eval()
    model.load_state_dict(ckpt['model'])
    sparse_names=sorted(n for n in ckpt['model'] if re.fullmatch(r'blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))\.weight',n))
    if len(sparse_names)!=48:raise ValueError(f'Expected 48 eligible matrices; found {len(sparse_names)}')
    quant_names=sorted(n+'.weight' for n,module in model.named_modules() if isinstance(module,nn.Linear))
    patch='patch_embed.proj.weight'
    if patch not in ckpt['model']:raise ValueError('Patch embedding not found')
    quant_names.append(patch);quant_names=sorted(set(quant_names))
    state={n:t.detach().cpu().numpy().copy() for n,t in ckpt['model'].items()}
    extra=dict(model_name=NAME,num_classes=100,seed=a.seed,teacher_sha256=teacher_hash)
    print('Exporting dense FP32 reference, including all container/metadata bytes...',flush=True)
    dense=write_artifact(out/'dense_reference.npz',state,'dense_fp32',extra=extra)
    target=dense['bytes']/4;lower=.95*target;upper=1.05*target
    dense_loaded,_=read_artifact(dense['path'])
    assert all(np.array_equal(state[n],dense_loaded[n]) for n in state)
    x,_=next(iter(DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)));x=x.cuda()
    reference=probe(model,state,x)
    torch.testing.assert_close(probe(model,dense_loaded,x),reference,rtol=1e-5,atol=1e-6)
    absolute=np.concatenate([np.abs(state[n]).ravel() for n in sparse_names])
    p=len(absolute);available=int(np.count_nonzero(absolute))
    print(f'Ranking {p:,} eligible weights once with stable tie-breaking...',flush=True)
    rank=np.argsort(-absolute,kind='stable');del absolute
    print('Export-only bisection; no validation/test score selects the storage budget.',flush=True)
    low,high=0,available;best=None;tmp=Path('/content/team12_global_candidate.npz')
    for t in range(32):
        if low>high:break
        k=(low+high)//2;masks=make_global_masks(state,sparse_names,rank,k);candidate=apply_masks(state,masks)
        inventory=write_artifact(tmp,candidate,'global_csr_fp32_int32',sparse_names=sparse_names,extra=extra)
        distance=abs(inventory['bytes']-target)
        if best is None or distance<best[0]:best=(distance,k,inventory['bytes'])
        if inventory['bytes']<target:low=k+1
        else:high=k-1
        if t%5==0:print(f'  probe {t+1}: K={k:,}, bytes={inventory["bytes"]:,}, target={target:,.0f}',flush=True)
    _,k,_=best;masks=make_global_masks(state,sparse_names,rank,k);masked=apply_masks(state,masks)
    sparse=write_artifact(out/'global_initial_csr.npz',masked,'global_csr_fp32_int32',sparse_names=sparse_names,extra=extra)
    sparse['matched']=lower<=sparse['bytes']<=upper
    restored,_=read_artifact(sparse['path'])
    assert all(np.array_equal(masked[n],restored[n]) for n in masked)
    torch.testing.assert_close(probe(model,restored,x),probe(model,masked,x),rtol=1e-5,atol=1e-6)
    counts={str(l):sum(int(masks[n].sum()) for n in sparse_names if n.startswith(f'blocks.{l}.')) for l in range(12)}
    assert sum(counts.values())==k==sparse['sparse_nonzeros']
    save_json(out/'global_allocation.json',dict(k=k,p=p,sparsity=1-k/p,counts=counts,eligible_names=sparse_names,teacher_sha256=teacher_hash))
    # This dense masked state and boolean masks are for later recovery, NOT a compressed inference export.
    torch.save(dict(kind='global_pruning_recovery_start',model_name=NAME,num_classes=100,seed=a.seed,
        teacher_sha256=teacher_hash,model={n:torch.from_numpy(w.copy()) for n,w in masked.items()},
        masks={n:torch.from_numpy(v.copy()) for n,v in masks.items()},allocation=counts,k=k,
        teacher_config=cfg,completed_recovery_epochs=0),out/'global_recovery_start.pt')
    print('Building per-channel signed INT8 weight-only PTQ...',flush=True)
    ptq=write_artifact(out/'ptq_int8.npz',state,'weight_only_int8',quant_names=quant_names,extra=extra)
    ptq['matched']=lower<=ptq['bytes']<=upper
    qstate,qmeta=read_artifact(ptq['path'])
    from storage import quantize_channelwise
    for name in quant_names:
        q,sc=quantize_channelwise(state[name]);expected=(q.astype(np.float32).reshape(len(sc),-1)*sc[:,None]).reshape(q.shape)
        np.testing.assert_array_equal(qstate[name],expected)
    # Dense dequantized reference and reloaded artifact must give the same output.
    ptq_logits=probe(model,qstate,x)
    torch.testing.assert_close(probe(model,read_artifact(ptq['path'])[0],x),ptq_logits,rtol=1e-5,atol=1e-6)
    artifacts={'dense':(state,dense),'global_initial':(restored,sparse),'ptq':(qstate,ptq)}
    development={}
    for name,(weights,inventory) in artifacts.items():
        print('Evaluating clean SEARCH500 development images:',name,flush=True)
        load_state(model,weights);m,z,y=evaluate(model,data,ids,a.batch,a.workers);development[name]=m
        np.savez(out/f'{name}_search500_logits.npz',logits=z,labels=y,ids=np.asarray(ids))
        inventory['sha256']=digest(inventory['path']);inventory['compression_ratio']=dense['bytes']/inventory['bytes']
        save_json(out/f'{name}_inventory.json',inventory)
    result=dict(status='BASELINE_EXPORTS_COMPLETE',teacher_sha256=teacher_hash,seed=a.seed,
        reference_bytes=dense['bytes'],target_bytes=target,accepted_interval_bytes=[lower,upper],
        dense=dense,global_initial=sparse,ptq=ptq,global_survivors=k,eligible_weights=p,sparsity=1-k/p,
        development_scope='500 clean search images only; not checkpoint-selection or test results',development=development,
        lossless_dense_reload_passed=True,lossless_csr_reload_passed=True,ptq_reload_passed=True,
        recovery_completed=False,next_step='Run matched ten-epoch global recovery; implement RGP/control allocation before their paired recovery.')
    save_json(out/'step3_summary.json',result)
    try:tmp.unlink()
    except FileNotFoundError:pass
    print(json.dumps(result,indent=2),flush=True)
    print('STEP3 COMPLETE. Global pruning has NOT been recovered yet. Keep all Drive exports.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--batch',type=int,default=32);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();main(args)
