"""Ten-epoch CE recovery of the existing global-pruning mask; no budget change or test use."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torchvision import datasets,transforms
from torchvision.transforms import InterpolationMode
import timm
from teacher_utils import (lr_multiplier,accumulation_window_size,validate_splits,seed_all,cpu_tree,
    save_json,atomic_torch_save,file_hash,rng_state,restore_rng,loader,write_history,evaluate,is_better)
from storage import read_artifact,write_artifact

NAME='deit_small_patch16_224.fb_in1k'


def enforce_masks(model,masks):
    params=dict(model.named_parameters())
    with torch.no_grad():
        for name,mask in masks.items():params[name].mul_(mask)


def audit_masks(model,masks,k):
    params=dict(model.named_parameters());survivors=0;actual=0
    for name,mask in masks.items():
        w=params[name].detach()
        if torch.count_nonzero(w[~mask]).item()!=0:raise RuntimeError('Masked weights regrew: '+name)
        survivors+=int(mask.sum().item());actual+=int(torch.count_nonzero(w).item())
    if survivors!=k:raise RuntimeError('Mask survivor budget changed')
    if actual!=k:raise RuntimeError('A selected survivor became exactly zero; audit before claiming equal nonzeros')
    return dict(mask_survivors=survivors,actual_nonzeros=actual,masked_weights_zero=True)


def train_one_epoch(model,optimizer,scheduler,batches,config,epoch,masks):
    model.train();optimizer.zero_grad(set_to_none=True);n=len(batches.dataset);accum=128//config['microbatch']
    seen=correct=updates=0;total_loss=0.;torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    last_lr=optimizer.param_groups[0]['lr']
    for i,(x,y) in enumerate(batches):
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
        z=model(x);loss=nn.functional.cross_entropy(z,y,reduction='sum')
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite recovery loss')
        (loss/accumulation_window_size(i,config['microbatch'],128,n)).backward()
        seen+=len(y);correct+=int((z.argmax(1)==y).sum());total_loss+=float(loss.detach())
        if (i+1)%accum==0 or i+1==len(batches):
            last_lr=optimizer.param_groups[0]['lr'];optimizer.step();enforce_masks(model,masks)
            scheduler.step();optimizer.zero_grad(set_to_none=True);updates+=1
        if (i+1)%200==0 or i+1==len(batches):
            print(f'Recovery epoch {epoch+1}/{config["epochs"]}: batch {i+1}/{len(batches)}, loss {total_loss/seen:.4f}',flush=True)
    torch.cuda.synchronize()
    return dict(train_loss=total_loss/seen,train_accuracy=100*correct/seen,
        train_seconds=time.perf_counter()-start,optimizer_updates=updates,last_lr=last_lr,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    if a.microbatch not in (4,8,16,32) or a.workers<0:raise ValueError('Invalid microbatch or workers')
    root=Path(a.root);base=root/'baseline_exports'/f'seed_{a.seed}';run=root/'pruning_recovery'/f'seed_{a.seed}'
    run.mkdir(parents=True,exist_ok=True);last_path=run/'last.pt';best_path=run/'best.pt'
    stage3=json.loads((base/'step3_summary.json').read_text())
    source_path=base/'global_recovery_start.pt';source=torch.load(source_path,map_location='cpu',weights_only=False)
    if source.get('kind')!='global_pruning_recovery_start':raise ValueError('Wrong recovery input')
    sparse_path=base/'global_initial_csr.npz'
    if file_hash(sparse_path)!=stage3['global_initial']['sha256']:raise RuntimeError('Step3 sparse artifact changed')
    reloaded,_=read_artifact(sparse_path)
    for name,tensor in source['model'].items():
        if not np.array_equal(tensor.numpy(),reloaded[name]):raise RuntimeError('Recovery input differs from sparse export: '+name)
    if source['teacher_sha256']!=stage3['teacher_sha256']:raise RuntimeError('Teacher provenance mismatch')
    k=int(source['k']);mask_cpu={n:t.bool() for n,t in source['masks'].items()}
    if len(mask_cpu)!=48 or sum(int(m.sum()) for m in mask_cpu.values())!=k:raise RuntimeError('Wrong mask counts')
    split_path=root/'manifests'/'cifar100_split_seed12.json';splits=json.loads(split_path.read_text());validate_splits(splits)
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy','Pillow')}
    if versions!=source['teacher_config']['versions']:raise RuntimeError('Use the recorded Step2 environment before recovery')
    if file_hash(split_path)!=source['teacher_config']['split_sha256']:raise RuntimeError('Split changed')
    config=dict(model_name=NAME,seed=a.seed,epochs=10,warmup_epochs=2,microbatch=a.microbatch,
        effective_batch=128,workers=a.workers,lr=1e-4,weight_decay=.05,precision='FP32',
        versions=versions,split_sha256=file_hash(split_path),parent_artifact_sha256=file_hash(sparse_path),
        teacher_sha256=source['teacher_sha256'],k=k,mask_policy='fixed; zero gradients and reapply after optimizer step',
        selection_rule='selection accuracy; ties by selection NLL',resume_granularity='completed epochs')
    old=None
    if last_path.exists():
        old=torch.load(last_path,map_location='cpu',weights_only=False)
        if old.get('kind')!='global_pruning_recovery_checkpoint' or old['config']!=config:raise RuntimeError('Resume config/input mismatch')
    seed_all(a.seed)
    model=timm.create_model(NAME,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda()
    model.load_state_dict(source['model'] if old is None else old['model']);masks={n:m.cuda() for n,m in mask_cpu.items()}
    params=dict(model.named_parameters());hooks=[]
    for name,mask in masks.items():hooks.append(params[name].register_hook(lambda grad,m=mask:grad*m))
    enforce_masks(model,masks);audit_masks(model,masks,k)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.05)
    steps=math.ceil(45000/128)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda u:lr_multiplier(u,2*steps,10*steps))
    if old:
        optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler']);restore_rng(old['rng'])
        start=old['completed_epochs'];history=old['history'];best_acc=old['best_accuracy'];best_nll=old['best_nll'];best_epoch=old['best_epoch'];initial_metrics=old['initial_selection_metrics'];del old
        print(f'Resuming after {start} completed recovery epochs.',flush=True)
    else:start=0;history=[];best_acc=-1.;best_nll=float('inf');best_epoch=0;initial_metrics=None
    save_json(run/'config.json',config)
    (run/'recovery_script.py').write_text(Path(__file__).read_text())
    mean=(.485,.456,.406);std=(.229,.224,.225)
    tf_train=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    tf_eval=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    train_data=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=tf_train)
    select_data=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=tf_eval)
    if json.loads((root/'manifests'/'classes.json').read_text())!=train_data.classes:raise RuntimeError('Class order changed')
    if initial_metrics is None:
        initial_metrics,_,_=evaluate(model,loader(select_data,splits['select'],config,0,False));save_json(run/'initial_selection_metrics.json',initial_metrics)
        print('BEFORE RECOVERY, selection1500 (not search500 or test):',initial_metrics,flush=True)
    def checkpoint(completed):
        return dict(kind='global_pruning_recovery_checkpoint',config=config,model=cpu_tree(model.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()),scheduler=scheduler.state_dict(),rng=rng_state(),
            masks=mask_cpu,completed_epochs=completed,history=history,best_accuracy=best_acc,best_nll=best_nll,
            best_epoch=best_epoch,initial_selection_metrics=initial_metrics)
    if not last_path.exists():atomic_torch_save(checkpoint(0),last_path)
    write_history(run/'history.csv',history)
    for epoch in range(start,10):
        seed_all(a.seed+100003*epoch)
        tr=train_one_epoch(model,optimizer,scheduler,loader(train_data,splits['train'],config,epoch,True),config,epoch,masks)
        if tr['optimizer_updates']!=steps:raise RuntimeError('Update count differs from 352')
        audit=audit_masks(model,masks,k);val,z,y=evaluate(model,loader(select_data,splits['select'],config,epoch,False))
        improved=is_better(val['selection_accuracy'],val['selection_nll'],best_acc,best_nll)
        if improved:
            best_acc=val['selection_accuracy'];best_nll=val['selection_nll'];best_epoch=epoch+1
            atomic_torch_save(dict(kind='global_pruning_selected_weights',model_name=NAME,num_classes=100,
                config=config,selected_epoch=best_epoch,selection_metrics=val,model=cpu_tree(model.state_dict()),
                masks=mask_cpu,k=k,allocation=source['allocation'],classes=train_data.classes),best_path)
        history.append(dict(epoch=epoch+1,**tr,**val,actual_nonzeros=audit['actual_nonzeros'],selected_as_best=improved))
        atomic_torch_save(checkpoint(epoch+1),last_path);write_history(run/'history.csv',history)
        print(f'EPOCH {epoch+1}/10 SAVED | selection acc {val["selection_accuracy"]:.2f}% | NLL {val["selection_nll"]:.4f} | best epoch {best_epoch} | K {k:,}',flush=True)
    best=torch.load(best_path,map_location='cpu',weights_only=False)
    if best['selected_epoch']!=best_epoch:raise RuntimeError('Best checkpoint does not agree with resume history')
    model.load_state_dict(best['model']);enforce_masks(model,masks);mask_audit=audit_masks(model,masks,k)
    val,z,y=evaluate(model,loader(select_data,splits['select'],config,0,False))
    if abs(val['selection_accuracy']-best_acc)>1e-8 or abs(val['selection_nll']-best_nll)>1e-5:raise RuntimeError('Reloaded best metrics differ')
    np.savez(run/'best_selection_logits.npz',logits=z,labels=y,ids=np.asarray(splits['select']))
    state={n:t.detach().cpu().numpy().copy() for n,t in model.state_dict().items()}
    export=write_artifact(run/'global_recovered_csr.npz',state,'global_csr_fp32_int32',sparse_names=mask_cpu,
        extra=dict(model_name=NAME,num_classes=100,seed=a.seed,teacher_sha256=source['teacher_sha256']))
    decoded,_=read_artifact(export['path'])
    if not all(np.array_equal(state[n],decoded[n]) for n in state):raise RuntimeError('Recovered CSR export changed weights')
    model.load_state_dict({n:torch.from_numpy(v.copy()) for n,v in decoded.items()})
    reloaded_val,zz,yy=evaluate(model,loader(select_data,splits['select'],config,0,False))
    np.testing.assert_allclose(zz,z,rtol=1e-5,atol=1e-6)
    lower,upper=stage3['accepted_interval_bytes'];export['matched']=lower<=export['bytes']<=upper
    export['sha256']=file_hash(export['path']);export['compression_ratio']=stage3['reference_bytes']/export['bytes']
    if export['sparse_nonzeros']!=k:raise RuntimeError('Recovered export changed K')
    save_json(run/'export_inventory.json',export)
    # Search500 is a separately labeled development diagnostic, not a checkpoint-selection or test set.
    search_ids=json.loads((base/'search500_ids.json').read_text())
    search_metrics,sz,sy=evaluate(model,loader(select_data,search_ids,config,0,False))
    search_metrics={key.replace('selection_','search500_'):v for key,v in search_metrics.items()}
    search_metrics['n']=len(search_ids)
    np.savez(run/'recovered_search500_logits.npz',logits=sz,labels=sy,ids=np.asarray(search_ids))
    result=dict(status='GLOBAL_PRUNING_RECOVERY_COMPLETE',seed=a.seed,completed_recovery_epochs=10,
        best_epoch=best_epoch,best_checkpoint=str(best_path),best_checkpoint_sha256=file_hash(best_path),
        before_recovery_selection=initial_metrics,after_recovery_selection=val,after_recovery_search500=search_metrics,
        initial_search500=stage3['development']['global_initial'],survivor_audit=mask_audit,
        recovered_export=export,reload_logits_verified=True,official_test_evaluated=False,
        warning='Development metrics only. Inspect recovery before accepting any RGP objective/accuracy-floor claim.')
    save_json(run/'recovery_summary.json',result)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.5))
    ax[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Train CE')
    ax[0].plot([r['epoch'] for r in history],[r['selection_nll'] for r in history],label='Selection NLL');ax[0].legend();ax[0].set(xlabel='Recovery epoch',ylabel='Loss')
    ax[1].plot([0]+[r['epoch'] for r in history],[initial_metrics['selection_accuracy']]+[r['selection_accuracy'] for r in history]);ax[1].set(xlabel='Recovery epoch',ylabel='Selection accuracy (%)')
    fig.tight_layout();fig.savefig(run/'recovery_curves.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
    print('GLOBAL RECOVERY COMPLETE. The original teacher and Step3 artifacts are unchanged.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--microbatch',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();main(a)
