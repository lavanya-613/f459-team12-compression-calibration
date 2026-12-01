"""Paired 10-epoch CE-only and KD DeiT-Tiny students, with identical initial weights/views."""
import argparse
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torchvision import datasets,transforms
from torchvision.transforms import InterpolationMode
import timm
from teacher_utils import (lr_multiplier,accumulation_window_size,validate_splits,seed_all,cpu_tree,
    save_json,atomic_torch_save,file_hash,state_hash,rng_state,restore_rng,loader,write_history,evaluate,is_better)
from storage import write_artifact,read_artifact
TINY='deit_tiny_patch16_224.fb_in1k'
SMALL='deit_small_patch16_224.fb_in1k'


def train_epoch(student,teacher,optimizer,scheduler,batches,config,epoch):
    student.train()
    if teacher is not None:teacher.eval()
    optimizer.zero_grad(set_to_none=True)
    n=len(batches.dataset);accum=128//config['microbatch'];seen=correct=updates=0
    weighted_sum=hard_sum=kl_sum=0.;torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    last_lr=optimizer.param_groups[0]['lr']
    for i,(x,y) in enumerate(batches):
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);z=student(x)
        ce=nn.functional.cross_entropy(z,y,reduction='sum')
        if teacher is not None:
            with torch.no_grad():teacher_prob=torch.softmax(teacher(x)/config['temperature'],dim=1)
            kl=nn.functional.kl_div(torch.log_softmax(z/config['temperature'],dim=1),teacher_prob,reduction='sum')
            objective=(1-config['alpha'])*ce+config['alpha']*config['temperature']**2*kl
        else:kl=z.new_zeros(());objective=ce
        if not torch.isfinite(objective):raise RuntimeError('Nonfinite student objective')
        group_n=accumulation_window_size(i,config['microbatch'],128,n)
        (objective/group_n).backward()
        seen+=len(y);correct+=int((z.argmax(1)==y).sum());weighted_sum+=float(objective.detach());hard_sum+=float(ce.detach());kl_sum+=float(kl.detach())
        if (i+1)%accum==0 or i+1==len(batches):
            last_lr=optimizer.param_groups[0]['lr'];optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);updates+=1
        if (i+1)%200==0 or i+1==len(batches):
            print(f'{config["arm"].upper()} epoch {epoch+1}/10: batch {i+1}/{len(batches)}, objective {weighted_sum/seen:.4f}',flush=True)
    torch.cuda.synchronize()
    return dict(train_objective=weighted_sum/seen,train_hard_ce=hard_sum/seen,train_kl=kl_sum/seen,
        train_accuracy=100*correct/seen,train_seconds=time.perf_counter()-started,
        last_lr=last_lr,optimizer_updates=updates,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def train_arm(arm,args,root,pair_dir,initial,dense_teacher,teacher_sha,splits,versions,train_data,select_data,stage3):
    run=pair_dir/arm;run.mkdir(parents=True,exist_ok=True);last=run/'last.pt';best=run/'best.pt';summary_path=run/'training_summary.json'
    config=dict(arm=arm,model_name=TINY,seed=args.seed,epochs=10,warmup_epochs=2,microbatch=args.microbatch,
        effective_batch=128,workers=args.workers,lr=1e-4,weight_decay=.05,precision='FP32',
        alpha=.5 if arm=='kd' else 0.,temperature=4. if arm=='kd' else 1.,
        initialization_sha256=initial['initialization_sha256'],teacher_sha256=teacher_sha,
        split_sha256=file_hash(root/'manifests'/'cifar100_split_seed12.json'),versions=versions,
        selection_rule='selection accuracy, ties by selection NLL',resume_granularity='completed epochs')
    old=None
    if last.exists():
        old=torch.load(last,map_location='cpu',weights_only=False)
        if old.get('kind')!='student_training_checkpoint' or old['config']!=config:raise RuntimeError('Student resume configuration differs: '+arm)
    if summary_path.exists():
        done=json.loads(summary_path.read_text())
        if old is None or old['completed_epochs']!=10 or done['config']!=config:raise RuntimeError('Summary and checkpoint state disagree: '+arm)
        if not best.exists() or file_hash(best)!=done['best_checkpoint_sha256']:raise RuntimeError('Completed best student checkpoint changed: '+arm)
        export=Path(done['export']['path'])
        if not export.exists() or file_hash(export)!=done['export']['sha256']:raise RuntimeError('Completed student inference export changed: '+arm)
        print(arm.upper(),'already complete; hashes verified; skipping retraining.',flush=True)
        return done
    seed_all(args.seed)
    student=timm.create_model(TINY,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda()
    student.load_state_dict(initial['model'] if old is None else old['model'])
    teacher=None
    if arm=='kd':
        teacher=timm.create_model(SMALL,pretrained=False,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda()
        teacher.load_state_dict(dense_teacher['model']);teacher.eval();teacher.requires_grad_(False)
        assert not any(p.requires_grad for p in teacher.parameters())
    optimizer=torch.optim.AdamW(student.parameters(),lr=1e-4,weight_decay=.05)
    updates=math.ceil(len(splits['train'])/128)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda u:lr_multiplier(u,2*updates,10*updates))
    if old:
        optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler']);restore_rng(old['rng'])
        start=old['completed_epochs'];history=old['history'];best_acc=old['best_accuracy'];best_nll=old['best_nll'];best_epoch=old['best_epoch'];del old
        print(f'{arm.upper()} resumes after {start} completed epochs.',flush=True)
    else:start=0;history=[];best_acc=-1.;best_nll=float('inf');best_epoch=0
    save_json(run/'config.json',config)
    def checkpoint(completed):
        return dict(kind='student_training_checkpoint',config=config,model=cpu_tree(student.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()),scheduler=scheduler.state_dict(),rng=rng_state(),
            completed_epochs=completed,history=history,best_accuracy=best_acc,best_nll=best_nll,best_epoch=best_epoch)
    if not last.exists():atomic_torch_save(checkpoint(0),last)
    write_history(run/'history.csv',history)
    for epoch in range(start,10):
        # Same epoch seed, loader order, and transform draws in both arms; dropout/stochastic depth are disabled.
        seed_all(args.seed+100003*epoch)
        tr=train_epoch(student,teacher,optimizer,scheduler,loader(train_data,splits['train'],config,epoch,True),config,epoch)
        if tr['optimizer_updates']!=updates:raise RuntimeError('Unexpected student update count')
        val,z,y=evaluate(student,loader(select_data,splits['select'],config,epoch,False))
        improved=is_better(val['selection_accuracy'],val['selection_nll'],best_acc,best_nll)
        if improved:
            best_acc=val['selection_accuracy'];best_nll=val['selection_nll'];best_epoch=epoch+1
            atomic_torch_save(dict(kind='tiny_student_selected_weights',arm=arm,model_name=TINY,num_classes=100,
                config=config,selected_epoch=best_epoch,selection_metrics=val,
                model=cpu_tree(student.state_dict()),classes=train_data.classes),best)
        history.append(dict(epoch=epoch+1,**tr,**val,selected_as_best=improved))
        atomic_torch_save(checkpoint(epoch+1),last);write_history(run/'history.csv',history)
        print(f'{arm.upper()} EPOCH {epoch+1}/10 SAVED | selection acc {val["selection_accuracy"]:.2f}% | NLL {val["selection_nll"]:.4f} | best epoch {best_epoch}',flush=True)
    selected=torch.load(best,map_location='cpu',weights_only=False)
    if selected['selected_epoch']!=best_epoch:raise RuntimeError('Best student metadata disagrees with history')
    student.load_state_dict(selected['model']);val,z,y=evaluate(student,loader(select_data,splits['select'],config,0,False))
    if abs(val['selection_accuracy']-best_acc)>1e-8 or abs(val['selection_nll']-best_nll)>1e-5:raise RuntimeError('Best student reload mismatch')
    np.savez(run/'best_selection_logits.npz',logits=z,labels=y,ids=np.asarray(splits['select']))
    state={n:t.detach().cpu().numpy().copy() for n,t in student.state_dict().items()}
    export=write_artifact(run/'student_fp32.npz',state,'student_'+arm+'_fp32',extra=dict(model_name=TINY,num_classes=100,seed=args.seed,teacher_sha256=teacher_sha))
    restored,_=read_artifact(export['path'])
    if not all(np.array_equal(state[n],restored[n]) for n in state):raise RuntimeError('Student FP32 export roundtrip changed weights')
    student.load_state_dict({n:torch.from_numpy(v.copy()) for n,v in restored.items()});reloaded,zz,_=evaluate(student,loader(select_data,splits['select'],config,0,False))
    np.testing.assert_allclose(zz,z,rtol=1e-5,atol=1e-6)
    lower,upper=stage3['accepted_interval_bytes'];export['matched']=lower<=export['bytes']<=upper
    export['sha256']=file_hash(export['path']);export['compression_ratio']=stage3['reference_bytes']/export['bytes']
    result=dict(status='STUDENT_TRAINING_COMPLETE',arm=arm,seed=args.seed,completed_epochs=10,best_epoch=best_epoch,
        best_checkpoint=str(best),best_checkpoint_sha256=file_hash(best),selection_metrics=val,
        best_reload_verified=True,export_reload_verified=True,export=export,config=config,
        teacher_used_for_training=(arm=='kd'),official_test_evaluated=False,
        note='Development selection metrics only; KD is not guaranteed to outperform CE.')
    save_json(summary_path,result)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.5))
    ax[0].plot([r['epoch'] for r in history],[r['train_hard_ce'] for r in history],label='Train hard CE')
    ax[0].plot([r['epoch'] for r in history],[r['selection_nll'] for r in history],label='Selection NLL');ax[0].legend();ax[0].set(xlabel='Epoch',ylabel='Loss')
    ax[1].plot([r['epoch'] for r in history],[r['selection_accuracy'] for r in history]);ax[1].set(xlabel='Epoch',ylabel='Selection accuracy (%)')
    fig.tight_layout();fig.savefig(run/'learning_curves.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
    del student,teacher,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()
    return result


def main(args):
    if not torch.cuda.is_available():raise RuntimeError('Training requires a CUDA GPU; the final results-reading cell does not')
    if args.microbatch not in (4,8,16,32) or args.workers<0:raise ValueError('Invalid microbatch/workers')
    root=Path(args.root);teacher_dir=root/'teacher_runs'/f'seed_{args.seed}'
    ts=json.loads((teacher_dir/'training_summary.json').read_text())
    if ts['status']!='TEACHER_TRAINING_COMPLETE' or not ts['best_reload_verified']:raise RuntimeError('Dense teacher not complete')
    teacher_path=teacher_dir/'best.pt';teacher_sha=file_hash(teacher_path)
    if teacher_sha!=ts['best_checkpoint_sha256']:raise RuntimeError('Dense teacher hash changed')
    teacher=torch.load(teacher_path,map_location='cpu',weights_only=False)
    if teacher.get('kind')!='teacher_selected_weights':raise RuntimeError('Wrong teacher checkpoint kind')
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy','Pillow')}
    if versions!=teacher['config']['versions']:raise RuntimeError('Use the recorded teacher environment')
    split_path=root/'manifests'/'cifar100_split_seed12.json';splits=json.loads(split_path.read_text());validate_splits(splits)
    if file_hash(split_path)!=teacher['split_sha256']:raise RuntimeError('Split changed')
    stage3=json.loads((root/'baseline_exports'/f'seed_{args.seed}'/'step3_summary.json').read_text())
    if stage3['teacher_sha256']!=teacher_sha:raise RuntimeError('Storage reference belongs to a different teacher')
    pair=root/'student_runs'/f'seed_{args.seed}';pair.mkdir(parents=True,exist_ok=True);init_path=pair/'shared_initialization.pt'
    if init_path.exists():
        initial=torch.load(init_path,map_location='cpu',weights_only=False)
        if initial.get('kind')!='paired_tiny_initialization' or initial['seed']!=args.seed or initial['versions']!=versions:raise RuntimeError('Shared initialization configuration differs')
    else:
        seed_all(args.seed)
        init_model=timm.create_model(TINY,pretrained=True,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda()
        assert len(init_model.blocks)==12 and init_model.get_classifier().out_features==100
        initial=dict(kind='paired_tiny_initialization',model_name=TINY,num_classes=100,seed=args.seed,
            versions=versions,initialization_sha256=state_hash(init_model),model=cpu_tree(init_model.state_dict()))
        atomic_torch_save(initial,init_path);del init_model;gc.collect();torch.cuda.empty_cache()
    mean=(.485,.456,.406);std=(.229,.224,.225)
    tr=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    ev=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    training=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=tr)
    selection=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=ev)
    if training.classes!=teacher['classes']:raise RuntimeError('Class order changed')
    print('Paired initialization SHA256:',initial['initialization_sha256'],flush=True)
    print('CE first, then KD; same initial weights and same deterministic minibatch/augmentation schedule.',flush=True)
    summaries={}
    for arm in ('ce','kd'):
        summaries[arm]=train_arm(arm,args,root,pair,initial,teacher,teacher_sha,splits,versions,training,selection,stage3)
    assert summaries['ce']['config']['initialization_sha256']==summaries['kd']['config']['initialization_sha256']
    result=dict(status='PAIRED_STUDENTS_COMPLETE',seed=args.seed,paired_initialization_sha256=initial['initialization_sha256'],
        ce=summaries['ce'],kd=summaries['kd'],official_test_evaluated=False)
    save_json(pair/'paired_summary.json',result);print(json.dumps(result,indent=2),flush=True)
    print('PAIRED STUDENTS COMPLETE. Teacher/global/PTQ/CE/KD now have seed-0 artifacts; final corruption evaluation is still pending.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--microbatch',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    main(p.parse_args())
