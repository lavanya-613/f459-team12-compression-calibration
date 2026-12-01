"""Train the real seed-controlled DeiT-Small teacher, resuming only at epoch boundaries."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import timm

MODEL_NAME='deit_small_patch16_224.fb_in1k'


def lr_multiplier(update, warmup_updates, total_updates):
    if update < warmup_updates:
        return (update+1)/max(1,warmup_updates)
    progress=min(1.,max(0.,(update-warmup_updates)/max(1,total_updates-warmup_updates-1)))
    return .5*(1+math.cos(math.pi*progress))


def accumulation_window_size(batch_index, microbatch, effective_batch, dataset_size):
    start=(batch_index*microbatch//effective_batch)*effective_batch
    return min(effective_batch,dataset_size-start)


def validate_splits(splits):
    seen=set()
    for name,n in dict(train=45000,search=2000,select=1500,temperature=1500).items():
        values=splits[name]
        if len(values)!=n or len(set(values))!=n or seen.intersection(values):
            raise ValueError('Invalid/overlapping saved data split: '+name)
        seen.update(values)
    if seen!=set(range(50000)):raise ValueError('Saved split must cover the 50,000 training indices')


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)


def seed_worker(worker_id):
    seed=torch.initial_seed()%(2**32);random.seed(seed);np.random.seed(seed)


def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def save_json(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,default=str)+'\n');os.replace(tmp,path)


def atomic_torch_save(value,path):
    tmp=Path(str(path)+'.tmp');torch.save(value,tmp);os.replace(tmp,path)


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state_all(s['cuda'])


def make_model(pretrained):
    return timm.create_model(MODEL_NAME,pretrained=pretrained,num_classes=100,drop_rate=0.,drop_path_rate=0.).cuda()


def loader(dataset,indices,config,epoch,train):
    # A separately seeded generator and fresh workers reproduce an epoch after restart.
    gen=torch.Generator().manual_seed(config['seed']+100003*epoch+(0 if train else 7000001))
    return DataLoader(Subset(dataset,indices),batch_size=config['microbatch'],shuffle=train,
        num_workers=config['workers'],pin_memory=True,drop_last=False,persistent_workers=False,
        generator=gen,worker_init_fn=seed_worker)


def write_history(path,history):
    if not history:return
    tmp=Path(str(path)+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    os.replace(tmp,path)


def train_epoch(model,optimizer,scheduler,train_loader,config,epoch):
    model.train();optimizer.zero_grad(set_to_none=True)
    accumulation=128//config['microbatch'];n=len(train_loader.dataset)
    seen=correct=updates=0;loss_sum=0.;torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    started=time.perf_counter();last_lr=optimizer.param_groups[0]['lr']
    for i,(x,y) in enumerate(train_loader):
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
        logits=model(x);loss=nn.functional.cross_entropy(logits,y,reduction='sum')
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        group_n=accumulation_window_size(i,config['microbatch'],128,n)
        # Correctly average the final partial accumulation window (72 images for 45,000).
        (loss/group_n).backward()
        seen+=len(y);loss_sum+=float(loss.detach());correct+=int((logits.argmax(1)==y).sum())
        if (i+1)%accumulation==0 or i+1==len(train_loader):
            last_lr=optimizer.param_groups[0]['lr']
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);updates+=1
        if (i+1)%200==0 or i+1==len(train_loader):
            print(f'Epoch {epoch+1}/{config["epochs"]}: batch {i+1}/{len(train_loader)}, train loss {loss_sum/seen:.4f}',flush=True)
    torch.cuda.synchronize();elapsed=time.perf_counter()-started
    return dict(train_loss=loss_sum/seen,train_accuracy=100*correct/seen,train_seconds=elapsed,
                last_lr=last_lr,optimizer_updates=updates,train_images=seen,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def evaluate(model,eval_loader):
    model.eval();all_logits=[];all_labels=[];torch.cuda.synchronize();started=time.perf_counter()
    with torch.inference_mode():
        for x,y in eval_loader:
            z=model(x.cuda(non_blocking=True))
            if not torch.isfinite(z).all():raise RuntimeError('Nonfinite selection logits')
            all_logits.append(z.cpu());all_labels.append(y)
    torch.cuda.synchronize()
    z=torch.cat(all_logits);y=torch.cat(all_labels)
    logp=torch.log_softmax(z.double(),dim=1);p=logp.exp();conf,pred=p.max(1);correct=pred.eq(y)
    ece=0.
    bins=torch.clamp(torch.ceil(conf*15).long()-1,0,14)
    for b in range(15):
        mask=bins==b
        if mask.any():ece+=float(mask.double().mean()*abs(correct[mask].double().mean()-conf[mask].mean()))
    return dict(selection_accuracy=100*float(correct.double().mean()),
                selection_nll=float(-logp[torch.arange(len(y)),y].mean()),
                selection_brier=float((p.square().sum(1)-2*p[torch.arange(len(y)),y]+1).mean()),
                selection_ece_pp=100*ece,selection_seconds=time.perf_counter()-started),z.numpy(),y.numpy()


def is_better(accuracy,nll,best_accuracy,best_nll):
    return accuracy>best_accuracy or (accuracy==best_accuracy and nll<best_nll)


def main(args):
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for this training notebook')
    if args.microbatch not in (4,8,16,32):raise ValueError('Microbatch must be 4/8/16/32')
    if args.epochs<=args.warmup_epochs or args.warmup_epochs<0:raise ValueError('epochs must exceed warmup_epochs >= 0')
    if args.workers<0:raise ValueError('workers must be nonnegative')
    root=Path(args.root).expanduser().resolve();run=root/'teacher_runs'/f'seed_{args.seed}'
    run.mkdir(parents=True,exist_ok=True);last_path=run/'last.pt';best_path=run/'best.pt'
    split_path=root/'manifests'/'cifar100_split_seed12.json'
    if not split_path.exists():raise FileNotFoundError('Run Step 1 first: saved split manifest is missing')
    splits=json.loads(split_path.read_text());validate_splits(splits)
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy','Pillow')}
    config=dict(model_name=MODEL_NAME,seed=args.seed,epochs=args.epochs,warmup_epochs=args.warmup_epochs,
        microbatch=args.microbatch,effective_batch=128,workers=args.workers,lr=5e-5,weight_decay=.05,
        precision='FP32',split_sha256=file_hash(split_path),versions=versions,
        optimizer='AdamW betas=(0.9,0.999), eps=1e-8',
        selection_rule='selection accuracy, ties by selection NLL; no test evaluation',
        epoch_seed_rule='seed + 100003*zero_based_epoch; independent loader generator and fresh workers',
        minimum_lr=0.,resume_granularity='completed epochs only')
    resume=last_path.exists()
    existing=None
    if resume:
        # This path is a checkpoint produced by this script, never a smoke-test checkpoint.
        existing=torch.load(last_path,map_location='cpu',weights_only=False)
        if existing.get('kind')!='teacher_training_checkpoint':raise RuntimeError('Wrong checkpoint kind; refusing to use smoke weights')
        old=existing['config']
        for key in config:
            if old.get(key)!=config[key]:raise RuntimeError(f'Resume config mismatch for {key}: saved={old.get(key)}, requested={config[key]}. Keep the original run settings.')
        print(f'Resuming after {existing["completed_epochs"]} completed epochs. Any interrupted partial epoch is repeated.',flush=True)
    seed_all(args.seed)
    model=make_model(pretrained=not resume)
    assert len(model.blocks)==12 and model.get_classifier().out_features==100
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    updates_per_epoch=math.ceil(len(splits['train'])/128)
    total_updates=updates_per_epoch*args.epochs;warmup_updates=updates_per_epoch*args.warmup_epochs
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda u:lr_multiplier(u,warmup_updates,total_updates))
    if existing:
        model.load_state_dict(existing['model']);optimizer.load_state_dict(existing['optimizer']);scheduler.load_state_dict(existing['scheduler']);restore_rng(existing['rng'])
        start=existing['completed_epochs'];history=existing['history'];best_acc=existing['best_accuracy'];best_nll=existing['best_nll'];best_epoch=existing['best_epoch']
        initial_hash=existing['initialization_sha256']
        del existing
    else:
        start=0;history=[];best_acc=-1.;best_nll=float('inf');best_epoch=0;initial_hash=state_hash(model)
    save_json(run/'config.json',config)
    save_json(run/'environment.json',dict(**versions,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=sys.version))
    (run/'requirements-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    script_path=Path(__file__)
    script_snapshot=run/'training_script.py'
    if not script_snapshot.exists():script_snapshot.write_text(script_path.read_text())
    mean=(.485,.456,.406);std=(.229,.224,.225)
    train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    eval_tf=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)])
    train_data=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=train_tf)
    select_data=datasets.CIFAR100(str(root/'data'),train=True,download=False,transform=eval_tf)
    classes_path=root/'manifests'/'classes.json'
    if not classes_path.exists() or json.loads(classes_path.read_text())!=train_data.classes:raise ValueError('Class names/order differ from Step 1')
    print(f'Train={len(splits["train"])}, selection={len(splits["select"])}, epochs={args.epochs}, microbatch={args.microbatch}, accumulation={128//args.microbatch}, seed={args.seed}',flush=True)
    print('No search, temperature, or official test examples are used for weight training or checkpoint selection.',flush=True)
    def checkpoint(completed):
        return dict(kind='teacher_training_checkpoint',config=config,model=cpu_tree(model.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()),scheduler=scheduler.state_dict(),rng=rng_state(),
            completed_epochs=completed,history=history,best_accuracy=best_acc,best_nll=best_nll,
            best_epoch=best_epoch,initialization_sha256=initial_hash)
    if not resume:
        atomic_torch_save(checkpoint(0),last_path)
        print('Fresh initialization saved. Pilot/smoke checkpoint was NOT loaded.',flush=True)
    write_history(run/'history.csv',history)
    for epoch in range(start,args.epochs):
        seed_all(args.seed+100003*epoch)
        tr_loader=loader(train_data,splits['train'],config,epoch,True)
        sel_loader=loader(select_data,splits['select'],config,epoch,False)
        train_metrics=train_epoch(model,optimizer,scheduler,tr_loader,config,epoch)
        val_metrics,val_logits,val_labels=evaluate(model,sel_loader)
        if train_metrics['optimizer_updates']!=updates_per_epoch:raise RuntimeError('Unexpected accumulation update count')
        row=dict(epoch=epoch+1,**train_metrics,**val_metrics)
        improved=is_better(row['selection_accuracy'],row['selection_nll'],best_acc,best_nll)
        if improved:
            best_acc=row['selection_accuracy'];best_nll=row['selection_nll'];best_epoch=epoch+1
            atomic_torch_save(dict(kind='teacher_selected_weights',model_name=MODEL_NAME,num_classes=100,
                seed=args.seed,selected_epoch=best_epoch,selection_metrics=val_metrics,
                split_sha256=config['split_sha256'],classes=train_data.classes,
                initialization_sha256=initial_hash,model=cpu_tree(model.state_dict()),config=config),best_path)
            np.savez(run/'best_selection_logits.npz',logits=val_logits,labels=val_labels,ids=np.asarray(splits['select']))
        row['selected_as_best']=improved;history.append(row)
        # best.pt is written first; last.pt is the epoch-commit point. A partial epoch is never called completed.
        atomic_torch_save(checkpoint(epoch+1),last_path)
        write_history(run/'history.csv',history)
        print(f'EPOCH {epoch+1}/{args.epochs} SAVED | train loss {row["train_loss"]:.4f} | selection acc {best_acc if improved else row["selection_accuracy"]:.2f}% | selection NLL {row["selection_nll"]:.4f} | best epoch {best_epoch}',flush=True)
    best=torch.load(best_path,map_location='cpu',weights_only=False)
    if best['selected_epoch']!=best_epoch:raise RuntimeError('Best artifact metadata mismatch; inspect interrupted checkpoint writes')
    model.load_state_dict(best['model']);model.eval()
    final_metrics,z,y=evaluate(model,loader(select_data,splits['select'],config,0,False))
    if abs(final_metrics['selection_accuracy']-best_acc)>1e-8 or abs(final_metrics['selection_nll']-best_nll)>1e-5:
        raise RuntimeError('Reloaded best model does not reproduce saved selection metrics')
    np.savez(run/'best_selection_logits.npz',logits=z,labels=y,ids=np.asarray(splits['select']))
    summary=dict(status='TEACHER_TRAINING_COMPLETE',completed_epochs=args.epochs,seed=args.seed,
        best_epoch=best_epoch,best_checkpoint=str(best_path),best_checkpoint_sha256=file_hash(best_path),
        last_checkpoint=str(last_path),selection_metrics=final_metrics,
        training_seconds=sum(row['train_seconds'] for row in history),
        selection_seconds=sum(row['selection_seconds'] for row in history),
        best_reload_verified=True,official_test_evaluated=False,
        note='Selection metrics are development metrics, not unbiased test results. Next: freeze this teacher and build compression baselines.',finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(run/'training_summary.json',summary)
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        axes[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Train')
        axes[0].plot([r['epoch'] for r in history],[r['selection_nll'] for r in history],label='Selection')
        axes[0].set(xlabel='Epoch',ylabel='Loss / NLL');axes[0].legend()
        axes[1].plot([r['epoch'] for r in history],[r['selection_accuracy'] for r in history]);axes[1].set(xlabel='Epoch',ylabel='Selection accuracy (%)')
        fig.tight_layout();fig.savefig(run/'learning_curves.png',dpi=160);plt.close(fig)
    except ImportError:print('matplotlib unavailable: history.csv was saved; plot omitted.',flush=True)
    print('\n'+json.dumps(summary,indent=2),flush=True)
    print('\nTEACHER TRAINING COMPLETE. Keep best.pt, last.pt, history.csv and manifests in Drive.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--warmup-epochs',type=int,default=2)
    p.add_argument('--microbatch',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    try:main(args)
    except torch.cuda.OutOfMemoryError:
        print('CUDA OOM: do not change settings inside an existing run silently. Restart and inspect the saved config; retry the same microbatch after releasing other models, or record a protocol change in a new run folder.',file=sys.stderr)
        raise
