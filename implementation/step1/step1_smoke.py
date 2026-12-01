"""GPU smoke test and timing pilot for Team 12. This is NOT teacher training."""
import argparse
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
import torchvision
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import timm

MODEL_NAME = 'deit_small_patch16_224.fb_in1k'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def sync():
    torch.cuda.synchronize()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str)+'\n')


def make_splits(labels, split_seed=12):
    labels = np.asarray(labels)
    rng = np.random.default_rng(split_seed)
    result = {name: [] for name in ('train','search','select','temperature')}
    for c in range(100):
        indices = np.flatnonzero(labels == c)
        if len(indices) != 500:
            raise ValueError(f'Expected 500 training examples/class; class {c}: {len(indices)}')
        indices = rng.permutation(indices)
        result['search'].extend(indices[:20].tolist())
        result['select'].extend(indices[20:35].tolist())
        result['temperature'].extend(indices[35:50].tolist())
        result['train'].extend(indices[50:].tolist())
    for key in result:
        result[key] = sorted(result[key])
    return result


def check_splits(splits):
    expected = dict(train=45000, search=2000, select=1500, temperature=1500)
    seen = set()
    for key, n in expected.items():
        assert len(splits[key]) == n and len(set(splits[key])) == n
        assert not seen.intersection(splits[key]), 'Overlapping data partitions'
        seen.update(splits[key])
    assert seen == set(range(50000))


def make_model(pretrained=True):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=100,
                             drop_rate=0., drop_path_rate=0.)


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)


def make_scheduler(optimizer):
    # Smoke-test scheduler only. The full teacher needs the planned warmup/cosine schedule.
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k,v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def atomic_save(value, path):
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def fixed_batch_update(model, optimizer, scheduler, x, y, repeats):
    """Replay exactly the same fixed microbatch to test state restoration, not learning."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total=0.
    for _ in range(repeats):
        loss=nn.functional.cross_entropy(model(x),y)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        (loss/repeats).backward()
        total+=loss.item()/repeats
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise RuntimeError('Nonfinite gradients')
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return total


def verify_resume(model, optimizer, scheduler, x, y, repeats, run_dir, config):
    checkpoint_path=run_dir/'smoke_checkpoint.pt'
    fixed_batch_update(model,optimizer,scheduler,x,y,repeats)
    model.eval()
    with torch.inference_mode():
        reference_logits=model(x).detach().cpu().clone()
    state=dict(kind='smoke_test_not_a_trained_teacher',model_name=MODEL_NAME,num_classes=100,
               completed_epochs=0,optimizer_steps=1,config=config,
               model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),
               scheduler=scheduler.state_dict(),rng=rng_state(),
               resume_scope='fixed-microbatch optimizer replay only; not mid-epoch DataLoader replay')
    atomic_save(state,checkpoint_path)
    print(f'Checkpoint saved: {checkpoint_path}',flush=True)
    # Compute one uninterrupted update as the reference.
    reference_loss=fixed_batch_update(model,optimizer,scheduler,x,y,repeats)
    expected=cpu_tree(model.state_dict())
    expected_scheduler=scheduler.state_dict()
    # Only load this self-created checkpoint. Python/NumPy RNG states require weights_only=False.
    restored=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    model.load_state_dict(restored['model'])
    optimizer.load_state_dict(restored['optimizer'])
    scheduler.load_state_dict(restored['scheduler'])
    restore_rng(restored['rng'])
    model.eval()
    with torch.inference_mode():
        actual_logits=model(x).detach().cpu()
    torch.testing.assert_close(actual_logits,reference_logits,rtol=1e-5,atol=1e-6)
    resumed_loss=fixed_batch_update(model,optimizer,scheduler,x,y,repeats)
    maximum_difference=0.
    for key,value in model.state_dict().items():
        actual=value.detach().cpu()
        torch.testing.assert_close(actual,expected[key],rtol=1e-5,atol=1e-6)
        if actual.is_floating_point():
            maximum_difference=max(maximum_difference,float((actual-expected[key]).abs().max()))
    assert scheduler.state_dict()==expected_scheduler
    if not math.isclose(reference_loss,resumed_loss,rel_tol=1e-5,abs_tol=1e-6):
        raise RuntimeError('Resumed loss differs from uninterrupted loss')
    info=dict(checkpoint_path=str(checkpoint_path),checkpoint_sha256=file_sha256(checkpoint_path),
              checkpoint_bytes=checkpoint_path.stat().st_size,logits_reload_passed=True,
              optimizer_replay_passed=True,max_parameter_difference=maximum_difference,
              reference_next_loss=reference_loss,resumed_next_loss=resumed_loss,
              resume_scope=restored['resume_scope'])
    save_json(run_dir/'checkpoint_test.json',info)
    print('PASS: reloaded logits and resumed optimizer update match the uninterrupted reference.',flush=True)
    return info


def benchmark_training(model, optimizer, scheduler, loader, accumulation, steps):
    iterator=iter(loader)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    def loop(n, log=False):
        nonlocal iterator
        images=0
        for i in range(n):
            try:x,y=next(iterator)
            except StopIteration:
                iterator=iter(loader);x,y=next(iterator)
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
            loss=nn.functional.cross_entropy(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite benchmark loss')
            (loss/accumulation).backward()
            if (i+1)%accumulation==0:
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            images+=len(y)
            if log and (i+1)%20==0:
                print(f'Training timing: {i+1}/{n} microbatches',flush=True)
        return images
    loop(accumulation)
    sync();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter();images=loop(steps,True);sync()
    elapsed=time.perf_counter()-started
    return dict(microbatches=steps,optimizer_updates=steps//accumulation,images=images,
                seconds=elapsed,seconds_per_microbatch=elapsed/steps,
                images_per_second=images/elapsed,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def benchmark_inference(model, loader, steps):
    model.eval();iterator=iter(loader)
    with torch.inference_mode():
        warm_x,_=next(iterator);warm_x=warm_x.cuda(non_blocking=True)
        for _ in range(5):model(warm_x)
        sync();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter();images=0
        for _ in range(steps):
            try:x,_=next(iterator)
            except StopIteration:iterator=iter(loader);x,_=next(iterator)
            out=model(x.cuda(non_blocking=True))
            if not torch.isfinite(out).all():raise RuntimeError('Nonfinite inference output')
            images+=len(out)
        sync();elapsed=time.perf_counter()-started
    return dict(batches=steps,images=images,seconds=elapsed,images_per_second=images/elapsed,
                seconds_per_batch=elapsed/steps,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                timing_scope='DataLoader + CPU transforms + transfer + FP32 inference + output-finiteness checks, synchronized')


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. In Colab choose Runtime > Change runtime type > GPU, reconnect, and rerun.')
    if args.microbatch not in (4,8,16,32):raise ValueError('--microbatch must be 4, 8, 16, or 32')
    accumulation=128//args.microbatch
    if args.train_microbatches%accumulation:
        raise ValueError(f'--train-microbatches must be divisible by accumulation={accumulation}; try 128')
    if args.train_microbatches<=0 or args.inference_batches<=0 or args.workers<0:
        raise ValueError('Positive batch counts and nonnegative workers are required')
    root=Path(args.root).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    run_dir=root/'smoke_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_dir.mkdir(parents=True)
    seed_all(args.seed)
    config=vars(args).copy();config.update(model_name=MODEL_NAME,accumulation=accumulation,
        effective_batch=128,precision='FP32',status='SMOKE TEST ONLY, NOT TRAINED TEACHER',run_dir=str(run_dir))
    save_json(run_dir/'config.json',config)
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy','Pillow')}
    versions.update(python=sys.version,cuda_build=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(0),total_gpu_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
    save_json(run_dir/'environment.json',versions)
    (run_dir/'requirements-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    print(json.dumps(versions,indent=2),flush=True)
    mean=(.485,.456,.406);std=(.229,.224,.225)
    train_transform=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),
        transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
        transforms.ToTensor(),transforms.Normalize(mean,std)])
    eval_transform=transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
        transforms.ToTensor(),transforms.Normalize(mean,std)])
    data_dir=root/'data'
    print('Loading CIFAR-100 training images; first run downloads the dataset.',flush=True)
    train_data=datasets.CIFAR100(str(data_dir),train=True,download=True,transform=train_transform)
    eval_data=datasets.CIFAR100(str(data_dir),train=True,download=False,transform=eval_transform)
    split_file=root/'manifests'/'cifar100_split_seed12.json';split_file.parent.mkdir(parents=True,exist_ok=True)
    generated=make_splits(train_data.targets);check_splits(generated)
    if split_file.exists():
        existing=json.loads(split_file.read_text());check_splits(existing)
        if existing!=generated:raise RuntimeError('Existing split differs: preserve it and resolve before continuing; no overwrite performed')
    else:save_json(split_file,generated)
    save_json(root/'manifests'/'classes.json',train_data.classes)
    config['split_sha256']=file_sha256(split_file);save_json(run_dir/'config.json',config)
    print('PASS split counts:',{k:len(v) for k,v in generated.items()},flush=True)
    generator=torch.Generator().manual_seed(args.seed)
    shared=dict(batch_size=args.microbatch,num_workers=args.workers,pin_memory=True,
                worker_init_fn=seed_worker,persistent_workers=False)
    train_loader=DataLoader(Subset(train_data,generated['train']),shuffle=True,generator=generator,**shared)
    eval_loader=DataLoader(Subset(eval_data,generated['select']),shuffle=False,**shared)
    print('Loading ImageNet-pretrained DeiT-Small; its pretrained classifier is replaced by a new 100-class head.',flush=True)
    model=make_model(pretrained=True).cuda()
    assert len(model.blocks)==12 and model.get_classifier().out_features==100
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    config['adapted_initial_weights_sha256']=h.hexdigest()
    save_json(run_dir/'config.json',config)
    save_json(run_dir/'pretrained_config.json',getattr(model,'pretrained_cfg',{}))
    names=[name for name,module in model.named_modules() if isinstance(module,nn.Linear)]
    (run_dir/'linear_layers.txt').write_text('\n'.join(names)+'\n')
    print('PASS: 12 transformer blocks; output classes=100. Linear layers:',flush=True)
    print('\n'.join(names),flush=True)
    # Verify a full 32-image batch, chunked only if the selected microbatch is smaller.
    x32,y32=next(iter(DataLoader(Subset(eval_data,generated['select']),batch_size=32,shuffle=False,num_workers=0)))
    model.eval()
    with torch.inference_mode():
        out=torch.cat([model(chunk.cuda()) for chunk in x32.split(args.microbatch)],dim=0)
    assert tuple(out.shape)==(32,100) and torch.isfinite(out).all()
    print('PASS: CIFAR smoke output shape [32,100], finite FP32 logits.',flush=True)
    x=x32[:args.microbatch].cuda();y=y32[:args.microbatch].cuda()
    optimizer=make_optimizer(model);scheduler=make_scheduler(optimizer)
    checkpoint=verify_resume(model,optimizer,scheduler,x,y,accumulation,run_dir,config)
    train_timing=benchmark_training(model,optimizer,scheduler,train_loader,accumulation,args.train_microbatches)
    inference_timing=benchmark_inference(model,eval_loader,args.inference_batches)
    train_timing['approx_epoch_minutes_45000']=math.ceil(45000/args.microbatch)*train_timing['seconds_per_microbatch']/60
    train_timing['approx_20_epoch_hours']=20*train_timing['approx_epoch_minutes_45000']/60
    report=dict(status='PASS',config=config,environment=versions,checkpoint_test=checkpoint,
                train_timing=train_timing,inference_timing=inference_timing,
                exclusions='No validation/checkpoint I/O in training timing; no downloads or initial warmup. No paper accuracy measured.',
                next_step='Discard pilot-updated weights. Start teacher training from fresh pretrained initialization with fixed splits and a real warmup/cosine scheduler.')
    save_json(run_dir/'smoke_summary.json',report)
    print('\n'+json.dumps(report,indent=2),flush=True)
    print('\nSTEP 1 PASS. This checkpoint is a smoke-test artifact, not a trained teacher.',flush=True)
    print('Persistent outputs:',run_dir,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,help='Persistent project folder, e.g. mounted Google Drive')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--microbatch',type=int,default=32)
    parser.add_argument('--train-microbatches',type=int,default=100)
    parser.add_argument('--inference-batches',type=int,default=20)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    try:main(args)
    except torch.cuda.OutOfMemoryError:
        print('\nCUDA OUT OF MEMORY: restart runtime; reduce --microbatch to 16/8/4 and set --train-microbatches 128. Effective batch remains 128. Then rerun.',file=sys.stderr)
        raise
