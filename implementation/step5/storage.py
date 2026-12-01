"""Uncompressed inference artifacts: dense FP32, FP32/INT32 CSR, or per-channel INT8."""
from pathlib import Path
import json
import zipfile
import numpy as np


def quantize_channelwise(weight):
    w=np.asarray(weight,dtype=np.float32);flat=w.reshape(w.shape[0],-1)
    maximum=np.max(np.abs(flat),axis=1)
    scale=np.where(maximum==0,np.float32(1),maximum/np.float32(127)).astype(np.float32)
    q=np.clip(np.rint(flat/scale[:,None]),-127,127).astype(np.int8).reshape(w.shape)
    return q,scale


def to_csr(weight):
    w=np.asarray(weight,dtype=np.float32)
    if w.ndim!=2:raise ValueError('CSR format expects a matrix')
    rows,cols=np.nonzero(w)
    if max(w.shape)>np.iinfo(np.int32).max or len(cols)>np.iinfo(np.int32).max:raise ValueError('INT32 CSR capacity exceeded')
    pointers=np.concatenate(([0],np.cumsum(np.bincount(rows,minlength=w.shape[0])))).astype(np.int32)
    return w[rows,cols].astype(np.float32),cols.astype(np.int32),pointers


def from_csr(values,columns,pointers,shape):
    out=np.zeros(shape,dtype=np.float32)
    rows=np.repeat(np.arange(shape[0]),np.diff(pointers))
    out[rows,columns]=values
    return out


def write_artifact(path,state,kind,sparse_names=(),quant_names=(),extra=None):
    path=Path(path);arrays={};entries=[]
    sparse_names=set(sparse_names);quant_names=set(quant_names)
    if sparse_names & quant_names:raise ValueError('A tensor cannot be both CSR and INT8 here')
    for i,name in enumerate(sorted(state)):
        w=np.ascontiguousarray(state[name]);prefix=f'a{i:04d}'
        if np.issubdtype(w.dtype,np.floating):w=w.astype(np.float32,copy=False)
        if not np.isfinite(w).all():raise ValueError('Nonfinite tensor '+name)
        entry=dict(name=name,shape=list(w.shape),dtype=str(w.dtype))
        if name in sparse_names:
            values,columns,pointers=to_csr(w)
            keys=[prefix+'v',prefix+'c',prefix+'p']
            arrays.update(dict(zip(keys,[values,columns,pointers])))
            entry.update(format='csr_fp32_int32',keys=keys,nnz=len(values))
        elif name in quant_names:
            q,scale=quantize_channelwise(w);keys=[prefix+'q',prefix+'s']
            arrays.update(dict(zip(keys,[q,scale])));entry.update(format='int8_per_output_channel',keys=keys)
        else:
            arrays[prefix]=w;entry.update(format='dense',keys=[prefix])
        entries.append(entry)
    manifest=dict(version=1,kind=kind,execution='reload as dense FP32',entries=entries,extra=extra or {})
    arrays['metadata']=np.frombuffer(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode(),dtype=np.uint8)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:np.savez(f,**arrays)
    tmp.replace(path)
    with zipfile.ZipFile(path) as z:
        if not all(x.compress_type==zipfile.ZIP_STORED for x in z.infolist()):raise RuntimeError('Artifact must be uncompressed')
    payload=sum(a.nbytes for key,a in arrays.items() if key!='metadata')
    return dict(path=str(path),bytes=path.stat().st_size,tensor_payload_bytes=payload,
                metadata_and_container_bytes=path.stat().st_size-payload,kind=kind,
                sparse_nonzeros=sum(e.get('nnz',0) for e in entries))


def read_artifact(path):
    with np.load(path,allow_pickle=False) as d:
        manifest=json.loads(d['metadata'].tobytes().decode());state={}
        if manifest['version']!=1:raise ValueError('Unsupported artifact version')
        for e in manifest['entries']:
            keys=e['keys'];shape=tuple(e['shape'])
            if e['format']=='dense':w=d[keys[0]].copy()
            elif e['format']=='csr_fp32_int32':w=from_csr(d[keys[0]],d[keys[1]],d[keys[2]],shape)
            elif e['format']=='int8_per_output_channel':
                q=d[keys[0]].astype(np.float32).reshape(shape[0],-1)
                w=(q*d[keys[1]][:,None]).reshape(shape)
            else:raise ValueError('Unknown stored tensor format')
            state[e['name']]=w
    return state,manifest


def make_global_masks(state,names,rank,k):
    p=sum(state[n].size for n in names)
    if not 0<=k<=p:raise ValueError('Invalid survivor budget')
    flat=np.zeros(p,dtype=bool);flat[rank[:k]]=True
    masks={};start=0
    for name in names:
        size=state[name].size;masks[name]=flat[start:start+size].reshape(state[name].shape).copy();start+=size
    return masks


def apply_masks(state,masks):
    return {n:np.where(masks[n],v,np.float32(0)) if n in masks else v for n,v in state.items()}
