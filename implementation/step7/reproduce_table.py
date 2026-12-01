"""Recompute raw-prediction metrics and LaTeX tables from real saved logits."""
import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CORRUPTIONS = ('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')
HELDOUT = set(CORRUPTIONS[7:])
REQUIRED = {'path','model','seed','condition','severity','storage_bytes','matched'}


def metrics(logits, labels, ids):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    ids = np.asarray(ids).astype(str)
    if z.ndim != 2 or z.shape[1] != 100 or y.shape != (len(z),) or ids.shape != y.shape or len(z) == 0:
        raise ValueError('Expected nonempty logits [N,100], labels [N], ids [N]')
    if not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= 100)) or not np.isfinite(z).all():
        raise ValueError('Invalid labels or nonfinite logits')
    if len(set(ids)) != len(ids):
        raise ValueError('Image IDs must be unique within a condition')
    order = np.argsort(ids, kind='stable')
    z, y, ids = z[order], y[order], ids[order]
    shifted = z - z.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    p = np.exp(logp)
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    nll = -logp[np.arange(len(y)), y].mean()
    bs = (np.square(p).sum(axis=1) - 2*p[np.arange(len(y)), y] + 1).mean()
    bins = np.clip(np.ceil(confidence*15).astype(int)-1, 0, 14)
    ece = sum(np.mean(bins == b)*abs(correct[bins == b].mean()-confidence[bins == b].mean()) for b in range(15) if np.any(bins == b))
    rank = np.lexsort((ids, -confidence))
    risk = np.cumsum(~correct[rank])/np.arange(1,len(y)+1)
    fingerprint = hashlib.sha256('\n'.join(f'{i}:{int(v)}' for i,v in zip(ids,y)).encode()).hexdigest()
    return dict(n=len(y),accuracy=100*correct.mean(),nll=float(nll),brier=float(bs),ece_pp=100*float(ece),aurc=float(risk.mean()),input_hash=fingerprint)


def tex_escape(s):
    repl = {'\\':r'\textbackslash{}','_':r'\_','&':r'\&','%':r'\%','#':r'\#','{':r'\{','}':r'\}','$':r'\$'}
    return ''.join(repl.get(c,c) for c in str(s))


def mean_sd(values, digits=3, latex=False):
    a = np.asarray(values,float)
    if len(a) == 1:
        return f'{a[0]:.{digits}f}'
    token = r'$\pm$' if latex else '+/-'
    return f'{a.mean():.{digits}f} {token} {a.std(ddof=1):.{digits}f}'


def run(manifest, out):
    manifest, out = Path(manifest).resolve(), Path(out)
    with manifest.open(newline='') as f:
        reader = csv.DictReader(f)
        if not REQUIRED <= set(reader.fieldnames or []):
            raise ValueError('Manifest columns required: '+','.join(sorted(REQUIRED)))
        rows = list(reader)
    if not rows:
        raise ValueError('No measured runs supplied: manifest is empty; no table generated')
    seen, fingerprints, sizes = set(), {}, {}
    measured = []
    for row in rows:
        model, condition = row['model'].strip(), row['condition'].strip()
        seed, severity, storage = int(row['seed']), int(row['severity']), int(row['storage_bytes'])
        if not model or storage <= 0 or condition not in ('clean',)+CORRUPTIONS:
            raise ValueError('Invalid model, storage size, or condition')
        if severity not in ([0] if condition == 'clean' else range(1,6)):
            raise ValueError('Clean uses severity 0; corruption severity must be 1..5')
        temperature=float(row.get('temperature') or 1.)
        if not np.isfinite(temperature) or temperature<=0:raise ValueError('Temperature must be finite and positive')
        matched = row['matched'].strip().lower()
        if matched not in ('true','false','reference'):
            raise ValueError('matched must be true, false, or reference')
        key = model, seed, condition, severity
        if key in seen:
            raise ValueError('Duplicate manifest row: '+str(key))
        seen.add(key)
        sizekey = model,seed
        if sizekey in sizes and sizes[sizekey] != (storage,matched,temperature):
            raise ValueError('Artifact size/match status differs across conditions')
        sizes[sizekey] = storage,matched,temperature
        file = Path(row['path'])
        if not file.is_absolute():
            file = manifest.parent/file
        with np.load(file,allow_pickle=False) as d:
            m = metrics(np.asarray(d['logits'],dtype=np.float64)/temperature,d['labels'],d['ids'])
        conditionkey = condition,severity
        if conditionkey in fingerprints and fingerprints[conditionkey] != (m['n'],m['input_hash']):
            raise ValueError('Models/seeds evaluated on different image IDs or labels: '+str(conditionkey))
        fingerprints[conditionkey] = m['n'],m['input_hash']
        measured.append(dict(model=model,seed=seed,condition=condition,severity=severity,storage_bytes=storage,matched=matched,temperature=temperature,**m))
    byrun = defaultdict(list)
    for r in measured:
        byrun[(r['model'],r['seed'])].append(r)
    expected = {('clean',0)} | {(c,s) for c in CORRUPTIONS for s in range(1,6)}
    summary = []
    for (model,seed), records in sorted(byrun.items()):
        available = {(r['condition'],r['severity']) for r in records}
        if available != expected:
            raise ValueError(f'{model} seed {seed}: need clean plus all 75 conditions; missing {sorted(expected-available)}')
        clean = next(r for r in records if r['condition']=='clean')
        corrupt = [r for r in records if r['condition']!='clean']
        if len({r['n'] for r in records}) != 1:
            raise ValueError('Use the same full/subset sample count for clean and corrupted evaluation in this utility')
        row = dict(model=model,seed=seed,n_per_condition=clean['n'],storage_bytes=clean['storage_bytes'],matched=clean['matched'],clean_accuracy=clean['accuracy'])
        for prefix,part in [('corrupt',corrupt),('heldout',[r for r in corrupt if r['condition'] in HELDOUT])]:
            for metric in ('accuracy','nll','brier','ece_pp','aurc'):
                row[prefix+'_'+metric] = float(np.mean([r[metric] for r in part]))
        summary.append(row)
    bymodel = defaultdict(list)
    for row in summary:
        bymodel[row['model']].append(row)
    grouped=[]
    table=[r'\begin{tabular}{@{}lcccccc@{}}',r'\toprule',r'Model & Seeds & Clean acc. & Corrupt acc. & ECE & NLL & BS\\',r'\midrule']
    storage_table=[r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',r'Model & Seeds & Test $N$ & MB & Matched\\',r'\midrule']
    for model, records in sorted(bymodel.items()):
        seedset = ','.join(str(r['seed']) for r in records)
        nset = ','.join(str(n) for n in sorted({r['n_per_condition'] for r in records}))
        vals = [mean_sd([r[k] for r in records], 2 if 'accuracy' in k or 'ece' in k else 3, True) for k in ('clean_accuracy','corrupt_accuracy','corrupt_ece_pp','corrupt_nll','corrupt_brier')]
        table.append(tex_escape(model)+' & '+str(len(records))+' & '+' & '.join(vals)+r'\\')
        matchset = '/'.join(sorted({r['matched'] for r in records}))
        mb = mean_sd([r['storage_bytes']/1e6 for r in records],3,True)
        storage_table.append(' & '.join((tex_escape(model),str(len(records)),nset,mb,tex_escape(matchset)))+r'\\')
        g=dict(model=model,seed_ids=seedset,seed_count=len(records),n_per_condition=nset,matched=matchset)
        for key in records[0]:
            if key in ('model','seed','matched','n_per_condition'):continue
            values=[float(r[key]) for r in records]
            g[key+'_mean']=float(np.mean(values));g[key+'_sample_sd']=float(np.std(values,ddof=1)) if len(values)>1 else ''
        grouped.append(g)
    for t in (table,storage_table):t.extend([r'\bottomrule',r'\end{tabular}'])
    out.mkdir(parents=True,exist_ok=True)
    for name, data in [('per_condition.csv',measured),('per_seed.csv',summary),('main_table.csv',grouped)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (out/'main_table.tex').write_text('\n'.join(table)+'\n')
    (out/'storage_table.tex').write_text('\n'.join(storage_table)+'\n')
    (out/'TABLE_SCOPE.txt').write_text('Raw predictions only. Corrupt metrics are macro-averages of 75 conditions; heldout fields use 40 weather/digital conditions. SD is across seeds, blank for n=1. Sample counts and seed IDs are in main_table.csv. Models may have different seed sets: disclose or rerun matched seeds before paired comparisons.\n')
    print(f'Validated {len(measured)} conditions across {len(byrun)} model/seed runs. Generated {out}/main_table.tex')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--out',default='results')
    args=parser.parse_args()
    try:
        run(args.manifest,args.out)
    except (ValueError,OSError,KeyError) as e:
        parser.exit(2,'Reproduction failed: '+str(e)+'\n')
