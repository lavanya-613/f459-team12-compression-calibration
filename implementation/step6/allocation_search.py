"""Pure-NumPy fixed-budget allocation search; the evaluator is supplied by the caller."""
import numpy as np


def candidate_counts(counts,capacity,recipient,donor,delta):
    proposal=list(map(int,counts))
    proposal[recipient]+=int(delta);proposal[donor]-=int(delta)
    if proposal[donor]<0 or proposal[recipient]>capacity[recipient]:return None
    if sum(proposal)!=sum(counts):raise AssertionError('Survivor budget changed')
    return proposal


def scheduled_pairs(round_index):
    return [(a,(a+d)%12) for a in range(12) for d in (round_index+1,round_index+6)]


def search(counts,capacity,delta,evaluate,mode='rgp',rounds=3,epsilon=1e-6):
    if mode not in ('rgp','clean','random'):raise ValueError('Unknown allocation mode')
    current=list(map(int,counts));initial=evaluate(current)
    floor=float(initial['clean_accuracy'])-1.;records=[];accepted=[];rng=np.random.default_rng(12)
    def objective(m):return float(m['clean_brier'] if mode=='clean' else m['worst_brier'])
    current_metric=initial
    for t in range(rounds):
        candidates=[]
        for a,b in scheduled_pairs(t):
            proposal=candidate_counts(current,capacity,a,b,delta)
            if proposal is None:
                records.append(dict(round=t+1,recipient=a,donor=b,feasible=False,reason='count capacity'));continue
            m=evaluate(proposal);feasible=float(m['clean_accuracy'])>=floor
            item=dict(round=t+1,recipient=a,donor=b,counts=proposal,feasible=feasible,metrics=m)
            records.append(item)
            if feasible:candidates.append(item)
        if not candidates:break
        if mode=='random':chosen=candidates[int(rng.integers(len(candidates)))]
        else:
            chosen=min(candidates,key=lambda q:(objective(q['metrics']),float(q['metrics']['clean_nll']),q['recipient'],q['donor']))
            if objective(chosen['metrics'])>=objective(current_metric)-epsilon:break
        current=chosen['counts'];current_metric=chosen['metrics'];accepted.append(dict(round=t+1,recipient=chosen['recipient'],donor=chosen['donor'],metrics=current_metric))
    return dict(mode=mode,initial_counts=list(map(int,counts)),selected_counts=current,
                clean_accuracy_floor=floor,initial_metrics=initial,selected_metrics=current_metric,
                accepted_moves=accepted,trials=records,survivor_budget=sum(counts))
