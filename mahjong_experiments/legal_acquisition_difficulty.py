"""Rule-aware fixed-target completion benchmark, not a multiplayer win model.
Requires numpy and numba. See --help. Shared physical deals across all hands.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from numba import njit, prange

TILES = [f'{n}{s}' for s in 'BCD' for n in range(1, 10)] + list('NEWSRG0') + ['F', 'J']
INDEX = {t: i for i, t in enumerate(TILES)}
J = INDEX['J']
POOL = np.repeat(np.arange(36, dtype=np.int8), [4]*34+[8,8])
NEVER = 255


def encode(data):
    ids = list(data)
    natural = np.zeros((len(ids), J), np.int16)
    eligible = natural.copy()
    groups = []
    for i, h in enumerate(data.values()):
        calls = []
        for g in h['groups']:
            ts = g['tiles']
            homogeneous = len(set(ts)) == 1
            ok = homogeneous and len(ts) >= 3 and g['joker_eligible']
            if g['joker_eligible'] and not ok:
                raise ValueError(f'Invalid joker group: {ids[i]} {g}')
            for t in ts:
                (eligible if ok else natural)[i, INDEX[t]] += 1
            if ok and g['exposable'] and not h['concealed']:
                calls.append((INDEX[ts[0]], len(ts)))
        if natural[i].sum()+eligible[i].sum() != 14:
            raise ValueError(f'Not 14 tiles: {ids[i]}')
        groups.append(calls)
    gt = np.full((len(ids), 14), -1, np.int16)
    gs = np.zeros_like(gt)
    for i, calls in enumerate(groups):
        for k, (t, n) in enumerate(calls):
            gt[i,k], gs[i,k] = t,n
    return ids,natural,eligible,gt,gs


@njit
def deficiency(r, n, e):
    mandatory = 0
    flexible = 0
    for t in range(J):
        mandatory += max(0, n[t]-r[t])
        flexible += max(0, e[t]-max(0,r[t]-n[t]))
    return mandatory + max(0, flexible-r[J])


@njit
def discard(r, n, e):
    # Fixed target: keep mandatory naturals, useful eligible naturals, jokers.
    for t in range(J):
        if r[t] > n[t]+e[t]:
            r[t] -= 1
            return
    # A joker can be surplus if all remaining eligible slots are covered.
    flexible = 0
    for t in range(J):
        flexible += max(0,e[t]-max(0,r[t]-n[t]))
    if r[J] > flexible:
        r[J] -= 1
        return
    raise ValueError('No surplus tile in nonwinning rack')


@njit
def play(start, events, n, eligible, gt, gs, allow_calls):
    r = start.copy()
    e = eligible.copy()
    exposed = np.zeros(len(gt), np.bool_)
    calls = 0
    for k in range(len(events)):
        t = events[k]
        self_draw = (k+1)%4 == 0
        if not self_draw and t == J:
            continue
        r[t] += 1
        if deficiency(r,n,e) == 0:
            return k+1, calls, 1 if self_draw else 2
        if self_draw:
            discard(r,n,e)
            continue
        r[t] -= 1
        if not allow_calls:
            continue
        before = deficiency(r,n,e)
        best = -1
        best_nat = 0
        best_j = 0
        best_d = before
        # Reserve natural-only requirements; try all legal allocations of
        # matching naturals and free jokers for each possible exposure.
        for g in range(len(gt)):
            if exposed[g] or gt[g] != t:
                continue
            size = gs[g]
            max_nat = min(size-1,max(0,r[t]-n[t]))
            for used_nat in range(max_nat,-1,-1):
                used_j = size-1-used_nat
                if used_j > r[J]:
                    continue
                rr = r.copy()
                ee = e.copy()
                rr[t] -= used_nat
                rr[J] -= used_j
                ee[t] -= size
                discard(rr,n,ee)
                d = deficiency(rr,n,ee)
                if d < best_d or (d == best_d and best >= 0 and used_j < best_j):
                    best,best_nat,best_j,best_d = g,used_nat,used_j,d
        if best >= 0:
            r[t] -= best_nat
            r[J] -= best_j
            e[t] -= gs[best]
            exposed[best] = True
            discard(r,n,e)
            calls += 1
    return NEVER,calls,0


@njit(parallel=True)
def evaluate(starts, events, natural, eligible, gt, gs):
    h = len(natural)
    trials = len(starts)
    times = np.full((trials,h),NEVER,np.uint8)
    baseline = times.copy()
    calls = np.zeros((trials,h),np.uint8)
    modes = calls.copy()
    for i in prange(h):
        for k in range(trials):
            t,c,m = play(starts[k],events[k],natural[i],eligible[i],gt[i],gs[i],True)
            times[k,i],calls[k,i],modes[k,i] = t,c,m
            if gt[i,0] == -1:
                baseline[k,i] = t
            else:
                baseline[k,i] = play(starts[k],events[k],natural[i],eligible[i],gt[i],gs[i],False)[0]
    return times,baseline,calls,modes


def self_test():
    n = np.zeros(J,np.int16); e = n.copy(); r = np.zeros(36,np.int16)
    n[0]=2; e[0]=3; r[0]=1; r[J]=4
    assert deficiency(r,n,e)==1  # joker cannot fill pair
    r[0]=2; assert deficiency(r,n,e)==0
    # A concealed or pass-only hand can claim a winning natural discard.
    n[:]=0; e[:]=0; n[0]=2; r[:]=0; r[0]=1
    gt=np.full(14,-1,np.int16); gs=np.zeros_like(gt)
    assert play(r,np.array([0],np.int8),n,e,gt,gs,False)[0]==1
    # External joker cannot win, but a self-drawn joker can.
    n[:]=0; e[0]=3; r[:]=0; r[0]=2
    assert play(r,np.array([J,J,J,J],np.int8),n,e,gt,gs,False)[0]==4
    # Pung call requires two matching naturals or free jokers.
    e[:]=0; e[0]=3; n[1]=2; r[:]=0; r[0]=1; r[1]=1; r[2]=2
    gt[0]=0; gs[0]=3
    assert play(r,np.array([0],np.int8),n,e,gt,gs,True)[1]==0
    r[0]=2; r[2]=1
    assert play(r,np.array([0,1],np.int8),n,e,gt,gs,True)[:2]==(2,1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hands',default='../mahjong/mahjong_2026.json')
    p.add_argument('--trials',type=int,default=10000)
    p.add_argument('--events',type=int,default=99)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=1000)
    p.add_argument('--out',default='legal_acquisition')
    a=p.parse_args()
    if not 1<=a.events<=99 or min(a.trials,a.batch)<1:p.error('events 1..99; positive trials and batch')
    self_test()
    data=json.loads(Path(a.hands).read_text())
    ids,n,e,gt,gs=encode(data)
    rng=np.random.default_rng(a.seed)
    shape=(a.trials,len(ids))
    times=np.full(shape,NEVER,np.uint8); baseline=times.copy()
    calls=np.zeros(shape,np.uint8); modes=calls.copy()
    starts=np.zeros((a.trials,36),np.int16)
    for lo in range(0,a.trials,a.batch):
        hi=min(lo+a.batch,a.trials)
        events=np.empty((hi-lo,a.events),np.int8)
        for k in range(lo,hi):
            deal=rng.permutation(POOL)
            starts[k]=np.bincount(deal[:13],minlength=36)
            # 40 hidden opponent starting tiles; remaining 99 event slots.
            events[k-lo]=deal[53:53+a.events]
        times[lo:hi],baseline[lo:hi],calls[lo:hi],modes[lo:hi]=evaluate(starts[lo:hi],events,n,e,gt,gs)
        print(f'{hi:,}/{a.trials:,} shared deals',flush=True)
    horizons=sorted(set([x for x in (20,40,60,80) if x<=a.events]+[a.events]))
    rows=[]
    for i,hid in enumerate(ids):
        win=times[:,i]!=NEVER; base=baseline[:,i]!=NEVER
        delta=win.astype(float)-base.astype(float)
        row=dict(hand_id=hid,section=data[hid]['section'],row=data[hid]['row'],concealed=data[hid]['concealed'],trials=a.trials,completion_rate=win.mean(),pass_completion_rate=base.mean(),call_advantage=delta.mean(),paired_se=delta.std(ddof=1)/np.sqrt(a.trials) if a.trials>1 else '',wins=int(win.sum()),mean_events_if_complete=times[win,i].mean() if win.any() else '',restricted_mean_events=np.minimum(times[:,i],a.events).mean(),mean_calls=calls[:,i].mean(),discard_win_rate=(modes[:,i]==2).mean())
        for h in horizons:
            row[f'p_by_{h}']=(times[:,i]<=h).mean()
            row[f'pass_p_by_{h}']=(baseline[:,i]<=h).mean()
        rows.append(row)
    rows.sort(key=lambda r:r['completion_rate'],reverse=True)
    with open(a.out+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(a.out+'.npz',hand_ids=np.array(ids),completion_times=times,pass_completion_times=baseline,starting_racks=starts,calls=calls,win_mode=modes,events=a.events,seed=a.seed,tile_names=np.array(TILES))
    print('Top 15 (call-aware / pass-only):')
    for r in rows[:15]:print(r['hand_id'],f"{r['completion_rate']:.3%} / {r['pass_completion_rate']:.3%}")
    print('Saved',a.out+'.csv',a.out+'.npz')

if __name__=='__main__':main()
