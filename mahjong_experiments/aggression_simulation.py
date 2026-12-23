"""Fixed-target readiness experiment. Random external offers, not real opponents."""
import argparse,csv,itertools
from math import comb,prod
from common import *

def starting_sampler(target,d,j,rng):
    # Uniform conditional physical racks: enumerate counts of target types,
    # then sample irrelevant physical tiles uniformly.
    types=np.flatnonzero(target); other=np.repeat(np.flatnonzero((target==0)&(np.arange(len(TILES))!=J)),SUPPLY[(target==0)&(np.arange(len(TILES))!=J)])
    options=[];weights=[]
    for counts in itertools.product(*(range(int(SUPPLY[t])+1) for t in types)):
        k=13-j-sum(counts)
        if not 0<=k<=len(other):continue
        if 14-min(14,sum(min(c,int(target[t])) for c,t in zip(counts,types))+j)!=d:continue
        options.append((counts,k));weights.append(prod(comb(int(SUPPLY[t]),c) for t,c in zip(types,counts))*comb(len(other),k))
    if not options:return None
    probs=np.array(weights,dtype=float);probs/=probs.sum()
    def sample():
        counts,k=options[rng.choice(len(options),p=probs)];r=np.zeros(len(TILES),np.int16);r[types]=counts;r[J]=j
        r+=np.bincount(rng.choice(other,k,replace=False),minlength=len(TILES)).astype(np.int16)
        return r
    return sample

def distance(r,req):return max(0,int(req.sum()-np.minimum(r[:J],req[:J]).sum()-r[J]))
def discard(r,req):
    # All target slots joker eligible. Retain natural matches and jokers;
    # discard surplus first. Stable deterministic tie breaking.
    excess=np.flatnonzero(r[:J]>req[:J]);
    if len(excess):r[excess[0]]-=1
    else:
        if r[J] and distance(r,req)==0:r[J]-=1
        else:raise RuntimeError('No surplus on nonwinning rack')

def play(start,wall,groups,allow_calls):
    r=start.copy();req=np.zeros(len(TILES),np.int16)
    for t,n in groups:req[t]+=n
    groups=list(groups);personal=offers=calls=0
    for step,t in enumerate(wall,1):
        # Three random external offers, then a personal draw. No turn jumps.
        if step%4==0:
            personal+=1;r[t]+=1
            if distance(r,req)==0:return step,personal,offers,calls,'self_draw'
            discard(r,req)
        else:
            offers+=1
            if t==J:continue
            r[t]+=1
            if distance(r,req)==0:return step,personal,offers,calls,'discard_win'
            r[t]-=1
            if not allow_calls:continue
            # Call only if a legal exposure strictly reduces deficiency.
            before=distance(r,req);best=None
            for gi,(g,n) in enumerate(groups):
                if g!=t:continue
                natural=min(int(r[t]),n-1);j=n-1-natural
                if j>r[J]:continue
                rr=r.copy();qq=req.copy();rr[t]-=natural;rr[J]-=j;qq[t]-=n
                discard(rr,qq);after=distance(rr,qq)
                if after<before and (best is None or after<best[0]):best=(after,gi,rr,qq)
            if best is not None:
                _,gi,r,req=best;groups.pop(gi);calls+=1
    return None,personal,offers,calls,'censored'

def main():
    p=argparse.ArgumentParser();p.add_argument('--hands',default='mahjong/mahjong_2026.json');p.add_argument('--target',default='Consecutive Run/4/001');p.add_argument('--trials',type=int,default=1000);p.add_argument('--events',type=int,default=99);p.add_argument('--seed',type=int,default=42);p.add_argument('--out',default='aggression');a=p.parse_args()
    if not 1<=a.events<=99 or a.trials<1:p.error('events must be 1..99; trials positive')
    data,*_=load_hands(a.hands);h=data[a.target];groups=[];target=np.zeros(len(TILES),np.int16)
    for g in h['groups']:
        if not g['joker_eligible'] or not g['exposable'] or len(set(g['tiles']))!=1:raise ValueError('This experiment requires an exposed all-joker-eligible target with homogeneous groups')
        t=INDEX[g['tiles'][0]];n=len(g['tiles']);groups.append((t,n));target[t]+=n
    print('Target:',a.target,h['tiles']);rng=np.random.default_rng(a.seed);raw=[];summary=[]
    for d in range(1,9):
        for j in range(6):
            sampler=starting_sampler(target,d,j,rng)
            if sampler is None:
                for mode in ['pass','call']:summary.append(dict(distance=d,jokers=j,policy=mode,status='impossible',trials=0))
                continue
            for trial in range(a.trials):
                r=sampler();assert r.sum()==13 and distance(r,target)==d and r[J]==j
                # Other players' 40 initial tiles are unobserved; randomly remove them.
                remaining=rng.permutation(np.repeat(np.arange(len(TILES)),SUPPLY-r));wall=remaining[40:40+a.events]
                for mode in ['pass','call']:
                    step,personal,offers,calls,outcome=play(r,wall,groups,mode=='call')
                    raw.append(dict(distance=d,jokers=j,trial=trial,policy=mode,events_to_win=step,personal_draws=personal,external_offers=offers,calls=calls,outcome=outcome))
            for mode in ['pass','call']:
                rows=[x for x in raw[-2*a.trials:] if x['policy']==mode];wins=[x for x in rows if x['events_to_win'] is not None];times=[x['events_to_win'] for x in wins]
                summary.append(dict(distance=d,jokers=j,policy=mode,status='ok',trials=a.trials,wins=len(wins),completion_rate=len(wins)/a.trials,mean_events_if_win=np.mean(times) if times else '',median_events_if_win=np.median(times) if times else '',mean_personal_draws_if_win=np.mean([x['personal_draws'] for x in wins]) if wins else '',restricted_mean_events=np.mean([x['events_to_win'] or a.events for x in rows]),**{f'p_by_{k}':sum(t<=k for t in times)/a.trials for k in [20,40,60,80,99] if k<=a.events}))
            print('Finished',d,j)
    for suffix,rows in [('trials',raw),('summary',summary)]:
        fields=list(dict.fromkeys(k for r in rows for k in r));
        with open(a.out+'_'+suffix+'.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
