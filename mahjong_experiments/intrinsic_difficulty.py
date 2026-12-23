"""Exact acquisition probabilities, using integer combinatorial counts."""
import argparse,csv
from collections import defaultdict
from functools import lru_cache
from math import comb
from common import *
@lru_cache(None)
def exact(signature, n):
    # DP state: (number of selected relevant naturals, eligible shortage).
    dp={(0,0):1}; other=144
    for supply,a,b in signature:
        other-=supply; nxt=defaultdict(int)
        for (k,d),w in dp.items():
            for x in range(a,min(supply,n-k)+1):
                shortage=max(0,b-(x-a))
                if d+shortage<=8: nxt[k+x,d+shortage]+=w*comb(supply,x)
        dp=nxt
    numerator=0
    for (k,d),w in dp.items():
        for j in range(d,9):
            z=n-k-j
            if 0<=z<=other: numerator+=w*comb(8,j)*comb(other,z)
    return numerator/comb(152,n)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--hands',default='mahjong/mahjong_2026.json'); p.add_argument('--out',default='intrinsic_difficulty.csv'); p.add_argument('--draws',type=int,nargs='+',default=[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,99]); a=p.parse_args()
    if any(not 0<=d<=139 for d in a.draws): p.error('draws must be 0..139')
    data,ids,nat,elig=load_hands(a.hands); rows=[]
    for i,h in enumerate(ids):
        sig=tuple(sorted((int(SUPPLY[t]),int(nat[i,t]),int(elig[i,t])) for t in range(J) if nat[i,t]+elig[i,t]))
        rows.append(dict(hand_id=h,section=data[h]['section'],row=data[h]['row'],**{f'p_{d}':exact(sig,13+d) for d in a.draws}))
    rows.sort(key=lambda r:r[f'p_{a.draws[-1]}'],reverse=True)
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Wrote',a.out,'hands:',len(rows),'unique DP evaluations:',exact.cache_info().misses)
if __name__=='__main__':main()
