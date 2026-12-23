"""Shared acquisition samples; directed option/rescue edges, exact structural distance."""
import argparse,json
from pathlib import Path
from common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--hands',default='mahjong/mahjong_2026.json');p.add_argument('--trials',type=int,default=100000);p.add_argument('--draws',type=int,default=25);p.add_argument('--seed',type=int,default=42);p.add_argument('--out',default='probability_graph');a=p.parse_args()
    if not 0<=a.draws<=139 or a.trials<1:p.error('invalid horizon or trials')
    data,ids,nat,elig=load_hands(a.hands);rng=np.random.default_rng(a.seed);H=len(ids);hits=np.zeros(H,np.int64);joint=np.zeros((H,H),np.float64); starts=[]
    for offset in range(0,a.trials,256):
        b=min(256,a.trials-offset); counts=np.zeros((b,len(TILES)),np.int16)
        for i in range(b):
            sample=rng.choice(POOL.size,13+a.draws,replace=False);counts[i]=np.bincount(POOL[sample],minlength=len(TILES))
        x=complete(counts,nat,elig).astype(np.float64);hits+=x.sum(0).astype(np.int64);joint+=x.T@x
    prob=hits/a.trials;joint/=a.trials;option=np.maximum(prob[None,:]-joint,0); rescue=np.divide(option,1-prob[:,None],out=np.full_like(option,np.nan),where=prob[:,None]<1)
    req=nat+elig;dist=14-np.minimum(req[:,None,:],req[None,:,:]).sum(-1)
    np.savez_compressed(a.out+'.npz',hand_ids=ids,probability=prob,joint=joint,option_value=option,rescue=rescue,distance=dist,trials=a.trials,draws=a.draws)
    # Embed all matrices in HTML, with a selected-node neighborhood to avoid a million rendered edges.
    payload=dict(ids=ids,labels=[' '.join(data[h]['tiles']) for h in ids],sections=[data[h]['section'] for h in ids],p=prob.tolist(),joint=joint.tolist(),option=option.tolist(),rescue=np.where(np.isnan(rescue),-1,rescue).tolist(),distance=dist.tolist(),trials=a.trials,draws=a.draws)
    template=Path(__file__).with_name('graph_template.html').read_text();Path(a.out+'.html').write_text(template.replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')),encoding='utf8');print('Wrote',a.out+'.npz and .html')
if __name__=='__main__':main()
