import json
from pathlib import Path
import numpy as np
TILES = [f'{n}{s}' for s in 'BCD' for n in range(1,10)] + list('NEWSRG0') + ['F','J']
INDEX = {t:i for i,t in enumerate(TILES)}
J = INDEX['J']
SUPPLY = np.array([4]*34+[8,8], dtype=np.int16)
POOL = np.repeat(np.arange(len(TILES)), SUPPLY)
def load_hands(path):
    data=json.loads(Path(path).read_text()); ids=list(data)
    natural=np.zeros((len(ids),J),dtype=np.int16); eligible=natural.copy()
    for i,h in enumerate(data.values()):
        for g in h['groups']:
            a=eligible if g['joker_eligible'] else natural
            for t in g['tiles']: a[i,INDEX[t]]+=1
    assert np.all((natural+eligible).sum(1)==14)
    return data,ids,natural,eligible

def complete(counts,natural,eligible):
    r=counts[...,None,:J]; j=counts[...,None,J]
    return (r>=natural).all(-1) & (np.maximum(eligible-np.maximum(r-natural,0),0).sum(-1)<=j)
