"""Postprocess shared legal-acquisition NPZ trials; no gameplay resimulation.
All pairs and triangles in graph_data.json are evaluated exactly on the sampled
trials. Portfolio unions are counterfactual fixed-policy potential, not wins.
"""
import argparse, csv, json, heapq
from pathlib import Path
import numpy as np
from numba import njit, prange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

@njit(inline='always')
def pop(x):
    x=x-((x>>np.uint64(1)) & np.uint64(0x5555555555555555))
    x=(x & np.uint64(0x3333333333333333))+((x>>np.uint64(2)) & np.uint64(0x3333333333333333))
    x=(x+(x>>np.uint64(4))) & np.uint64(0x0f0f0f0f0f0f0f0f)
    return (x*np.uint64(0x0101010101010101))>>np.uint64(56)

@njit(parallel=True)
def unions(bits, combos):
    out=np.zeros(len(combos),np.int64)
    for i in prange(len(combos)):
        a,b,c=combos[i]; total=0
        for k in range(bits.shape[1]):
            v=bits[a,k]|bits[b,k]
            if c>=0: v|=bits[c,k]
            total+=int(pop(v))
        out[i]=total
    return out

def pack(times,h):
    b=np.packbits((times<=h).T,axis=1,bitorder='little')
    b=np.pad(b,((0,0),(0,(-b.shape[1])%8)))
    return np.ascontiguousarray(b).view(np.uint64)

def graph_candidates(g,ids):
    ix={v:i for i,v in enumerate(ids)}; adj=[{} for _ in ids]; pairs=[]; dist=[]
    if {n['id'] for n in g['nodes']}!=set(ids): raise ValueError('Graph and NPZ hand IDs differ')
    for e in g['edges']:
        a,b=sorted((ix[e['source']],ix[e['target']])); d=int(e['distance'])
        if a==b: continue
        if b in adj[a]:
            if adj[a][b]!=d: raise ValueError('Conflicting edge distances')
            continue
        adj[a][b]=adj[b][a]=d; pairs.append((a,b,-1));dist.append(d)
    triples=[]; td=[]
    for a,b,_ in pairs:
        for c in sorted(adj[a].keys() & adj[b].keys()):
            if c>b: triples.append((a,b,c));td.append(max(adj[a][b],adj[a][c],adj[b][c]))
    return np.array(pairs,dtype=np.int32).reshape(-1,3),np.array(dist),np.array(triples,dtype=np.int32).reshape(-1,3),np.array(td)

def write(path,fields,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',default='../graph_data.json');p.add_argument('--hands',default='../mahjong/mahjong_2026.json')
    p.add_argument('--prefix',default='legal_acquisition',help='NPZ prefix before _j0.npz')
    p.add_argument('--out',default='portfolio_results');p.add_argument('--jokers',nargs='+',type=int,default=list(range(6)))
    p.add_argument('--horizons',nargs='+',type=int,default=[20,40,60,80,99]);p.add_argument('--top',type=int,default=20)
    p.add_argument('--max-distance',type=int,default=6);p.add_argument('--curve-top',type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if min(a.top,a.curve_top,a.max_distance)<1 or min(a.horizons)<1: p.error('positive limits required')
    g=json.loads(Path(a.graph).read_text());hands=json.loads(Path(a.hands).read_text()); ids=list(hands)
    pairs,pd,triples,td=graph_candidates(g,ids)
    pairs,pd=pairs[pd<=a.max_distance],pd[pd<=a.max_distance];triples,td=triples[td<=a.max_distance],td[td<=a.max_distance]
    print(f'{len(pairs):,} pairs; {len(triples):,} mutually adjacent triplets',flush=True)
    dashboard={'nodes':[{'id':h,'section':hands[h]['section'],'tiles':hands[h]['tiles'],'concealed':hands[h]['concealed']} for h in ids], 'edges':[[int(x),int(y),int(d)] for (x,y,_),d in zip(pairs,pd)],'conditions':{}}
    frontier=[]; ranks=[]; hand_curves=[]; portfolio_curves=[]
    for j in a.jokers:
        with np.load(f'{a.prefix}_j{j}.npz',allow_pickle=False) as z:
            src=list(z['hand_ids'].astype(str));times=z['completion_times'];events=int(z['events'])
            if int(z['starting_jokers'])!=j: raise ValueError('Wrong joker condition')
            if len(src)!=len(set(src)) or set(src)!=set(ids) or times.ndim!=2 or times.shape[1]!=len(src): raise ValueError('NPZ hand IDs or shape mismatch')
            if src!=ids: times=times[:,[src.index(h) for h in ids]]
        n=len(times)
        if not n or np.any((times!=255)&((times<1)|(times>events))): raise ValueError('Invalid completion times')
        hs=sorted(set([h for h in a.horizons if h<=events]+[events])); condition={}; selected=set()
        for h in hs:
            print(f'j={j}, horizon={h}, trials={n:,}',flush=True)
            bits=pack(times,h);single=(times<=h).sum(0);pc=unions(bits,pairs);tc=unions(bits,triples)
            edge_data=[]
            for (x,y,_),u in zip(pairs,pc):
                joint=int(single[x]+single[y]-u);edge_data.append([int(u),joint])
            top_ui={}
            for size,combos,ds,counts in [(2,pairs,pd,pc),(3,triples,td,tc)]:
                for limit in range(1,a.max_distance+1):
                    eligible=np.flatnonzero(ds<=limit)
                    order=eligible[np.argsort(-counts[eligible],kind='stable')[:a.top]]
                    ui=[]
                    for rank,k in enumerate(order,1):
                        members=tuple(int(x) for x in combos[k] if x>=0);u=int(counts[k]);best=int(max(single[list(members)]))
                        ranks.append([j,h,size,limit,rank,*[ids[x] for x in members],*([''] if size==2 else []),int(ds[k]),n,u,u/n,best/n,(u-best)/n])
                        ui.append([list(members),u,int(ds[k]),best]);
                        if rank==1: selected.add(members)
                    top_ui[f'{size}:{limit}']=ui
                    frontier.append([j,h,size,limit,len(eligible),int(counts[order[0]])/n if len(order) else float('nan')])
            condition[str(h)]={'n':n,'single':single.tolist(),'edges':edge_data,'top':top_ui}
        dashboard['conditions'][str(j)]=condition
        # Exact empirical CDF for each individual hand and selected portfolios.
        grid=np.arange(events+1)
        cdf=np.empty((len(ids),events+1))
        for i,hid in enumerate(ids):
            cdf[i]=np.cumsum(np.bincount(times[:,i],minlength=256)[:events+1])/n
            hand_curves.extend((j,hid,int(t),float(v)) for t,v in zip(grid,cdf[i]))
        curves=[]
        for members in sorted(selected):
            earliest=times[:,list(members)].min(1); y=np.cumsum(np.bincount(earliest,minlength=256)[:events+1])/n
            label=' + '.join(ids[i] for i in members);curves.append((label,y))
            portfolio_curves.extend((j,label,int(t),float(v)) for t,v in zip(grid,y))
        fig,ax=plt.subplots(figsize=(12,7))
        for i in np.argsort(-cdf[:,-1])[:a.curve_top]: ax.plot(grid,100*cdf[i],label=ids[i])
        ax.set(xlabel='Acquisition events',ylabel='Completion probability (%)',title=f'{j} starting jokers — individual hand CDFs');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'hand_curves_j{j}.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(13,7))
        for label,y in sorted(curves,key=lambda x:-x[1][-1])[:a.curve_top]: ax.plot(grid,100*y,label=label)
        ax.set(xlabel='Acquisition events',ylabel='Portfolio completion potential (%)',title=f'{j} starting jokers — best portfolios across horizons');ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'portfolio_curves_j{j}.png',dpi=150);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
        for size,ax in zip((2,3),axs):
            for h in hs:
                rows=[r for r in frontier if r[:3]==[j,h,size]];ax.plot([r[3] for r in rows],[100*r[5] for r in rows],marker='o',label=f'Event {h}')
            ax.set(xlabel='Maximum pairwise pivot distance',title=f'{size}-hand portfolios');ax.grid(alpha=.2);ax.legend()
        axs[0].set_ylabel('Best portfolio potential (%)');fig.tight_layout();fig.savefig(out/f'distance_frontier_j{j}.png',dpi=150);plt.close(fig)
    write(out/'portfolio_rankings.csv',['starting_jokers','horizon','size','distance_limit','rank','hand_a','hand_b','hand_c','actual_max_distance','trials','union_wins','portfolio_probability','best_single_probability','incremental_probability'],ranks)
    write(out/'distance_frontier.csv',['starting_jokers','horizon','size','distance_limit','candidate_count','best_probability'],frontier)
    write(out/'hand_completion_curves.csv',['starting_jokers','hand_id','event','probability'],hand_curves)
    write(out/'portfolio_completion_curves.csv',['starting_jokers','portfolio','event','probability'],portfolio_curves)
    (out/'interactive_graph.html').write_text(HTML.replace('__DATA__',json.dumps(dashboard,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    print('Saved results to',out.resolve())

HTML=r'''<!doctype html><html><head><meta charset="utf-8"><title>Mahjong portfolio explorer</title><style>
body{font:14px system-ui;margin:20px;color:#182b38}select,input{padding:5px;margin:5px}canvas{width:100%;height:620px;border:1px solid #ccc}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}tr:hover{background:#e5f3ee;cursor:pointer}#detail{white-space:pre-wrap}small{color:#52616b}</style></head><body><h1>Mahjong portfolio explorer</h1><p>Counterfactual union of fixed-target completions, not a playable policy or competitive win rate. Click a portfolio or a node to inspect its neighborhood.</p><div>Jokers <select id="j"></select> Horizon <select id="h"></select> Size <select id="size"><option>2</option><option selected>3</option></select> Max distance <select id="d"></select> Edge weight <select id="metric"><option value="rescue">Rescue from selected source</option><option value="union">Pair union</option><option value="joint">Joint completion</option><option value="option">Incremental option</option></select> <input id="search" placeholder="Exact hand ID"><button id="find">Find</button><button id="all">Global graph</button></div><canvas id="canvas"></canvas><p id="detail"></p><small>Node size = individual completion probability; edge width = selected probability metric; orange = highlighted portfolio. Directional rescue uses the selected node as source; global edges use mean of both directions.</small><h2>Top portfolios</h2><table><thead><tr><th>Rank</th><th>Hands</th><th>Distance</th><th>Union</th><th>Gain over best single</th></tr></thead><tbody id="rows"></tbody></table><script>
const D=__DATA__, $=x=>document.getElementById(x), C=$('canvas'),ctx=C.getContext('2d');let focus=null,highlight=[],pos=[],state;
function options(el,arr){el.replaceChildren(...arr.map(x=>new Option(x,x)))}options($('j'),Object.keys(D.conditions));options($('d'),Array.from({length:Math.max(...D.edges.map(e=>e[2]))},(_,i)=>i+1));$('d').value=Math.max(...D.edges.map(e=>e[2]));
function horizons(){options($('h'),Object.keys(D.conditions[$('j').value]));$('h').selectedIndex=$('h').length-1}horizons();
const pct=x=>(100*x).toFixed(3)+'%';function refresh(){state=D.conditions[$('j').value][$('h').value];let rows=state.top[$('size').value+':'+$('d').value]||[];$('rows').replaceChildren(...rows.map((r,i)=>{let tr=document.createElement('tr');[i+1,r[0].map(k=>D.nodes[k].id).join(' + '),r[2],pct(r[1]/state.n),pct((r[1]-r[3])/state.n)].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});tr.onclick=()=>{highlight=r[0];focus=r[0][0];draw()};return tr}));draw()}
function weight(e,k){let [a,b]=e,[u,q]=state.edges[k],pa=state.single[a],pb=state.single[b],n=state.n,m=$('metric').value;let f=(x,y)=>m==='option'?(y-q)/n:(n-x? (y-q)/(n-x):0);return m==='union'?u/n:m==='joint'?q/n:focus===a?f(pa,pb):focus===b?f(pb,pa):(f(pa,pb)+f(pb,pa))/2}
function draw(){let w=C.clientWidth,h=C.clientHeight;C.width=w;C.height=h;let visible=new Set(focus===null?D.nodes.map((_,i)=>i):[focus,...highlight]);let lim=+$('d').value;if(focus!==null)D.edges.forEach(([a,b,d])=>{if(d<=lim&&(a===focus||b===focus))visible.add(a===focus?b:a)});let nodes=[...visible].sort((a,b)=>a-b);pos=[];let ring=nodes.filter(i=>i!==focus);ring.forEach((i,k)=>{let t=2*Math.PI*k/ring.length;let rad=focus===null?(.55+.42*((k%7)/6)): .87;pos[i]=[w/2+Math.cos(t)*(w/2-35)*rad,h/2+Math.sin(t)*(h/2-35)*rad]});if(focus!==null)pos[focus]=[w/2,h/2];let edges=[];D.edges.forEach((e,k)=>{if(e[2]<=lim&&visible.has(e[0])&&visible.has(e[1]))edges.push([e,weight(e,k)])});let max=Math.max(.000001,...edges.map(x=>x[1]));for(let [e,v] of edges){let [a,b]=e;ctx.beginPath();ctx.moveTo(...pos[a]);ctx.lineTo(...pos[b]);let hi=highlight.includes(a)&&highlight.includes(b);ctx.strokeStyle=hi?'#e48b24':`rgba(45,110,130,${.06+.65*v/max})`;ctx.lineWidth=hi?4:.3+3*v/max;ctx.stroke()}for(let i of nodes){let [x,y]=pos[i],r=(focus===null?2:5)+Math.sqrt(state.single[i]/state.n)*17;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=highlight.includes(i)?'#e48b24':i===focus?'#172c45':'#367c91';ctx.fill();if(focus!==null){ctx.font='10px system-ui';ctx.fillStyle='#172c45';ctx.fillText(D.nodes[i].id,x+7,y-6)}}$('detail').textContent=focus===null?'Global view — '+nodes.length+' hands':D.nodes[focus].id+' | '+D.nodes[focus].tiles.join(' ')+' | '+pct(state.single[focus]/state.n)+(highlight.length?'\nPortfolio: '+highlight.map(i=>D.nodes[i].id).join(' + '):'')}
C.onclick=e=>{let r=C.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,best=Infinity,hit=null;pos.forEach((p,i)=>{let d=Math.hypot(p[0]-x,p[1]-y);if(d<best){best=d;hit=i}});if(best<20){focus=hit;highlight=[];draw()}};$('find').onclick=()=>{let i=D.nodes.findIndex(n=>n.id===$('search').value.trim());if(i>=0){focus=i;highlight=[];draw()}else alert('Hand ID not found')};$('all').onclick=()=>{focus=null;highlight=[];draw()};$('j').onchange=()=>{horizons();refresh()};['h','size','d','metric'].forEach(k=>$(k).onchange=refresh);window.onresize=draw;refresh();</script></body></html>'''

if __name__=='__main__':main()
