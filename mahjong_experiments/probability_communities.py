import argparse,csv,json,math
from pathlib import Path
import networkx as nx

def main():
 p=argparse.ArgumentParser(); p.add_argument('--graph',default='graph_data.json'); p.add_argument('--template',default='graph_visualization.html'); p.add_argument('--prefix',default='legal_acquisition'); p.add_argument('--out',default='probability_communities'); p.add_argument('--resolution',type=float,default=1); a=p.parse_args()
 data=json.loads(Path(a.graph).read_text()); nodes=data['nodes']; edges=data['edges']; ids={n['id'] for n in nodes}; G=nx.Graph(); G.add_nodes_from(sorted(ids)); G.add_weighted_edges_from((e['source'],e['target'],(14-e['distance'])/14) for e in edges); base=list(nx.community.louvain_communities(G,seed=42,resolution=a.resolution)); configs={}; rows=[]
 for j in range(6):
  with open(f'{a.prefix}_j{j}.csv',newline='') as f: r={x['hand_id']:x for x in csv.DictReader(f)}
  if set(r)!=ids: raise ValueError('Hand IDs differ from graph')
  for t in (20,40,60,80,99):
   prob={i:float(r[i][f'p_by_{t}']) for i in ids}; H=nx.Graph(); H.add_nodes_from(sorted(ids)); H.add_weighted_edges_from((e['source'],e['target'],(14-e['distance'])/14*math.sqrt(prob[e['source']]*prob[e['target']])) for e in edges if prob[e['source']]*prob[e['target']]>0)
   communities=list(nx.community.louvain_communities(H,seed=42,resolution=a.resolution)) if H.size(weight='weight') else [{i} for i in sorted(ids)]
   for mode,groups in [('weighted',communities),('structural',base)]:
    stats=[]; membership={}
    for k,c in enumerate(groups):
     members=sorted(c,key=lambda i:(-prob[i],i)); mass=sum(prob[i] for i in c); internal=H.subgraph(c).size(weight='weight'); stats.append(dict(id=k,size=len(c),mass=mass,mean=mass/len(c),lower=max(prob[i] for i in c),upper=min(1,mass),strength=internal,top=members[:5],sections=dict(__import__('collections').Counter(i.split('/')[0] for i in c))))
     membership.update({i:k for i in c})
    stats.sort(key=lambda s:(-s['strength'],-s['mean'],s['id'])); configs[f'{j}-{t}-{mode}']=dict(p=prob,c=membership,stats=stats)
    for rank,s in enumerate(stats,1): rows.append(dict(jokers=j,horizon=t,mode=mode,rank=rank,**s))
 out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
 with (out/'communities.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 html=Path(a.template).read_text(); html=html.replace("d3.json('graph_data.json')",'Promise.resolve('+json.dumps(data,separators=(',',':'))+')'); html=html.replace('let showLabels = false;', 'let showLabels = false;\nconst configs = '+json.dumps(configs,separators=(',',':'))+';'); html=html.replace('<div class="controls-buttons">','''<div style="font-size:12px;line-height:2">Jokers <select id="j">'''+''.join(f'<option>{j}</option>' for j in range(6))+'''</select> Horizon <select id="t"><option>20</option><option>40</option><option selected>60</option><option>80</option><option>99</option></select><br>Communities <select id="mode"><option>weighted</option><option>structural</option></select><br>Color <select id="color"><option>section</option><option>community</option></select> <label><input type="checkbox" id="forces"> Weighted layout</label><br>Max distance <select id="dist">'''+''.join(f'<option {"selected" if d==6 else ""}>{d}</option>' for d in range(1,7))+'''</select><br><input id="search" placeholder="Find hand ID" style="width:95%"><div id="ranking" style="max-height:190px;overflow:auto"></div><div id="detail"></div></div><div class="controls-buttons">''')
 html=html.replace('Connections: ${d.degree}','Connections: ${d.degree}<br>Completion: ${(cfg.p[d.id]*100).toFixed(3)}%<br>Community: ${cfg.c[d.id]}<br>Weighted degree: ${strength[d.id].toFixed(4)}')
 marker='            // Update positions on tick'
 js='''            let cfg, strength={}, selected=null;
            const el=id=>document.getElementById(id), palette=d3.scaleOrdinal(d3.schemeTableau10);
            const labels=g.append('g').selectAll('text').data(data.nodes).join('text').attr('class','node-label').text(d=>d.id);
            const pct=x=>(100*x).toFixed(3)+'%';
            function update(){
              cfg=configs[`${el('j').value}-${el('t').value}-${el('mode').value}`];
              const limit=+el('dist').value, maxP=d3.max(Object.values(cfg.p))||1;
              strength=Object.fromEntries(data.nodes.map(n=>[n.id,0]));
              for(const e of data.edges){e.w=(14-e.distance)/14*Math.sqrt(cfg.p[e.source.id]*cfg.p[e.target.id]);if(e.distance<=limit){strength[e.source.id]+=e.w;strength[e.target.id]+=e.w;}}
              const maxW=d3.max(data.edges,e=>e.w)||1;
              node.attr('r',d=>3+12*Math.sqrt(cfg.p[d.id]/maxP)).attr('fill',d=>el('color').value==='section'?(sectionColors[d.section]||'#888'):palette(cfg.c[d.id])).attr('opacity',d=>selected===null||cfg.c[d.id]===selected?1:.12);
              link.attr('stroke-width',e=>.35+5*Math.sqrt(e.w/maxW)).style('stroke',e=>selected!==null&&cfg.c[e.source.id]===selected&&cfg.c[e.target.id]===selected?'#4fc3f7':'#777').style('stroke-opacity',e=>e.distance>limit?0:selected!==null&&(cfg.c[e.source.id]!==selected||cfg.c[e.target.id]!==selected)?.025:.12+.65*Math.sqrt(e.w/maxW));
              el('ranking').replaceChildren();
              for(const s of cfg.stats.slice(0,30)){const b=document.createElement('button');b.style.display='block';b.style.width='100%';b.textContent=`C${s.id} | ${s.size} hands | mean ${pct(s.mean)} | W ${s.strength.toFixed(3)}`;b.onclick=()=>{selected=s.id;update();};el('ranking').append(b);}
              const s=cfg.stats.find(s=>s.id===selected);el('detail').textContent=s?`C${s.id}: marginal union bounds ${pct(s.lower)}–${pct(s.upper)}. Top: ${s.top.join(', ')}`:'Click a community or node; double-click background to clear.';
              if(el('forces').checked){simulation.force('link').strength(e=>e.distance>limit?0:.03+.45*Math.sqrt(e.w/maxW));}else{simulation.force('link').strength(e=>e.distance>limit?0:1/Math.min(e.source.degree||1,e.target.degree||1));}
              simulation.force('collision').radius(d=>5+12*Math.sqrt(cfg.p[d.id]/maxP));simulation.alpha(.25).restart();
            }
            for(const id of ['j','t','mode','color','forces','dist'])el(id).onchange=()=>{selected=null;update();};
            node.on('click', (event,d)=>{event.stopPropagation();selected=cfg.c[d.id];update();});
            svg.on('dblclick.clear',()=>{selected=null;update();});
            el('search').oninput=()=>{const q=el('search').value.toLowerCase();node.attr('stroke',d=>q&&d.id.toLowerCase().includes(q)?'#fff':'#222').attr('stroke-width',d=>q&&d.id.toLowerCase().includes(q)?4:1.5);};
            link.append('title').text(e=>`${e.source.id} ↔ ${e.target.id}, distance ${e.distance}`);
            update();
'''
 html=html.replace(marker,js+marker).replace("node\n                    .attr('cx'", "labels.attr('x',d=>d.x).attr('y',d=>d.y-12);\n                node\n                    .attr('cx'").replace('// Could add labels here if desired',"labels.style('opacity',showLabels?1:0);")
 (out/'graph_visualization.html').write_text(html); print(len(nodes),len(edges),len(rows)); print(configs['0-60-weighted']['stats'][:3]); print(configs['2-99-weighted']['stats'][:3])
if __name__=='__main__':main()
