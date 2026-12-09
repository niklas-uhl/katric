"""Per-rank busy time of the global phase (global_phase - termination) vs counters, from Caliper recorder files
(uk-volume / uk-intersection suites). uv run --group eval python eval/perrank_busy.py <dir with rank-*.cali>"""
import caliperreader, collections, re, statistics, sys
from pathlib import Path
d=sys.argv[1]
rows={}
for f in Path(d).glob('rank-*.cali'):
    rank=int(re.search(r'rank-(\d+)',f.name).group(1))
    recs,_=caliperreader.read_caliper_contents(str(f))
    t=collections.defaultdict(float); c={}
    for r in recs:
        p=r.get('path')
        if p is None: continue
        if isinstance(p,str): p=[p]
        p='/'.join(p[1:]) if p[0].isdigit() else '/'.join(p)
        ns=float(r.get('sum#time.duration.ns',0))
        parts=p.split('/')
        for i in range(1,len(parts)+1): t['/'.join(parts[:i])]+=ns/1e9
        if 'counter.name' in r: c[(p,r['counter.name'])]=float(r['sum#counter.value'])
    rows[rank]=(t,c)
GP='total/global_phase'
def T(r,k): return rows[r][0].get(k,0.0)
def C(r,p,k): return rows[r][1].get((p,k),0.0)
names=sorted({k for r in rows for (p,k) in rows[r][1] if p==GP})
print('global-phase counters:',names)
ranks=sorted(rows)
# with --overlap-local-phase the local phase (and its handling) is inside the global phase: busy includes it
busy={r:T(r,GP)-T(r,GP+'/termination') for r in ranks}
cols=[('gp',lambda r:T(r,GP)),('busy',lambda r:busy[r]),('send_vol',lambda r:C(r,GP,'send_volume')/1e6),('recv_vol',lambda r:C(r,GP,'receive_volume')/1e6),('sent_msg',lambda r:C(r,GP,'sent_messages')/1e3),
      ('wedges',lambda r:(C(r,'total/local_phase','wedge_checks') or C(r,GP+'/local_phase','wedge_checks'))/1e6),('local',lambda r:T(r,'total/local_phase') or T(r,GP+'/local_phase')),('out_e',lambda r:C(r,'total/preprocessing','out_edges')/1e6),('cut_out',lambda r:C(r,'total/preprocessing','cut_out_edges')/1e6),('maxdeg',lambda r:C(r,'total/preprocessing','max_out_degree')),('nodes',lambda r:C(r,'total/preprocessing','local_nodes')/1e3)]
for k in names:
    if k.endswith('_ns'): cols.append((k,lambda r,k=k:C(r,GP,k)/1e9))
def corr(x,y):
    mx,my=statistics.mean(x),statistics.mean(y); sx=sum((a-mx)**2 for a in x)**.5; sy=sum((b-my)**2 for b in y)**.5
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy) if sx and sy else float('nan')
print('%-10s %9s %9s %9s %6s %6s'%('col','median','max','max/avg','corr(busy)',''))
for n,f in cols:
    v=[f(r) for r in ranks]; print('%-10s %9.2f %9.2f %9.1f %6.2f'%(n,statistics.median(v),max(v),max(v)/statistics.mean(v) if statistics.mean(v) else 0,corr(v,[busy[r] for r in ranks])))
print('\ntop 8 by busy:'); print('rank  '+' '.join('%8s'%n for n,_ in cols))
for r in sorted(ranks,key=lambda r:-busy[r])[:8]: print('%5d '%r+' '.join('%8.2f'%f(r) for _,f in cols))
print('top 5 by send_vol:')
for r in sorted(ranks,key=lambda r:-C(r,GP,'send_volume'))[:5]: print('%5d '%r+' '.join('%8.2f'%f(r) for _,f in cols))
print('median: '+' '.join('%8.2f'%statistics.median([f(r) for r in ranks]) for _,f in cols))
print('\nstalls (busy top 6, then median):')
ks=['buffer_stalls','parked_for_credit','parked_for_capacity','overflows','large_messages','received_messages']
print('rank '+' '.join('%14s'%k for k in ks)+'  send_ns/Mvol')
for r in sorted(ranks,key=lambda r:-busy[r])[:6]+sorted(ranks,key=lambda r:-C(r,GP,'send_volume'))[:2]:
    print('%5d '%r+' '.join('%14.0f'%C(r,GP,k) for k in ks)+'  %8.3f'%(C(r,GP,'send_ns')/1e9/(C(r,GP,'send_volume')/1e6)))
print('med   '+' '.join('%14.0f'%statistics.median([C(r,GP,k) for r in ranks]) for k in ks)+'  %8.3f'%statistics.median([C(r,GP,'send_ns')/1e9/(C(r,GP,'send_volume')/1e6+1e-9) for r in ranks]))
# time when each rank enters termination vs global phase end: busy distribution
v=sorted(busy.values()); print('busy quantiles 50/90/99/max:',[round(v[int(q*(len(v)-1))],2) for q in (.5,.9,.99,1)])
