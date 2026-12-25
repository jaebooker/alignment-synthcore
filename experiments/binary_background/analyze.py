import json,hashlib,itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; O=P/'outputs'; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=[json.loads(l) for l in (O/'records.jsonl').read_text().splitlines()]; assert len(r)==108
D={(x['seed'],x['amplitude'],x['variance'],x['method']):x for x in r}; assert len(D)==108
freeze=json.loads((O/'freeze.json').read_text())
assert freeze['code_sha256']==sha(P/'run.py') and freeze['protocol_sha256']==sha(P/'PROTOCOL.md')
for name,h in json.loads((O/'world_hashes.json').read_text()).items(): assert sha(O/name)==h
for x in r:
 assert sha(O/f"{x['seed']}-{x['amplitude']}-{x['variance']}-{x['method']}.pt")==x['checkpoint_sha256']
 assert all(np.isfinite(x[k]) for k in ['mmcs','effective_mmcs','heldout_mse','first100','last100'])
table=[]
for a,v,m in itertools.product([1.,2.],[0.,.25,1.],['binary','continuous_scaled','topk']):
 xs=[D[s,a,v,m] for s in range(2101,2107)]
 table.append(dict(amplitude=a,variance=v,method=m,**{k:float(np.mean([x[k] for x in xs])) for k in ['mmcs','effective_mmcs','recovered','heldout_mse','mean_activity','first100','last100']}))
interactions=[]
for a in [1.,2.]:
 for ctrl in ['continuous_scaled','topk']:
  d=[(D[s,a,0.,'binary']['mmcs']-D[s,a,1.,'binary']['mmcs'])-(D[s,a,0.,ctrl]['mmcs']-D[s,a,1.,ctrl]['mmcs']) for s in range(2101,2107)]
  interactions.append(dict(amplitude=a,control=ctrl,world_effects=d,mean=float(np.mean(d)),sd=float(np.std(d,ddof=1))))
gates=dict(complete_finite_provenance=True,loss_decrease_each_stratum=all(x['last100']<x['first100'] for x in table),clean_continuous_recovery=all(x['mmcs']>=.7 for x in table if x['method']=='continuous_scaled' and x['variance']==0),activity_matched=all(abs(D[s,a,v,'binary']['mean_activity']-D[s,a,v,'continuous_scaled']['mean_activity'])<=.02 for s,a,v in itertools.product(range(2101,2107),[1.,2.],[0.,.25,1.])),binary_clean_nonfloor=all(x['recovered']>0 for x in table if x['method']=='binary' and x['variance']==0))
summary=dict(status='calibration_only',gates=gates,table=table,interactions=interactions,total_fit_seconds=sum(x['seconds'] for x in r),negative_scale_count=sum(x['negative_scales'] for x in r))
(O/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='table'},indent=2))
for x in table: print(x['amplitude'],x['variance'],x['method'],round(x['mmcs'],4),round(x['heldout_mse'],4))
