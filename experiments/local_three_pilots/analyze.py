import json,hashlib,itertools
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent; O=P/'outputs';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=[json.loads(l) for l in (O/'records.jsonl').read_text().splitlines()];assert len(r)==168
f=json.loads((O/'freeze.json').read_text());assert sha(P/'run.py')==f['code_sha256'] and sha(P/'PROTOCOL.md')==f['protocol_sha256']
D={(x['study'],x['seed'],x['condition'],x['method'],x['k']):x for x in r};assert len(D)==168
seen=set();maxerr=0
for x in r:
 assert all(np.isfinite(x[k]) for k in ['mmcs','heldout_mse','first100','last100'])
 assert sha(O/x['checkpoint'])==x['checkpoint_sha256']
 if x['world'] not in seen:assert sha(O/x['world'])==x['world_sha256'];seen.add(x['world'])
 world=torch.load(O/x['world'],weights_only=True); ck=torch.load(O/x['checkpoint'],weights_only=True)
 W=ck['W'].numpy();F=world['F'].numpy();s=F@(W/np.linalg.norm(W,axis=1,keepdims=True)).T
 if x['study']=='B':s=np.abs(s)
 err=abs(float(s.max(1).mean())-x['mmcs']);maxerr=max(maxerr,err);assert err<1e-6
summary={}
for study,base,method in [('A','topk','batchtopk'),('B','positive_binary','signed_binary'),('C','topk','nested')]:
 rows=[]
 for cond,k in sorted({(x['condition'],x['k']) for x in r if x['study']==study}):
  seeds=sorted({x['seed'] for x in r if x['study']==study});b=[D[study,s,cond,base,k] for s in seeds];a=[D[study,s,cond,method,k] for s in seeds]
  mean=lambda xs,key:float(np.mean([x[key] for x in xs]))
  delta=[x['mmcs']-y['mmcs'] for x,y in zip(a,b)]
  gates={'activity_matched':all(abs(x['train_activity']-y['train_activity'])<=.01*k for x,y in zip(a,b)),'loss_decreased':all(mean(xs,'last100')<mean(xs,'first100') for xs in [a,b]),'control_above_initial':mean(b,'mmcs')>mean(b,'initial_mmcs')}
  rows.append(dict(condition=cond,k=k,baseline_mmcs=mean(b,'mmcs'),method_mmcs=mean(a,'mmcs'),difference=float(np.mean(delta)),world_differences=delta,sd=float(np.std(delta,ddof=1)),one_to_one_difference=mean(a,'one_to_one')-mean(b,'one_to_one'),baseline_mse=mean(b,'heldout_mse'),method_mse=mean(a,'heldout_mse'),relative_mse_change=mean(a,'heldout_mse')/mean(b,'heldout_mse')-1,baseline_activity=mean(b,'train_activity'),method_activity=mean(a,'train_activity'),child_difference=mean(a,'child_mmcs')-mean(b,'child_mmcs'),root_difference=mean(a,'root_mmcs')-mean(b,'root_mmcs'),gates=gates))
 summary[study]=dict(rows=rows,all_feasibility_gates_pass=all(all(x['gates'].values()) for x in rows))
summary['audit']=dict(unique_records=len(r),unique_worlds=len(seen),numpy_recovery_checks=len(r),max_error=maxerr,total_fit_seconds=sum(x['seconds'] for x in r),negative_scales=sum(x['negative_scales'] for x in r))
(O/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
