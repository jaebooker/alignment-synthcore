import json
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent/'outputs'
r=[json.loads(l) for l in (P/'records.jsonl').read_text().splitlines()];assert len(r)==168
maxerr=0
for x in r:
 w=torch.load(P/x['world'],weights_only=True); c=torch.load(P/x['checkpoint'],weights_only=True)
 H=w['H'].numpy()[4096:]; W=c['W'].numpy(); E=c['E'].numpy(); be=c['be'].numpy(); bd=c['bd'].numpy(); scale=c['scale'].numpy()
 errors=[]
 for h in np.split(H,4):
  pre=(h-bd)@E+be;k=x['k'];method=x['method'];z=np.zeros_like(pre)
  if method=='batchtopk':
   flat=np.maximum(pre,0).ravel();ix=np.argpartition(flat,-len(h)*k)[-len(h)*k:];z.ravel()[ix]=flat[ix]
  else:
   order=np.abs(pre) if method=='signed_binary' else pre
   ix=np.argpartition(order,-k,axis=1)[:,-k:];rr=np.arange(len(h))[:,None]
   z[rr,ix]=np.sign(pre[rr,ix]) if method=='signed_binary' else 1 if method=='positive_binary' else np.maximum(pre[rr,ix],0)
  if 'binary' in method:z*=scale
  errors.append(np.mean(np.sum((z@W+bd-h)**2,axis=1)))
 err=abs(float(np.mean(errors))-x['heldout_mse']);maxerr=max(maxerr,err)
 assert err<1e-4,(x['checkpoint'],err)
(P/'reconstruction_audit.json').write_text(json.dumps(dict(checks=168,max_absolute_mse_error=maxerr),indent=2))
print('Independent NumPy reconstruction checks:',len(r),'max error',maxerr)
