import json,hashlib,math
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent; O=P/'outputs'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=[json.loads(x) for x in (O/'records.jsonl').read_text().splitlines()]
assert len(r)==32
keys={(x['shard'],x['seed'],x['composition'],x['method']):x for x in r}
assert len(keys)==32
f=json.loads((O/'freeze.json').read_text()); inputs=json.loads((O/'inputs.json').read_text())
assert f['protocol_sha256']==sha(P/'PROTOCOL.md') and f['code_sha256']==sha(P/'run.py')
assert inputs['activations_sha256']==sha(O/'activations.pt')
assert len({x['sha256'] for x in inputs['articles']})==32
assert all(np.isfinite(x[k]) for x in r for k in ['rare_mmcs','frequent_mmcs','mean_nonzero','last_epoch_mse'])
summary={}
for comp in ['random','concentrated']:
    s={}
    for metric in ['rare_mmcs','frequent_mmcs']:
        d=[np.mean([keys[h,seed,comp,'batchtopk'][metric]-keys[h,seed,comp,'topk'][metric] for seed in [1101,1102]]) for h in range(4)]
        sd=float(np.std(d,ddof=1))
        s[metric]={'topk_mean':float(np.mean([x[metric] for x in r if x['composition']==comp and x['method']=='topk'])),'batchtopk_mean':float(np.mean([x[metric] for x in r if x['composition']==comp and x['method']=='batchtopk'])),'shard_differences':d,'difference':float(np.mean(d)),'shard_sd':sd,'exploratory_n_for_002_vs_zero':max(2,math.ceil((2.8*sd/.02)**2))}
    s['mean_nonzero']={m:float(np.mean([x['mean_nonzero'] for x in r if x['composition']==comp and x['method']==m])) for m in ['topk','batchtopk']}
    summary[comp]=s
activity_ok=all(abs(keys[h,se,c,'topk']['mean_nonzero']-keys[h,se,c,'batchtopk']['mean_nonzero'])/8<=.01 for h in range(4) for se in [1101,1102] for c in ['random','concentrated'])
concentration_ok=all(keys[h,se,'concentrated','topk']['batch_rare_count_sd']>keys[h,se,'random','topk']['batch_rare_count_sd'] for h in range(4) for se in [1101,1102])
headroom_ok=all(.5<=summary[c]['rare_mmcs']['topk_mean']<=.95 for c in summary)
rate_ok=all(0<float(np.mean([x['rare_recovered'] for x in r if x['composition']==c and x['method']=='topk']))<1 for c in summary)
result={'status':'calibration_only','gates':{'finite_complete_hashes_unique_articles':True,'actual_activity_matched':activity_ok,'concentration_increased':concentration_ok,'baseline_rare_mmcs_headroom':headroom_ok,'rare_recovery_not_universal_floor_or_ceiling':rate_ok},'summary':summary}
(O/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
