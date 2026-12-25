import json,hashlib,time,itertools
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent; O=P/'outputs'; O.mkdir(exist_ok=True)
torch.set_num_threads(4)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2))
def recovery(W,F):
    best=(F@torch.nn.functional.normalize(W.detach(),dim=1).T).max(1).values
    return float(best.mean()),float((best>.9).float().mean())
def fit(H,T,F,W0,seed,method,path):
    g=torch.Generator().manual_seed(seed+90000)
    W=torch.nn.Parameter(W0.clone()); E=torch.nn.Parameter(W0.T.clone())
    be=torch.nn.Parameter(torch.zeros(32)); bd=torch.nn.Parameter(H.mean(0))
    scale=torch.nn.Parameter(torch.full((32,),float(H.norm(dim=1).mean())/2))
    pars=[W,E,be,bd]+([] if method=='topk' else [scale])
    opt=torch.optim.Adam(pars,lr=.003)
    def encode(x):
        pre=(x-bd)@E+be; ix=pre.topk(2,dim=1).indices
        if method=='binary':
            hard=torch.zeros_like(pre).scatter(1,ix,1.)
            soft=pre.sigmoid(); z=hard+soft-soft.detach()
        else: z=torch.zeros_like(pre).scatter(1,ix,torch.relu(pre.gather(1,ix)))
        return z
    losses=[]; activity=0; t=time.time()
    for step in range(1000):
        x=H[torch.randint(len(H),(256,),generator=g)]; z=encode(x)
        activity+=int((z.detach()!=0).sum())
        pred=(z if method=='topk' else z*scale)@W+bd
        loss=((pred-x)**2).sum(1).mean(); assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): W.div_(W.norm(dim=1,keepdim=True).clamp_min(1e-8))
        losses.append(float(loss))
    with torch.no_grad():
        z=encode(T); pred=(z if method=='topk' else z*scale)@W+bd
        mse=float(((pred-T)**2).sum(1).mean())
        mmcs,rate=recovery(W,F); eff,_=recovery(W if method=='topk' else W*scale[:,None],F)
    torch.save({'W':W.detach(),'E':E.detach(),'be':be.detach(),'bd':bd.detach(),'scale':scale.detach(),'losses':losses},path)
    return dict(mmcs=mmcs,recovered=rate,effective_mmcs=eff,heldout_mse=mse,mean_activity=activity/(1000*256),negative_scales=int((scale<0).sum()) if method!='topk' else 0,initial_mmcs=recovery(W0,F)[0],first100=float(np.mean(losses[:100])),last100=float(np.mean(losses[-100:])),seconds=time.time()-t,checkpoint_sha256=sha(path))
def main():
    assert not (O/'records.jsonl').exists(),'Refuse to mix runs'
    start=time.time(); dump(O/'freeze.json',dict(protocol_sha256=sha(P/'PROTOCOL.md'),code_sha256=sha(P/'run.py'),started_unix=start,torch=torch.__version__,numpy=np.__version__))
    for seed in range(2101,2107):
        g=torch.Generator().manual_seed(seed)
        F=torch.linalg.qr(torch.randn(32,16,generator=g)).Q.T
        C=torch.zeros(5120,16); ix=torch.rand(5120,16,generator=g).argsort(1)[:,:2]
        C.scatter_(1,ix,.5+torch.rand(5120,2,generator=g)); B=torch.randn(5120,32,generator=g)
        W0=torch.nn.functional.normalize(torch.randn(32,32,generator=g),dim=1)
        assert abs(recovery(F,F)[0]-1)<1e-6
        torch.save(dict(F=F,C=C,B=B,W0=W0),O/f'world-{seed}.pt')
        for amp,var,method in itertools.product([1.,2.],[0.,.25,1.],['binary','continuous_scaled','topk']):
            assert time.time()-start<1200,'20 minute cap'
            H=amp*C@F+var**.5*B; name=f'{seed}-{amp}-{var}-{method}.pt'
            r=dict(seed=seed,amplitude=amp,variance=var,method=method,**fit(H[:4096],H[4096:],F,W0,seed,method,O/name))
            with (O/'records.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')
            print(json.dumps(r),flush=True)
    dump(O/'world_hashes.json',{p.name:sha(p) for p in O.glob('world-*.pt')})
    print('COMPLETE',time.time()-start,flush=True)
if __name__=='__main__': main()
