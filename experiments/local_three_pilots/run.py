import json,time,hashlib,itertools
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent; O=P/'outputs'; O.mkdir(exist_ok=True)
torch.set_num_threads(4)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2))
def score(W,F,absolute=False):
    S=F@torch.nn.functional.normalize(W.detach(),dim=1).T
    if absolute: S=S.abs()
    best=S.max(1).values; ri,ci=linear_sum_assignment(-S.numpy())
    return dict(mmcs=float(best.mean()),recovered=float((best>.9).float().mean()),one_to_one=float(S[ri,ci].mean()),per_feature=best.tolist())
def fit(H,F,W0,seed,method,k,study,roots,leaves,path):
    g=torch.Generator().manual_seed(seed+90000)
    W=torch.nn.Parameter(W0.clone()); E=torch.nn.Parameter(W0.T.clone())
    be=torch.nn.Parameter(torch.zeros(32)); bd=torch.nn.Parameter(H[:4096].mean(0).clone())
    binary=method in ['positive_binary','signed_binary']
    scale=torch.nn.Parameter(torch.full((32,),float(H[:4096].norm(dim=1).mean())/2))
    opt=torch.optim.Adam([W,E,be,bd]+([scale] if binary else []),lr=.003)
    def encode(x):
        pre=(x-bd)@E+be
        if method=='batchtopk':
            val,ix=pre.relu().flatten().topk(len(x)*k)
            return torch.zeros_like(pre.flatten()).scatter(0,ix,val).reshape_as(pre)
        if binary:
            ix=(pre.abs() if method=='signed_binary' else pre).topk(k,dim=1).indices
            hard=torch.zeros_like(pre).scatter(1,ix,pre.gather(1,ix).sign() if method=='signed_binary' else torch.ones_like(ix,dtype=torch.float32))
            soft=pre.tanh() if method=='signed_binary' else pre.sigmoid()
            return hard+soft-soft.detach()
        val,ix=pre.topk(k,dim=1); return torch.zeros_like(pre).scatter(1,ix,val.relu())
    losses=[]; act=0;t=time.time()
    for step in range(1000):
        x=H[torch.randint(4096,(256,),generator=g)]; z=encode(x)
        act+=int((z.detach()!=0).sum()); zz=z*scale if binary else z
        if study=='C':
            ls=[((zz[:,:p]@W[:p]+bd-x)**2).sum(1).mean() for p in [8,16,32]]
            weights=[1/3]*3 if method=='nested' else [0.,0.,1.]
            loss=sum(a*b for a,b in zip(ls,weights))
        else: loss=((zz@W+bd-x)**2).sum(1).mean()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad(): W.div_(W.norm(dim=1,keepdim=True).clamp_min(1e-8))
        losses.append(float(loss))
    with torch.no_grad():
        errors=[]; ea=0
        for x in H[4096:].split(256):
            z=encode(x); ea+=int((z!=0).sum()); pred=(z*scale if binary else z)@W+bd
            errors.append(float(((pred-x)**2).sum(1).mean()))
        s=score(W,F,study=='B'); signed=score(W,F)
        initial=score(W0,F,study=='B')['mmcs']
    torch.save(dict(W=W.detach(),E=E.detach(),be=be.detach(),bd=bd.detach(),scale=scale.detach(),losses=losses),path)
    return dict(**s,signed_mmcs=signed['mmcs'],initial_mmcs=initial,root_mmcs=float(np.mean(np.array(s['per_feature'])[roots])),child_mmcs=float(np.mean(np.array(s['per_feature'])[leaves])),heldout_mse=float(np.mean(errors)),train_activity=act/256000,eval_activity=ea/1024,first100=float(np.mean(losses[:100])),last100=float(np.mean(losses[-100:])),negative_scales=int((scale<0).sum()) if binary else 0,seconds=time.time()-t,checkpoint_sha256=sha(path))
def main():
    assert not (O/'records.jsonl').exists()
    start=time.time();dump(O/'freeze.json',dict(code_sha256=sha(P/'run.py'),protocol_sha256=sha(P/'PROTOCOL.md'),started_unix=start,torch=torch.__version__,numpy=np.__version__))
    for study,offset in [('A',3101),('B',4101),('C',5101)]:
        for seed in range(offset,offset+6):
            g=torch.Generator().manual_seed(seed)
            Q=torch.linalg.qr(torch.randn(32,32,generator=g)).Q
            # All randomness materialized before crossing conditions/arms.
            picks=torch.rand(5120,16,generator=g).argsort(1)[:,:2]
            C=torch.zeros(5120,16).scatter(1,picks,.5+torch.rand(5120,2,generator=g))
            signs=torch.where(torch.rand(5120,16,generator=g)<.5,-1.,1.)
            B=torch.randn(5120,32,generator=g)
            hier_u=torch.rand(5120,12,generator=g);hier_mag=.5+torch.rand(5120,12,generator=g)
            W0=torch.nn.functional.normalize(torch.randn(32,32,generator=g),dim=1)
            conditions=list(itertools.product([0.,.4,.8],[0.,.2])) if study=='A' else [('positive',),('signed',)] if study=='B' else [(2,),(3,)]
            for cond in conditions:
                if study=='A':
                    rho,noise=cond; F=Q[:,:16].T.clone()
                    for j in range(0,16,2): F[j+1]=rho*F[j]+(1-rho*rho)**.5*F[j+1]
                    assert max(abs(float(F[j]@F[j+1])-rho) for j in range(0,16,2))<1e-6
                    H=C@F+noise*B; settings=[('topk',2),('batchtopk',2)]; roots=leaves=list(range(16)); label=f'rho{rho}-noise{noise}'
                elif study=='B':
                    F=Q[:,:16].T; coeff=C if cond[0]=='positive' else C*signs
                    H=coeff@F+.1*B;settings=[('positive_binary',2),('signed_binary',2)]; roots=leaves=list(range(16));label=cond[0]
                else:
                    depth=cond[0]; F=Q[:,:12].T; on=torch.zeros(5120,12)
                    roots=list(range(0,12,depth));leaves=[j+depth-1 for j in roots]
                    for j in range(12): on[:,j]=(hier_u[:,j]<(.25 if j%depth==0 else .5)).float()*(1 if j%depth==0 else on[:,j-1])
                    H=(on*hier_mag)@F+.1*B; settings=list(itertools.product(['topk','nested'],[2,4,8])); label=f'depth{depth}'
                assert abs(score(F,F,study=='B')['mmcs']-1)<1e-6
                world=O/f'{study}-{seed}-{label}-world.pt';torch.save(dict(H=H,F=F,W0=W0,roots=roots,leaves=leaves),world)
                for method,k in settings:
                    assert time.time()-start<1800,'30 minute cap'
                    path=O/f'{study}-{seed}-{label}-{method}-k{k}.pt'
                    r=dict(study=study,seed=seed,condition=label,method=method,k=k,world=world.name,world_sha256=sha(world),checkpoint=path.name,**fit(H,F,W0,seed,method,k,study,roots,leaves,path))
                    with (O/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
                    print(json.dumps(r),flush=True)
    print('COMPLETE',time.time()-start,flush=True)
if __name__=='__main__': main()
