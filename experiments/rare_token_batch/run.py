import os
os.environ['TOKENIZERS_PARALLELISM']='false'
import hashlib,json,math,time,re
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM,AutoTokenizer
P=Path(__file__).resolve().parent
OUT=P/'outputs'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
START=time.time()
def sha(b): return hashlib.sha256(b).hexdigest()
def save(name,x): (OUT/name).write_text(json.dumps(x,indent=2))
def extract():
    model_id='EleutherAI/pythia-70m-deduped'; rev='e93a9faa9c77e5d09219f6c868bfc7a1bd65593c'
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=rev).eval()
    ds=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',revision='b08601e04326c79dfdd32d625aee71d232d685c3',split='train')
    articles=[]; cur=[]
    for row in ds:
        t=row['text']
        if re.match(r'^\s*= [^=].*[^=] =\s*$',t):
            if cur: articles.append(''.join(cur))
            cur=[t]
        else: cur.append(t)
    if cur: articles.append(''.join(cur))
    acts=[]; meta=[]; ids_all=[]; seen=set()
    for i,t in enumerate(articles):
        h=sha(t.encode()); ids=tok(t,return_tensors='pt',truncation=True,max_length=513).input_ids
        if ids.shape[1]<513 or h in seen: continue
        seen.add(h)
        with torch.no_grad(): a=model(ids,output_hidden_states=True).hidden_states[4][0,1:].float()
        acts.append(a); ids_all.append(ids); meta.append({'article_index':i,'sha256':h,'shard':len(meta)//8})
        print('extract',len(acts),flush=True)
        if len(acts)==32: break
    assert len(acts)==32
    A=torch.stack(acts).reshape(4,4096,512)
    torch.save({'A':A,'ids':torch.cat(ids_all),'articles':meta},OUT/'activations.pt')
    save('inputs.json',{'articles':meta,'activations_sha256':sha((OUT/'activations.pt').read_bytes()),'model':model_id,'revision':rev})
    return A

def recovery(W,F):
    W=torch.nn.functional.normalize(W.detach(),dim=1)
    best=(F@W.T).max(1).values
    return {'rare_mmcs':best[:4].mean().item(),'frequent_mmcs':best[4:].mean().item(),'rare_recovered':(best[:4]>.9).float().mean().item(),'frequent_recovered':(best[4:]>.9).float().mean().item()}

def run(A,shard,seed):
    g=torch.Generator().manual_seed(seed+100*shard)
    A=A*(512**.5/A.norm(dim=1).mean())
    F=torch.nn.functional.normalize(torch.randn(8,512,generator=g),dim=1)
    assert abs(recovery(F,F)['rare_mmcs']-1)<1e-6
    on=torch.zeros(4096,8)
    for j in range(8): on[torch.randperm(4096,generator=g)[:64 if j<4 else 512],j]=1
    H=A+12*on@F; rare=on[:,:4].sum(1)
    W0=torch.nn.functional.normalize(torch.randn(128,512,generator=g),dim=1)
    for composition in ['random','concentrated']:
        bg=torch.Generator().manual_seed(seed+100*shard+90000)
        batches=[]
        for epoch in range(8):
            ix=torch.randperm(4096,generator=bg)
            if composition=='concentrated': ix=ix[torch.argsort(rare[ix],stable=True)]
            b=ix.reshape(-1,128); b=b[torch.randperm(32,generator=bg)]
            assert torch.equal(b.flatten().sort().values,torch.arange(4096))
            batches.extend(b)
        batch_sd=torch.stack([rare[b].sum() for b in batches]).std().item()
        for method in ['topk','batchtopk']:
            if time.time()-START>1800: raise TimeoutError('30 minute local budget')
            W=torch.nn.Parameter(W0.clone()); E=torch.nn.Parameter(W0.T.clone())
            be=torch.nn.Parameter(torch.zeros(128)); bd=torch.nn.Parameter(H.mean(0).clone())
            opt=torch.optim.Adam([W,E,be,bd],lr=.001)
            active=0; losses=[]; t0=time.time()
            for b in batches:
                x=H[b]; pre=torch.relu((x-bd)@E+be)
                if method=='topk':
                    v,ix=pre.topk(8,dim=1); z=torch.zeros_like(pre).scatter(1,ix,v)
                else:
                    v,ix=pre.flatten().topk(128*8); z=torch.zeros_like(pre.flatten()).scatter(0,ix,v).reshape_as(pre)
                active+=int((z.detach()>0).sum()); loss=((z@W+bd-x)**2).sum(1).mean()
                assert torch.isfinite(loss)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad(): W.div_(W.norm(dim=1,keepdim=True).clamp_min(1e-8))
                losses.append(loss.item())
            r={'shard':shard,'seed':seed,'composition':composition,'method':method,**recovery(W,F),'initial':recovery(W0,F),'mean_nonzero':active/(256*128),'last_epoch_mse':float(np.mean(losses[-32:])),'batch_rare_count_sd':batch_sd,'seconds':time.time()-t0}
            with (OUT/'records.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')
            print(json.dumps(r),flush=True)

if __name__=='__main__':
    assert not (OUT/'records.jsonl').exists(),'Refuse to mix runs'
    save('freeze.json',{'protocol_sha256':sha((P/'PROTOCOL.md').read_bytes()),'code_sha256':sha(Path(__file__).read_bytes()),'torch':torch.__version__,'numpy':np.__version__,'started_unix':START})
    A=extract()
    for shard in range(4):
        for seed in [1101,1102]: run(A[shard],shard,seed)
    print('COMPLETE',time.time()-START,flush=True)
