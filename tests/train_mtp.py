# Offline, one extra token. One frozen split for training and calibration.
from pathlib import Path
import torch,numpy as np,torch.nn as nn,torch.nn.functional as F,copy,struct,time
torch.manual_seed(117)
torch.set_num_threads(5)
import argparse
p=argparse.ArgumentParser(description="Distill the one-extra-token and midpoint heads. Requires GPU PyTorch.")
p.add_argument("data",type=Path,help="Directory produced by synth_mtp.py")
teachers=p.add_mutually_exclusive_group()
teachers.add_argument("--v3-model",type=Path,help="Train the normalized residual head from the T32 GGUF")
teachers.add_argument("--v2-model",type=Path,help="Train v2 instead, using the transient T32 GGUF")
p.add_argument("--output",type=Path,help="Checkpoint directory (default: the input directory)")
opts=p.parse_args()
d=opts.data
dest=opts.output or d
dest.mkdir(parents=True,exist_ok=True)
v2=opts.v2_model is not None
v3=opts.v3_model is not None
lexical=v2 or v3
for name in (("mtp-v3.bin",) if v3 else ("mtp-v2.bin",) if v2 else ("mtp-v1.bin","relay-v1.bin")):
    if (dest/name).exists():raise FileExistsError(dest/name)
H=384 if lexical else 192
V=4096
def pack(rows):
    a,b,c,z,x=[torch.cat(cols).cuda() for cols in zip(*[(mid[1:],full[:-1],y[1:],score[1:],src[1:]) for mid,full,y,score,src in rows])]
    assert torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(z).all()
    return a.float(),b.float(),c.long(),z.float(),x.long()
def take(i):
    rows=torch.load(d/f'synth23-{i}.pt',weights_only=True)
    for mid,full,y,z,x in rows:assert torch.equal(x[1:],y[:-1,0])
    return rows
train=pack(sum([take(i) for i in range(13)],[]))
dev=pack(take(13))
short=train[2][:,0].bincount(minlength=166144).topk(V).indices
assert len(short.unique())==V and short.max()<166100
table=torch.full((166144,),V,dtype=torch.long,device='cuda')
table[short]=torch.arange(V,device='cuda')
print('sizes',len(train[0]),len(dev[0]),'unique',len(train[2][:,0].unique()),'coverage',float((table[dev[2][:,0]]<V).float().mean()),flush=True)
def matrix(batch,kind):
    a,b,c,z,x=batch
    u=b if kind!='relay' else torch.cat((b,a),1)
    return u,table[x]
# Read only the shortlist rows. The trainable projection from these
# fixed lexical features is folded into the ID table before exporting.
def lexical_features(path):
    import gguf
    tensors={t.name:t for t in gguf.GGUFReader(str(path)).tensors}
    def rows(name):
        t=tensors[name+'.weight']
        assert t.tensor_type.name=='Q4_0' and tuple(t.shape)==(3072,166144)
        x=t.data[short.cpu().numpy()]
        raw=torch.from_numpy(x.copy()).cuda().view(-1,18)
        scale=raw[:,:2].contiguous().view(torch.float16)
        values=torch.cat((raw[:,2:] & 15,raw[:,2:] >>4),1).half()
        z=values.sub_(8).mul_(scale).view(V,3072).float()
        z=F.normalize(z,dim=-1)*3072**.5
        return torch.cat((z,z.mean(0,keepdim=True)))
    return rows("token_embd"),rows("output")

if lexical:E,C=lexical_features(opts.v2_model or opts.v3_model)
class Head(nn.Module):
    def __init__(self,n,kind):
        super().__init__()
        self.proj=nn.Linear(n,H)
        self.emb=nn.Embedding(V+1,H)
        self.out=nn.Linear(H,V+1)
        nn.init.normal_(self.emb.weight,0,.07)
        if lexical:
            self.z={'emb':E,'out':C,'both':torch.cat((E,C),1),
                    'outsmall':C*.25,'embsmall':E*.25,'mix':(C+E)*.5}[kind]
            self.tr=nn.Linear(self.z.shape[1],H,bias=False)
        if v3:self.ff=nn.Linear(H,H)
    def forward(self,u,ids):
        if v3:
            a=self.proj(F.dropout(u,.12,self.training))
            b=self.emb(ids)+self.tr(F.dropout(self.z[ids],.18,self.training))
            z=F.rms_norm(a,(H,))+F.rms_norm(b,(H,))
            z=z+self.ff(F.dropout(z,.1,self.training)).relu()
            return self.out(F.dropout(z,.1,self.training))
        a=self.proj(F.dropout(u,.12,self.training))+self.emb(ids)
        if v2:a=a+self.tr(F.dropout(self.z[ids],.18,self.training))
        return self.out(F.dropout(a.relu(),.12 if v2 else .1,self.training))
def train_head(kind):
    a,x=matrix(train,kind)
    v,w=matrix(dev,kind)
    scale=(a.square().mean(0)+1.e-7).rsqrt()
    net=Head(a.shape[1],kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012 if v3 else .0015 if v2 else .0025,weight_decay=.04)
    gold=table[train[2]]
    prob=(train[3]/(2. if lexical else 1.15)).softmax(-1)*.6
    prob[:,0]+=.4
    best=-1
    devtarget=dev[2][:,0]
    t=time.time()
    for e in range(16 if v3 else 17 if v2 else 12):
        if v3 and e in (8,12):opt.param_groups[0]['lr']*=.4
        net.train()
        for batch in torch.randperm(len(x),device='cuda').split(768):
            pred=net(a[batch]*scale,x[batch])
            ce=-(pred.log_softmax(1).gather(1,gold[batch])*prob[batch]).sum(1).mean()
            opt.zero_grad(set_to_none=True);ce.backward();opt.step()
        net.eval()
        with torch.no_grad():
            scores=net(v*scale,w)
            pred=scores[:,:V].argmax(1)
            acc=(short[pred]==devtarget).float().mean().item()
            if acc>best:
                best=acc;model=copy.deepcopy(net);epoch=e+1
    with torch.no_grad():
        model.proj.weight.mul_(scale)
        if lexical:
            model.emb.weight.add_(model.tr(model.z))
            model.tr.weight.zero_()
        for p in model.parameters():p.copy_(p.half().float());assert torch.isfinite(p).all()
        scores=model(v,w)
        z,y=scores.topk(2)
        acc=short[scores[:,:V].argmax(1)]==devtarget
        gap=z[:,0]-z[:,1]
        # Default confidence cutoff determined by validation only. Unknown always abstains.
        thr=max(.5,float(torch.quantile(gap[y[:,0]<V],.75)))
        eligible=(y[:,0]<V)&(gap>=thr)
        print(kind,'best_epoch',epoch,'dev',int(acc.sum()),len(acc),'gate',thr,int((acc&eligible).sum()),int(eligible.sum()),'seconds',round(time.time()-t,2),flush=True)
        if v2 and kind!='mix':return
        name="mtp-v3.bin" if v3 else "mtp-v2.bin" if v2 else f"{kind}-v1.bin"
        with (dest/name).open('xb') as f:
            f.write(struct.pack('<8sIIIf',b'NB43MT3' if v3 else b'NB43MTP',model.proj.in_features,H,V,thr))
            f.write(short.cpu().numpy().astype('<i4').tobytes())
            weights=[model.proj.weight,model.proj.bias,model.emb.weight,model.out.weight,model.out.bias]
            if v3:weights.extend(model.ff.parameters())
            for p in weights:
                f.write(p.cpu().numpy().astype('<f2').tobytes())
        return model,thr
# Preserve the RNG sequence used in the lexical ablation. Only "mix"
# is exported for the released v2 architecture.
kinds=("emb","out","both","outsmall","embsmall","mix") if v2 else ("mtp","relay")
if v3:
    torch.manual_seed(128)
    kinds=("mix",)
for kind in kinds:train_head(kind)
