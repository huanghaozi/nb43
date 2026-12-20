# Offline, one extra token. One frozen split for training and calibration.
from pathlib import Path
import torch,numpy as np,torch.nn as nn,torch.nn.functional as F,copy,struct,time
torch.manual_seed(117)
torch.set_num_threads(5)
import argparse
p=argparse.ArgumentParser(description="Distill the one-extra-token and midpoint heads. Requires GPU PyTorch.")
p.add_argument("data",type=Path,help="Directory produced by synth_mtp.py")
d=p.parse_args().data
for name in ("mtp-v1.bin","relay-v1.bin"):
    if (d/name).exists():raise FileExistsError(d/name)
H=192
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
    u=b if kind=='mtp' else torch.cat((b,a),1)
    return u,table[x]
class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.proj=nn.Linear(n,H)
        self.emb=nn.Embedding(V+1,H)
        self.out=nn.Linear(H,V+1)
        nn.init.normal_(self.emb.weight,0,.07)
    def forward(self,u,ids):
        a=self.proj(F.dropout(u,.12,self.training))+self.emb(ids)
        return self.out(F.dropout(a.relu(),.1,self.training))
def train_head(kind):
    a,x=matrix(train,kind)
    v,w=matrix(dev,kind)
    scale=(a.square().mean(0)+1.e-7).rsqrt()
    net=Head(a.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.04)
    gold=table[train[2]]
    prob=(train[3]/1.15).softmax(-1)*.6
    prob[:,0]+=.4
    best=-1
    devtarget=dev[2][:,0]
    t=time.time()
    for e in range(12):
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
        for p in model.parameters():p.copy_(p.half().float());assert torch.isfinite(p).all()
        scores=model(v,w)
        z,y=scores.topk(2)
        acc=short[scores[:,:V].argmax(1)]==devtarget
        gap=z[:,0]-z[:,1]
        # Default confidence cutoff determined by validation only. Unknown always abstains.
        thr=max(.5,float(torch.quantile(gap[y[:,0]<V],.75)))
        eligible=(y[:,0]<V)&(gap>=thr)
        print(kind,'best_epoch',epoch,'dev',int(acc.sum()),len(acc),'gate',thr,int((acc&eligible).sum()),int(eligible.sum()),'seconds',round(time.time()-t,2),flush=True)
        with (d/f'{kind}-v1.bin').open('wb') as f:
            f.write(struct.pack('<8sIIIf','NB43MTP'.encode(),model.proj.in_features,H,V,thr))
            f.write(short.cpu().numpy().astype('<i4').tobytes())
            for p in [model.proj.weight,model.proj.bias,model.emb.weight,model.out.weight,model.out.bias]:
                f.write(p.cpu().numpy().astype('<f2').tobytes())
        return model,thr
for kind in ("mtp","relay"):train_head(kind)
