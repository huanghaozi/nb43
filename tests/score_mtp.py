"""Evaluate v3/v4 on saved teacher traces, skipping the unavailable first position."""
import argparse
import torch, numpy as np, torch.nn.functional as F, struct
torch.set_num_threads(4)
torch.set_grad_enabled(False)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("traces",help="Comma-separated list of locally generated trace shards")
parser.add_argument("heads",nargs="+",help="One or more NB43MT3-format checkpoints")
args=parser.parse_args()
rows=[r for name in args.traces.split(',') for r in torch.load(name,weights_only=True)]
sizes=[len(r[0])-1 for r in rows]
u=torch.cat([r[1][:-1] for r in rows]).float()
x=torch.cat([r[4][1:] for r in rows]).long()
truth=torch.cat([r[2][1:,0] for r in rows]).long()
print("sequences",len(rows),"rows",len(x))
def run(name):
    with open(name,'rb') as f:
        magic,d,h,n,t=struct.unpack('<8sIIIf',f.read(24))
        assert magic.startswith(b'NB43MT3') and d==3072 and h==384 and n==4096
        ids=torch.from_numpy(np.fromfile(f,'<i4',n)).long()
        def mat(*shape):
            return torch.from_numpy(np.fromfile(f,'<f2',int(np.prod(shape))).reshape(shape)).float()
        a,b,emb,out,c,ff,fb=mat(h,d),mat(h),mat(n+1,h),mat(n+1,h),mat(n+1),mat(h,h),mat(h)
        assert not f.read(1)
    lut=torch.full((166144,),n,dtype=torch.long)
    lut[ids]=torch.arange(n)
    z=F.rms_norm(F.linear(u,a,b),(h,))+F.rms_norm(emb[lut[x]],(h,))
    pred=ids[F.linear(z+F.relu(F.linear(z,ff,fb)),out[:n],c[:n]).argmax(1)]
    ok=pred.eq(truth)
    print(name, "correct",int(ok.sum()),"pct",float(ok.float().mean())*100)
    seqs=[s.cpu().tolist() for s in ok.split(sizes)]
    for limit in [32, max(sizes)+1]:
        rounds=[];hit=[];total=0
        for seq in seqs:
            i=0;r=0;h0=0;count=min(len(seq),limit-1)
            while i<count:
                v=int(seq[i] and i+1<count)
                i+=1+v;r+=1;h0+=v
            rounds.append(r);hit.append(h0);total+=count
        print(limit, 'excluding 1st, tokens',total,'hits',sum(hit),'rounds',sum(rounds),'per_round',total/sum(rounds),'40tps_ms',25*total/sum(rounds))
for name in args.heads:run(name)
