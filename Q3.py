from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
class AE(nn.Module):
    def __init__(self,z):
        super().__init__(); self.encoder=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(4096,z)); self.decoder=nn.Sequential(nn.Linear(z,4096),nn.ReLU(),nn.Unflatten(1,(64,8,8)),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def forward(self,x): return self.decoder(self.encoder(x))
def corrupt(x): return (x+0.25*torch.randn(x.shape,generator=torch.Generator().manual_seed(SEED))).clamp(0,1)
@torch.no_grad()
def apply(m,x,encode=False):
    m.eval(); return torch.cat([(m.encoder(t.to(DEVICE)) if encode else m(t.to(DEVICE))).cpu() for t in x.split(128)])
def train_ae(z,tr,va,denoise=False):
    seed(); m=AE(z).to(DEVICE); opt=torch.optim.Adam(m.parameters(),lr=.001); best=float('inf'); tag=f'q3_{z}_{denoise}'; rows=[]; vx=corrupt(va[0]) if denoise else va[0]
    for e in range(30):
        m.train()
        for x,_ in loader(tr,True):
            x=x.to(DEVICE); inp=(x+.25*torch.randn_like(x)).clamp(0,1) if denoise else x; opt.zero_grad(); loss=nn.functional.mse_loss(m(inp),x); loss.backward(); opt.step()
        v=(apply(m,vx)-va[0]).square().mean().item(); rows.append(dict(epoch=e+1,val_mse=v)); print(tag,rows[-1]);
        if v<best: best=v; torch.save(m.state_dict(),OUT/f'{tag}.pt')
    pd.DataFrame(rows).to_csv(OUT/f'{tag}.csv',index=False); m.load_state_dict(torch.load(OUT/f'{tag}.pt',map_location=DEVICE)); return m,best

def main():
    tr,va,te=data(); models=[(z,*train_ae(z,tr,va)) for z in [32,128,512]]; z,best,v=min(models,key=lambda t:t[2]); den,dv=train_ae(z,tr,va,True)
    classifier=cnn().to(DEVICE); p=OUT/'q2_clean_cnn.pt'
    if p.exists(): classifier.load_state_dict(torch.load(p,map_location=DEVICE))
    else: seed(); classifier=fit(classifier,tr,va,'q2_clean_cnn')
    rows=[]; probes=[]
    for size,m,val in models:
        a=apply(m,tr[0],True).numpy(); b=apply(m,va[0],True).numpy(); scaler=StandardScaler().fit(a); a=scaler.transform(a); b=scaler.transform(b); candidates=[]
        for c in [.1,1,10]:
            probe=LogisticRegression(C=c,max_iter=500).fit(a,tr[1]); candidates.append((probe.score(b,va[1]),probe,c))
        _,probe,c=max(candidates,key=lambda t:t[0]); probes.append((size,m,val,scaler,probe,c))
    for size,m,val,scaler,probe,c in probes:
        f=apply(m,te[0],True).numpy(); rows.append(dict(bottleneck=size,parameters=count(m),val_mse=val,test_mse=(apply(m,te[0])-te[0]).square().mean().item(),probe_C=c,test_probe_accuracy=probe.score(scaler.transform(f),te[1]),selected=size==z))
    pd.DataFrame(rows).to_csv(OUT/'q3_representations.csv',index=False)
    x=corrupt(te[0]); rows2=[dict(condition=n,accuracy=acc(classifier,(a,te[1])),mse=(a-te[0]).square().mean().item()) for n,a in [('clean',te[0]),('corrupted',x),('clean_AE',apply(best,x)),('denoising_AE',apply(den,x))]]; pd.DataFrame(rows2).to_csv(OUT/'q3_denoising.csv',index=False); print(rows,rows2)
if __name__=='__main__': main()
