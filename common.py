import random, numpy as np, torch, pandas as pd
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split
SEED=26005
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT=Path('results'); OUT.mkdir(exist_ok=True)
def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def data():
    seed(); a=CIFAR10('data',train=True,download=True); b=CIFAR10('data',train=False,download=True)
    y=np.array(a.targets); p=Path('cifar10_split_seed_26005.npz')
    if not p.exists():
        tr,va=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=SEED); np.savez(p,train=tr,val=va)
    s=np.load(p); tr,va=s['train'],s['val']
    def pack(x,y): return torch.from_numpy(x.copy()).permute(0,3,1,2).float()/255,torch.as_tensor(y).long()
    return pack(a.data[tr],y[tr]),pack(a.data[va],y[va]),pack(b.data,np.array(b.targets))

def loader(d,shuffle=False): return DataLoader(TensorDataset(*d),batch_size=128,shuffle=shuffle,generator=torch.Generator().manual_seed(SEED))
def count(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
def mlp(): return nn.Sequential(nn.Flatten(),nn.Linear(3072,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10))
def cnn(): return nn.Sequential(nn.Conv2d(3,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(128,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(2048,256),nn.ReLU(),nn.Linear(256,10))
@torch.no_grad()
def predict(m,d):
    m.eval(); return torch.cat([m(x.to(DEVICE)).cpu() for x,y in loader(d)])
def acc(m,d): return (predict(m,d).argmax(1)==d[1]).float().mean().item()
def fit(m,tr,va,name,epochs=20,lr=.001,extra=None):
    m.to(DEVICE); opt=torch.optim.Adam(m.parameters(),lr=lr); best=-1; rows=[]
    for e in range(epochs):
        m.train()
        for x,y in loader(tr,True):
            opt.zero_grad(); loss=nn.functional.cross_entropy(m(x.to(DEVICE)),y.to(DEVICE)); loss.backward(); opt.step()
        r=dict(epoch=e+1,train=acc(m,tr),val=acc(m,va)); r.update(extra(m) if extra else {}); rows.append(r); print(name,r)
        if r['val']>best: best=r['val']; torch.save(m.state_dict(),OUT/f'{name}.pt')
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False); m.load_state_dict(torch.load(OUT/f'{name}.pt',map_location=DEVICE)); return m

def curves(name):
    import matplotlib.pyplot as plt
    d=pd.read_csv(OUT/f'{name}.csv'); d.plot(x='epoch'); plt.ylabel('Accuracy'); plt.tight_layout(); plt.savefig(OUT/f'{name}.png'); plt.close()
