from common import *
# Q1a: isolate nonlinear depth versus optimization by comparing shallow and deep
# MLPs at similar parameter counts, with two learning rates for each.
def main():
    tr,va,te=data(); rows=[]; chosen=[]
    for name,factory in [('shallow',lambda:nn.Sequential(nn.Flatten(),nn.Linear(3072,266),nn.ReLU(),nn.Linear(266,10))),('deep',mlp)]:
        candidates=[]
        for lr in [.001,.0003]:
            seed(); m=factory(); tag=f'q1_{name}_{lr}'; fit(m,tr,va,tag,lr=lr); curves(tag); candidates.append((acc(m,va),m,lr))
        v,m,lr=max(candidates,key=lambda z:z[0]); chosen.append((name,m,lr,v))
    for name,m,lr,v in chosen: rows.append(dict(model=name,parameters=count(m),lr=lr,val=v,test=acc(m,te)))
    pd.DataFrame(rows).to_csv(OUT/'q1_comparison.csv',index=False); print(rows)
    # Q1b: fixed 5000-example subset, half with deliberately incorrect labels.
    rng=np.random.default_rng(SEED); ids=rng.choice(len(tr[1]),5000,replace=False); x=tr[0][ids]; y=tr[1][ids].clone(); clean=y.clone(); mask=torch.zeros(len(y),dtype=torch.bool); mask[rng.choice(len(y),2500,replace=False)]=True; y[mask]=(y[mask]+torch.tensor(rng.integers(1,10,2500)))%10
    seed(); m=nn.Sequential(nn.Flatten(),nn.Linear(3072,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,10))
    fit(m,(x,y),va,'q1_memorization',epochs=150,extra=lambda m:dict(clean_train=acc(m,(x[~mask],y[~mask])),wrong_label_fit=acc(m,(x[mask],y[mask])),original_label_accuracy=acc(m,(x[mask],clean[mask])))); curves('q1_memorization')
if __name__=='__main__': main()
