from common import *
def main():
    tr,va,te=data(); perm=torch.randperm(1024,generator=torch.Generator().manual_seed(SEED))
    def transform(d,kind):
        x,y=d
        if kind=='scrambled': x=x.flatten(2)[:,:,perm].reshape_as(x)
        if kind=='translated': x=torch.roll(x,(4,4),(2,3))
        return x,y
    # Same epochs, optimizer, batch size and approximately equal parameters.
    # Expect scrambling to hurt CNN more; translation tests sensitivity to location.
    models=[]
    for kind in ['clean','scrambled','translated']:
        for name,factory in [('mlp',mlp),('cnn',cnn)]:
            seed(); tag=f'q2_{kind}_{name}'; m=fit(factory(),transform(tr,kind),transform(va,kind),tag); curves(tag); models.append((kind,name,m))
    rows=[]
    for kind,name,m in models:
        d=transform(te,kind); p=predict(m,d).softmax(1); conf,pred=p.max(1); ok=pred==d[1]; rows.append(dict(condition=kind,model=name,parameters=count(m),test_accuracy=ok.float().mean().item(),confidence_correct=conf[ok].mean().item(),confidence_wrong=conf[~ok].mean().item()))
        if kind=='clean':
            p=predict(m,transform(te,'translated')).softmax(1); c,h=p.max(1); ok=h==te[1]; rows.append(dict(condition='translation_without_retraining',model=name,parameters=count(m),test_accuracy=ok.float().mean().item(),confidence_correct=c[ok].mean().item(),confidence_wrong=c[~ok].mean().item()))
    pd.DataFrame(rows).to_csv(OUT/'q2_results.csv',index=False); print(rows)
if __name__=='__main__': main()
