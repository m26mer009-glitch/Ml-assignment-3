from common import *
from Q3 import AE,apply
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,silhouette_score,confusion_matrix
from sklearn.metrics.cluster import contingency_matrix
from itertools import combinations
import matplotlib.pyplot as plt

def main():
    tr,va,te=data(); p=OUT/'q3_representations.csv'
    if not p.exists(): raise SystemExit('Run Q3.py first.')
    z=int(pd.read_csv(p).sort_values('val_mse').iloc[0].bottleneck); m=AE(z).to(DEVICE); m.load_state_dict(torch.load(OUT/f'q3_{z}_False.pt',map_location=DEVICE))
    a,b=[apply(m,d[0],True).numpy() for d in [tr,va]]; scaler=StandardScaler().fit(a); a,b=scaler.transform(a),scaler.transform(b)
    ids,_=train_test_split(np.arange(len(a)),train_size=5000,stratify=tr[1],random_state=SEED); np.save(OUT/'q4_subset.npy',ids); x=a[ids]; y=tr[1].numpy()[ids]; rows=[]; best=-1
    for kernel in ['linear','poly','rbf']:
        for c in [.01,.1,1,10,100]:
            s=SVC(C=c,kernel=kernel,decision_function_shape='ovo').fit(x,y); v=s.score(b,va[1]); r=dict(kernel=kernel,C=c,train=s.score(x,y),val=v,support_fraction=len(s.support_)/len(x)); rows.append(r); print(r)
            if v>best: best=v; selected=s
    df=pd.DataFrame(rows); df.to_csv(OUT/'q4_sweep.csv',index=False)
    for metric in ['val','support_fraction']:
        for k,g in df.groupby('kernel'): plt.semilogx(g.C,g[metric],marker='o',label=k)
        plt.xlabel('C'); plt.ylabel(metric); plt.legend(); plt.savefig(OUT/f'q4_{metric}.png'); plt.close()
    # Unsupervised selection by validation silhouette; no labels used.
    choices=[]
    for k in [5,10,15,20]:
        km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(a); score=silhouette_score(b,km.predict(b),sample_size=2000,random_state=SEED); choices.append((score,k,km))
    pd.DataFrame([(k,s) for s,k,_ in choices],columns=['k','val_silhouette']).to_csv(OUT/'q4_cluster_selection.csv',index=False); _,k,km=max(choices,key=lambda t:t[0]); f=scaler.transform(apply(m,te[0],True).numpy()); truth=te[1].numpy(); pred=selected.predict(f); scores=selected.decision_function(f); clusters=km.predict(f); cm=confusion_matrix(truth,pred); ct=contingency_matrix(truth,clusters); pairs=list(combinations(range(10),2)); difficult=sorted(pairs,key=lambda ij:cm[ij]+cm[ij[::-1]],reverse=True)[:3]; details=[]
    for i,j in difficult:
        # Exact binary pairwise SVM scores from the selected multiclass OVO model.
        col=pairs.index((i,j)); ti=np.where(np.isin(truth,[i,j]))[0]; ti=ti[np.argsort(abs(scores[ti,col]))[:6]]; sv=selected.support_; sy=y[sv]; keep=((sy==i)&(np.abs(selected.dual_coef_[j-1])>1e-12))|((sy==j)&(np.abs(selected.dual_coef_[i])>1e-12)); si=sv[keep]; ss=selected.decision_function(x[si])[:,col]; order=np.argsort(abs(ss))[:6]; si=si[order]
        fig,axes=plt.subplots(2,6,figsize=(14,5))
        for ax in axes.flat: ax.axis('off')
        for row,indices,images,labels,ds in [(0,ids[si],tr[0],tr[1],ss[order]),(1,ti,te[0],te[1],scores[ti,col])]:
            for n,(idx,score) in enumerate(zip(indices,ds)):
                axes[row,n].imshow(images[idx].permute(1,2,0)); axes[row,n].set_title(f'y={int(labels[idx])}\nscore={score:.3f}'); details.append(dict(pair=f'{i}-{j}',split='train_support' if row==0 else 'test',index=idx,label=int(labels[idx]),score=score,prediction=int(pred[idx]) if row else None))
        plt.tight_layout(); plt.savefig(OUT/f'q4_pair_{i}_{j}.png'); plt.close()
    pd.DataFrame(details).to_csv(OUT/'q4_boundary.csv',index=False); np.savetxt(OUT/'q4_contingency.csv',ct,fmt='%d',delimiter=','); np.savetxt(OUT/'q4_confusion.csv',cm,fmt='%d',delimiter=',')
    # Cluster purity per class versus supervised recall (different quantities).
    disagreement=pd.DataFrame(dict(class_id=np.arange(10),svm_recall=cm.diagonal()/cm.sum(1),largest_cluster_fraction=ct.max(1)/ct.sum(1))); disagreement['gap']=disagreement.svm_recall-disagreement.largest_cluster_fraction; disagreement.to_csv(OUT/'q4_disagreement.csv',index=False)
    result=dict(C=selected.C,kernel=selected.kernel,test_accuracy=(pred==truth).mean(),k=k,ARI=adjusted_rand_score(truth,clusters),NMI=normalized_mutual_info_score(truth,clusters)); pd.DataFrame([result]).to_csv(OUT/'q4_final.csv',index=False); print(result,disagreement)
if __name__=='__main__': main()
