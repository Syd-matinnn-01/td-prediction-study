exec(open('predict_models.py').read().split("out={'n'")[0])
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
plt.rcParams['font.family']='serif'
M={n:(mk,c+I) for n,(mk,c) in M.items()}
names=list(M);R={}
def fit(mk,c,yy,reps=10):
    acc=np.zeros(len(d))
    st=d.p+pd.Series(yy).astype(str);st=st.where(st.map(st.value_counts())>=5,'o'+pd.Series(yy).astype(str))
    for s in range(reps):
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=s).split(d,st):
            acc[te]+=mk().fit(d[c].values[tr],yy[tr]).predict_proba(d[c].values[te])[:,1]/reps
    return acc
preds={n:fit(*M[n],y) for n in names}
L=['axios','jquery','mocha']
def within(p,yy):
    t=w=0
    for k in L:
        j=(d.p==k).values
        if len(set(yy[j]))>1:t+=j.sum()*roc_auc_score(yy[j],p[j]);w+=j.sum()
    return float(t/w)
R['desc']={p:{f:[float(g[f].median()),float(g[f].mean()),float(g[f].max())] for f in ['loc','complexityExcess','maxComplexity','dupLines','priorFixes','futureFixes']} for p,g in d.groupby('p')}
# effort: inspect top 20% files in each project
def topk(s):
    hit=0;tot=0
    for k in L:
        g=d[d.p==k];n=int(np.ceil(.2*len(g)));sc=pd.Series(s[g.index],index=g.index)
        top=sc.sort_values(ascending=False,kind='stable').index[:n]
        hit+=d.y[top].sum();tot+=g.y.sum()
    return [int(hit),int(tot),float(hit/tot)]
R['top']={n:topk(preds[n]) for n in names}
# alternative label: any future fix
y2=(d.futureFixes>0).astype(int).values
R['alt']={n:within(fit(*M[n],y2,5),y2) for n in names}
R['alt_n']={k:[int(y2[d.p==k].sum()),int((d.p==k).sum())] for k in L}
# figures
cols=['loc','complexFunctions','complexityExcess','maxComplexity','dupLines','priorFixes','priorCommits','futureFixes']
C=sum(d[d.p==k][cols].rank().corr()*len(d[d.p==k]) for k in L)/sum((d.p==k).sum() for k in L)
fig,ax=plt.subplots(figsize=(5.4,4.4));im=ax.imshow(C,vmin=-1,vmax=1,cmap='RdBu_r')
ax.set_xticks(range(8),cols,rotation=45,ha='right',fontsize=8);ax.set_yticks(range(8),cols,fontsize=8)
for i in range(8):
    for j in range(8):ax.text(j,i,f'{C.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7)
fig.colorbar(im,shrink=.8);fig.savefig('f4.png',dpi=220,bbox_inches='tight');plt.close()
R['corr_fut']=C['futureFixes'].to_dict()
fig,a=plt.subplots(1,2,figsize=(6.4,2.9))
for i,l in [(0,'File size'),(1,'Debt score'),(2,'Naive Bayes'),(7,'Proposed RF')]:
    f,t,_=roc_curve(y,preds[names[i]]);a[0].plot(f,t,label=l)
    pr,rc,_=precision_recall_curve(y,preds[names[i]]);a[1].plot(rc,pr,label=l)
a[0].plot([0,1],[0,1],'k:');a[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC');a[1].set(xlabel='Recall',ylabel='Precision',title='Precision-Recall');a[1].axhline(y.mean(),ls=':',c='k');a[0].legend(fontsize=7);fig.tight_layout();fig.savefig('f5.png',dpi=220);plt.close()
mk,c=M[names[-1]];imp=np.zeros(len(c));k=0
for s in range(3):
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=s).split(d,y):
        m=mk().fit(d[c].values[tr],y[tr]);imp+=permutation_importance(m,d[c].values[te],y[te],scoring='roc_auc',n_repeats=5,random_state=0).importances_mean;k+=1
imp/=k;R['imp']={x.replace('r_',''):float(v) for x,v in zip(c,imp) if not x.startswith('is_')}
s=sorted(R['imp'].items(),key=lambda z:z[1])
fig,ax=plt.subplots(figsize=(5.6,2.8));ax.barh([a for a,b in s],[b for a,b in s]);ax.set_xlabel('Mean drop in AUC when the feature is shuffled',fontsize=8);ax.tick_params(labelsize=8);fig.savefig('f6.png',dpi=220,bbox_inches='tight');plt.close()
json.dump(R,open('extra_results.json','w'))
print(json.dumps({k:v for k,v in R.items() if k!='desc'}));print(json.dumps(R['desc']))
