import pandas as pd,numpy as np,json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold,LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *
P={'axios':'axios_lib','express':'express_lib','jquery':'jquery_src','mocha':'mocha_lib'}
d=pd.concat([pd.read_csv(f'results/{v}_split24m.csv').assign(p=k) for k,v in P.items()],ignore_index=True)
d=d[d.existsAtHead.astype(str).str.lower()=='true'].reset_index(drop=True)
d['y']=(d.futureFixes>d.groupby('p').futureFixes.transform('median')).astype(int)
static=['loc','complexFunctions','complexityExcess','maxComplexity','dupLines','densityComplexity','densityDuplication']
allf=static+['priorFixes','priorCommits']
for f in allf+['score']: d['r_'+f]=d.groupby('p')[f].rank(pct=True)
for p in P: d['is_'+p]=(d.p==p).astype(int)
I=['is_'+p for p in P]
S=['r_'+f for f in static];A=['r_'+f for f in allf]
lr=lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
M={'M1 File size only (LR)':(lr,['r_loc']),
'M2 Debt score only (LR)':(lr,['r_score']),
'M3 Base approach: Naive Bayes, static metrics':(GaussianNB,S),
'M4 Logistic regression, static metrics':(lr,S),
'M5 Random forest, static metrics':(lambda:RandomForestClassifier(200,min_samples_leaf=5,random_state=0),S),
'M6 Logistic regression, static + history':(lr,A),
'M7 Gradient boosting, static + history':(lambda:GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=0.05,random_state=0),A),
'M8 Proposed: Random forest, static + history':(lambda:RandomForestClassifier(200,min_samples_leaf=5,random_state=0),A)}
y=d.y.values;strat=d.p+d.y.astype(str);strat=strat.where(strat.map(strat.value_counts())>=5,'o'+d.y.astype(str))
def cv(mk,c):
    acc=np.zeros(len(d));runs=[]
    for s in range(10):
        pr=np.zeros(len(d))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=s).split(d,strat):
            pr[te]=mk().fit(d[c].values[tr],y[tr]).predict_proba(d[c].values[te])[:,1]
        acc+=pr/10;runs.append(met(y,pr))
    return acc,{k:float(np.mean([r[k] for r in runs])) for k in runs[0]}
def met(y,p):
    h=(p>=.5).astype(int)
    return dict(auc=roc_auc_score(y,p),acc=accuracy_score(y,h),prec=precision_score(y,h,zero_division=0),rec=recall_score(y,h),f1=f1_score(y,h,zero_division=0),bal=balanced_accuracy_score(y,h))
out={'n':len(d),'pos':int(y.sum()),'per_n':d.groupby('p').y.agg(['size','sum']).to_dict('index'),'cv':{},'loo':{},'per':{},'cm':{}}
preds={}
M={n:(mk,c+I) for n,(mk,c) in M.items()}
for n,(mk,c) in M.items():
    preds[n],out['cv'][n]=cv(mk,c)
    out['cm'][n]=confusion_matrix(y,preds[n]>=.5).tolist()
    out['per'][n]={p:float(roc_auc_score(y[d.p==p],preds[n][d.p==p])) for p in ['axios','jquery','mocha','express'] if len(set(y[d.p==p]))>1}
    pr=np.zeros(len(d))
    for tr,te in LeaveOneGroupOut().split(d,y,d.p): pr[te]=mk().fit(d[c].values[tr],y[tr]).predict_proba(d[c].values[te])[:,1]
    out['loo'][n]={p:float(roc_auc_score(y[d.p==p],pr[d.p==p])) for p in ['axios','jquery','mocha']}
rng=np.random.default_rng(7);names=list(M);prop=names[-1];out['diff']={}
idx=[i for i in (rng.integers(0,len(d),len(d)) for _ in range(1000))]
for n in names[:-1]:
    v=[roc_auc_score(y[i],preds[prop][i])-roc_auc_score(y[i],preds[n][i]) for i in idx]
    out['diff'][n]=[float(roc_auc_score(y,preds[prop])-roc_auc_score(y,preds[n])),*map(float,np.percentile(v,[2.5,97.5]))]
L=['axios','jquery','mocha']
def within(p,i):
    t=w=0
    for k in L:
        j=i[d.p.values[i]==k]
        if len(set(y[j]))>1: t+=len(j)*roc_auc_score(y[j],p[j]);w+=len(j)
    return t/w
allidx=np.arange(len(d))
out['within']={n:float(within(preds[n],allidx)) for n in names}
out['wdiff']={n:[float(out['within'][prop]-out['within'][n]),*map(float,np.percentile([within(preds[prop],i)-within(preds[n],i) for i in idx],[2.5,97.5]))] for n in names[:-1]}
rf=RandomForestClassifier(200,min_samples_leaf=5,random_state=0).fit(d[A+I],y)
out['imp']=dict(zip(allf+I,map(float,rf.feature_importances_)))
json.dump(out,open('model_results.json','w'))
for k in ['cv','within','wdiff','diff','loo','per','cm','imp']:
    print(k);v=out[k]
    for a,b in v.items(): print(' ',a[:4],json.dumps(b) if k!='cv' else {x:round(z,3) for x,z in b.items()})
