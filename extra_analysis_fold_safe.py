"""Figures and extra analyses for the fold-safe evaluation. Run predict_models_fold_safe.py first."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
import predict_models_fold_safe as m

plt.rcParams['font.family'] = 'serif'
d = m.load_data(); y = d.y.to_numpy(int); models = m.make_models(); names = list(models)
pred = pd.read_csv('model_predictions_fold_safe.csv'); res = json.load(open('model_results_fold_safe.json'))
P = {n: pred[n].to_numpy() for n in names}
L = m.WITHIN_PROJECTS; proj = d.project.to_numpy(); out = {}

def within(p, yy, idx):
    t = w = 0
    for k in L:
        j = idx[proj[idx] == k]
        if len(set(yy[j])) > 1:
            t += len(j) * roc_auc_score(yy[j], p[j]); w += len(j)
    return t / w

# bootstrap intervals for (proposed minus other)
rng = np.random.default_rng(7); boot = [rng.integers(0, len(d), len(d)) for _ in range(1000)]
alln = np.arange(len(d)); prop = names[-1]
for key, f in [('pooled', lambda p, i: roc_auc_score(y[i], p[i])), ('within', lambda p, i: within(p, y, i))]:
    base = {n: np.array([f(P[n], i) for i in boot]) for n in names}
    out[key] = {n: [float(f(P[prop], alln) - f(P[n], alln)), *map(float, np.percentile(base[prop] - base[n], [2.5, 97.5]))] for n in names[:-1]}

# top 20% of files in each project
out['top'] = {}
for n in names:
    hit = tot = 0
    for k in L:
        g = d[d.project == k]; s = pd.Series(P[n][g.index], index=g.index)
        top = s.sort_values(ascending=False, kind='stable').index[:int(np.ceil(.2 * len(g)))]
        hit += int(g.y[top].sum()); tot += int(g.y.sum())
    out['top'][n] = [hit, tot]

# alternative label: at least one future fix
y2 = (d.futureFixes > 0).to_numpy(int); out['alt'] = {}
for n, (factory, feats) in models.items():
    p = np.zeros(len(d))
    for seed in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, y2):
            Xtr, Xte, _, _ = m.build_features(d.iloc[tr], d.iloc[te], feats)
            p[te] += factory().fit(Xtr, y2[tr]).predict_proba(Xte)[:, 1] / 5
    out['alt'][n] = float(within(p, y2, alln))

# permutation importance of the proposed model
factory, feats = models[prop]; imp = np.zeros(len(feats)); k = 0
r = np.random.default_rng(0)
for seed in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, y):
        Xtr, Xte, _, _ = m.build_features(d.iloc[tr], d.iloc[te], feats)
        model = factory().fit(Xtr, y[tr]); model.n_jobs = 1
        base = roc_auc_score(y[te], model.predict_proba(Xte)[:, 1])
        for j in range(len(feats)):
            drop = []
            for _ in range(5):
                X = Xte.copy(); X[:, j] = r.permutation(X[:, j])
                drop.append(base - roc_auc_score(y[te], model.predict_proba(X)[:, 1]))
            imp[j] += np.mean(drop)
        k += 1
out['imp'] = dict(zip(feats, map(float, imp / k)))
json.dump(out, open('extra_results_fold_safe.json', 'w'), indent=2)

# figures
short = ['M1 File size only', 'M2 Debt score only', 'M3 Naive Bayes', 'M4 LR static', 'M5 RF static', 'M6 LR static+history', 'M7 GB static+history', 'M8 RF static+history']
x = np.arange(8); fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.barh(x - .2, [res['models'][n]['mean_metrics_across_repeats']['auc'] for n in names], .4, label='Pooled AUC')
ax.barh(x + .2, [res['within_project_auc'][n]['weighted_auc'] for n in names], .4, label='Within-project AUC')
ax.set_yticks(x, short, fontsize=8); ax.invert_yaxis(); ax.set_xlim(.4, .9); ax.legend(fontsize=8, loc='lower right')
fig.savefig('fig_auc.png', dpi=220, bbox_inches='tight'); plt.close()
fig, a = plt.subplots(1, 2, figsize=(6.4, 2.9))
for i, l in [(0, 'File size'), (1, 'Debt score'), (2, 'Naive Bayes'), (7, 'Proposed RF')]:
    f, t, _ = roc_curve(y, P[names[i]]); a[0].plot(f, t, label=l)
    pr, rc, _ = precision_recall_curve(y, P[names[i]]); a[1].plot(rc, pr, label=l)
a[0].plot([0, 1], [0, 1], 'k:'); a[1].axhline(y.mean(), ls=':', c='k'); a[0].legend(fontsize=7)
a[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC'); a[1].set(xlabel='Recall', ylabel='Precision', title='Precision-Recall')
fig.tight_layout(); fig.savefig('fig_roc.png', dpi=220); plt.close()
fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.2))
for ax, i in zip(axs, [0, 2, 7]):
    c = res['models'][names[i]]['confusion_matrix_on_mean_probability']; ax.imshow(c, cmap='Blues'); ax.set_title(short[i], fontsize=8)
    ax.set_xticks([0, 1], ['Low', 'High']); ax.set_yticks([0, 1], ['Low', 'High']); ax.set_xlabel('Predicted', fontsize=8)
    for p_ in range(2):
        for q in range(2): ax.text(q, p_, c[p_][q], ha='center', va='center', color='white' if c[p_][q] > 90 else 'black')
axs[0].set_ylabel('Actual', fontsize=8); fig.tight_layout(); fig.savefig('fig_cm.png', dpi=220); plt.close()
s = sorted([(k, v) for k, v in out['imp'].items() if not k.startswith('is_')], key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(5.6, 2.8)); ax.barh([a for a, b in s], [b for a, b in s]); ax.tick_params(labelsize=8)
ax.set_xlabel('Mean drop in AUC when the feature is shuffled', fontsize=8); fig.savefig('fig_imp.png', dpi=220, bbox_inches='tight'); plt.close()
print(json.dumps(out))
