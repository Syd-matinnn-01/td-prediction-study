"""
analyze_results.py - statistics used in the paper.

Reads the CSV files written by td-analyze.js and td-split.js and prints / saves:
  * preliminary cross-sectional check (score vs bug-fix commits over the whole history)
  * time-split main analysis (old score vs future bug-fix commits), size controlled
  * pooled estimates (Fisher z, fixed and random effects), supplementary linear model

Usage:
    python analyze_results.py <folder with the CSV files>      (default: results)
Needs: Python 3, pandas, numpy, scipy.
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats

FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'results'
PROJECTS = {'express': 'express_lib', 'axios': 'axios_lib', 'mocha': 'mocha_lib', 'jquery': 'jquery_src'}
POOLED = ['axios', 'jquery', 'mocha']          # projects with at least 8 files
rk = stats.rankdata

def resid(a, controls):
    B = np.column_stack([np.ones(len(a))] + controls)
    return a - B @ np.linalg.lstsq(B, a, rcond=None)[0]

def partial(x, y, controls):
    """Partial Spearman correlation of x and y after removing the controls (all rank-transformed)."""
    rx, ry = rk(x), rk(y)
    cs = [rk(c) for c in controls]
    return np.corrcoef(resid(rx, cs), resid(ry, cs))[0, 1]

def boot_ci(x, y, controls, B=3000, seed=7):
    rng = np.random.default_rng(seed); n = len(x); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try: vals.append(partial(x[i], y[i], [c[i] for c in controls]))
        except Exception: pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]

def pool(items, k):
    """items = [(r, n), ...]; k = number of controls. Returns fixed- and random-effects estimates."""
    z = np.array([np.arctanh(r) for r, n in items]); w = np.array([n - 3 - k for r, n in items])
    zb = (z * w).sum() / w.sum(); se = 1 / np.sqrt(w.sum()); Q = (w * (z - zb) ** 2).sum(); dfq = len(z) - 1
    C = w.sum() - (w ** 2).sum() / w.sum(); tau2 = max(0, (Q - dfq) / C)
    wr = 1 / (1 / w + tau2); zr = (wr * z).sum() / wr.sum(); ser = 1 / np.sqrt(wr.sum())
    return dict(r=float(np.tanh(zb)), lo=float(np.tanh(zb - 1.96 * se)), hi=float(np.tanh(zb + 1.96 * se)),
                p=float(2 * (1 - stats.norm.cdf(abs(zb / se)))), Q=float(Q), dfq=int(dfq), pQ=float(1 - stats.chi2.cdf(Q, dfq)),
                re_r=float(np.tanh(zr)), re_lo=float(np.tanh(zr - 1.96 * ser)), re_hi=float(np.tanh(zr + 1.96 * ser)))

def ols_compare(d, y, base_cols, extra_cols):
    R = pd.get_dummies(d.repo, drop_first=True).values.astype(float)
    def fit(cols):
        X = np.column_stack([np.ones(len(y))] + cols + [R]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
        return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), X.shape[1], e @ e
    r0, k0, s0 = fit(base_cols); r1, k1, s1 = fit(base_cols + extra_cols); n = len(y)
    F = ((s0 - s1) / (k1 - k0)) / (s1 / (n - k1))
    return dict(r0=float(r0), r1=float(r1), F=float(F), p=float(1 - stats.f.cdf(F, k1 - k0, n - k1)), n=int(n))

out = {}
# ---------------- time-split (main analysis) ----------------
raw = pd.concat([pd.read_csv(f'{FOLDER}/{v}_split24m.csv').assign(repo=k) for k, v in PROJECTS.items()], ignore_index=True)
raw['existsAtHead'] = raw['existsAtHead'].astype(str).str.lower() == 'true'
df = raw[raw.existsAtHead].copy()          # files present at the snapshot AND today
per = {}
for r, g in df.groupby('repo'):
    g = g.reset_index(drop=True); n = len(g)
    s, y, l, pf = g.score.values, g.futureFixes.values, g['loc'].values.astype(float), g.priorFixes.values.astype(float)
    d = dict(n=n, raw=float(stats.spearmanr(s, y)[0]), size=float(stats.spearmanr(l, y)[0]), prior=float(stats.spearmanr(pf, y)[0]),
             main=float(partial(s, y, [l])), main2=float(partial(s, y, [l, pf])))
    if n >= 20: d['ci'] = boot_ci(s, y, [l])
    per[r] = d
out['split_per'] = per
out['pool_main'] = pool([(per[r]['main'], per[r]['n']) for r in POOLED], 1)
out['pool_main2'] = pool([(per[r]['main2'], per[r]['n']) for r in POOLED], 2)
d = df[df.repo.isin(POOLED)].copy(); y = np.log1p(d.futureFixes.values)
ll, lp = np.log(d['loc'].values), np.log1p(d.priorFixes.values)
m = [d.densityComplexity.values, d.densityDuplication.values]
out['ols_size'] = ols_compare(d, y, [ll], m)
out['ols_size_prior'] = ols_compare(d, y, [ll, lp], m)

# ---------------- preliminary cross-sectional check ----------------
cs = pd.concat([pd.read_csv(f'{FOLDER}/{v}.csv').assign(repo=k) for k, v in PROJECTS.items()], ignore_index=True)
cper = {}
for r, g in cs.groupby('repo'):
    g = g.reset_index(drop=True); s, y_, l = g.score.values, g.bugFixes.values, g['loc'].values.astype(float)
    cper[r] = dict(n=int(len(g)), raw=float(stats.spearmanr(s, y_)[0]), size=float(stats.spearmanr(l, y_)[0]), partial=float(partial(s, y_, [l])))
out['cs_per'] = cper
out['cs_pool'] = pool([(cper[r]['partial'], cper[r]['n']) for r in POOLED], 1)
d2 = cs[cs.repo.isin(POOLED)].copy(); y2 = np.log1p(d2.bugFixes.values)
out['cs_ols'] = ols_compare(d2, y2, [np.log(d2['loc'].values)], [d2.densityComplexity.values, d2.densityDuplication.values])

json.dump(out, open('analysis_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
print('\nSaved: analysis_results.json')
