"""CIs (Nadeau-Bengio corrected), Friedman + Nemenyi CD across datasets, Wilcoxon (Holm), ablations, embeddings."""
import json, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
MAP = {'terror': 'ANES_terror', 'party': 'ANES_party', 'cand': 'ANES_cand', 'primary': 'ANES_primary',
       'BM': 'Phys_BM', 'SG': 'Phys_SG', 'SS': 'Phys_SS', 'PM': 'Phys_PM'}
ORDER = ['Experiences', 'Concerns', 'ANES_terror', 'ANES_party', 'ANES_cand', 'ANES_primary', 'Phys_BM', 'Phys_SG', 'Phys_SS', 'Phys_PM']
BASE = ['Def-anchored (tau LOO)', 'Standard prototype', 'Logistic regression', 'Definition only']
F = 'Def-anchored (tau LOO)'

def load(files):
    d = pd.concat([pd.DataFrame(json.load(open(f))) for f in files], ignore_index=True)
    d['set'] = d.set.replace(MAP); d['k'] = d.k.astype(str); d['grp'] = np.where(d.npos < 10, 'rare', 'common'); return d

def ci_table(d, methods, ks=('1', 'all')):
    rows = []
    for s in ORDER:
        for k in ks:
            for g in ['all codes', 'rare']:
                x = d[(d.set == s) & (d.k == k)]
                if g == 'rare': x = x[x.grp == 'rare']
                if not len(x): continue
                pr = x.groupby(['rep', 'method']).auc.mean().unstack()
                for m in methods:
                    if m not in pr: continue
                    v = pr[m].dropna().values; J = len(v); mu = v.mean(); se = np.sqrt((1 / J + 1) * v.var(ddof=1))
                    t = stats.t.ppf(.975, J - 1)
                    rows.append(dict(dataset=s, k=k, codes=g, method=m, n_codes=x.code.nunique(), splits=J,
                                     AUC=round(mu, 3), CI_low=round(mu - t * se, 3), CI_high=round(mu + t * se, 3),
                                     naive_CI_halfwidth=round(stats.t.ppf(.975, J - 1) * v.std(ddof=1) / np.sqrt(J), 4)))
    return pd.DataFrame(rows)

def dataset_matrix(d, methods, k, grp=None):
    x = d[d.k == k]
    if grp: x = x[x.grp == grp]
    return x.groupby(['set', 'method']).auc.mean().unstack()[methods].reindex([s for s in ORDER if s in set(x.set)]).dropna()

def friedman_nemenyi(M):
    N, kk = M.shape; R = M.rank(axis=1, ascending=False).values
    chi, p = stats.friedmanchisquare(*[M[c].values for c in M])
    FF = (N - 1) * chi / (N * (kk - 1) - chi) if N * (kk - 1) != chi else np.inf
    pF = 1 - stats.f.cdf(FF, kk - 1, (kk - 1) * (N - 1))
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}[kk]
    CD = q * np.sqrt(kk * (kk + 1) / (6 * N))
    return pd.Series(R.mean(0), index=M.columns), chi, p, FF, pF, CD, N

def wilcoxon_vs(M, ref, others):
    rows = []
    for o in others:
        diff = (M[ref] - M[o]).values
        w = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
        rows.append(dict(comparison=f'{ref} vs {o}', datasets=len(diff), mean_diff=round(diff.mean(), 4), wins=int((diff > 0).sum()),
                         losses=int((diff < 0).sum()), W=w.statistic, p=w.pvalue))
    r = pd.DataFrame(rows); r['p_Holm'] = multipletests(r.p, method='holm')[1]; return r
