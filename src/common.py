"""Shared loader + evaluation for the rigor analyses (ablations, embedding comparison)."""
import json, numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
TAUS = [0, 0.5, 1, 2, 4, 8, 16, 32, 64]
def nz(v): return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)

PHYS_DEFS = {'L': 'Limitations: Reasoning that uncertainty arises from an inability to perfectly measure and model all aspects of a real-world experiment.',
             'P': 'Physical Principles: Reasoning that uncertainty is inherent in the theoretical abstraction of an experiment.',
             'S': 'Statistics: Reasoning that uncertainty is inherent to the nature of experiments and repeating trials.'}

def load_sets():
    """Return {name: (texts, Y, def_texts, R_default)} for the 10 evaluation datasets."""
    out = {}
    D = json.load(open('/home/claude/proto/dataset.json')); off = json.load(open('/home/claude/defs/official_defs.json'))
    for sh in ['Experiences', 'Concerns']:
        out[sh] = (D['data'][sh]['text'], np.array(D['data'][sh]['Y']), [off[c] for c in D['codes']], 150)
    A = json.load(open('/home/claude/anes/anes_sets.json'))
    for n in ['terror', 'party', 'cand']:
        out['ANES_' + n] = (A[n]['text'], np.array(A[n]['Y']), A[n]['defs'], 150)
    S = json.load(open('/home/claude/small/primary_set.json'))
    out['ANES_primary'] = (S['text'], np.array(S['Y']), S['defs'], 150)
    d = pd.read_csv('/tmp/ext/perc/classified_student_responses_long_prompt.csv'); codes = ['L', 'P', 'S']
    Y = np.stack([(d.code == c).astype(int).values for c in codes], 1); txt = d.response.astype(str).tolist()
    for ex in ['BM', 'SG', 'SS', 'PM']:
        m = (d.Experiment == ex).values
        out['Phys_' + ex] = ([t for t, k in zip(txt, m) if k], Y[m], [PHYS_DEFS[c] for c in codes], 150 if ex != 'PM' else 60)
    return out

def proto(Ep, d, tau):
    n = len(Ep)
    if n == 0: return d
    lam = n / (n + tau) if n + tau > 0 else 1.0
    return nz(lam * Ep.mean(0) + (1 - lam) * d)

def loo_tau(Ep, En, d, neg=True):
    n = len(Ep)
    if n < 2: return None
    mn = nz(En.mean(0)); bn = En @ mn if neg else np.zeros(len(En)); bp = Ep @ mn if neg else np.zeros(n)
    M = (Ep.sum(0) - Ep) / (n - 1); res = {}
    for t in TAUS:
        lam = (n - 1) / (n - 1 + t) if (n - 1 + t) > 0 else 1.0
        P = nz(lam * M + (1 - lam) * d)
        sp = (Ep * P).sum(1) - bp; sn = En @ P.T - bn[:, None]
        res[t] = float(((sn < sp).mean(0) + 0.5 * (sn == sp).mean(0)).mean())
    return res

def run(name, E, Y, Ed, R, methods, KS=(1, 2, 4, 8, None), seed=7):
    """Same split generator as run_anes.run (same seed -> identical splits)."""
    rng = np.random.default_rng(seed); N, K = Y.shape; rec = []
    for r in range(R):
        for k in range(K):
            y = Y[:, k]; pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
            if len(pos) < 2: continue
            rp = rng.permutation(pos); rn = rng.permutation(neg)
            ntr = max(1, len(pos) // 2); tr_p, te_p = rp[:ntr], rp[ntr:]; nn = len(neg) // 2; tr_n, te_n = rn[:nn], rn[nn:]
            te = np.r_[te_p, te_n]; yte = y[te]; Ete = E[te]
            for kk in KS:
                if kk is not None and kk > len(tr_p): continue
                tp = tr_p if kk is None else tr_p[:kk]; Ep, En = E[tp], E[tr_n]; d = Ed[k]; mneg = nz(En.mean(0))
                bneg = Ete @ mneg; S = {}
                lo = loo_tau(Ep, En, d); ts = max(lo, key=lo.get) if lo else 4
                if 'full' in methods: S['Def-anchored (tau LOO)'] = Ete @ proto(Ep, d, ts) - bneg
                if 'std' in methods: S['Standard prototype'] = Ete @ proto(Ep, d, 0) - bneg
                if 'def' in methods: S['Definition only'] = Ete @ d
                if 'lr' in methods:
                    X = np.r_[Ep, En]; yy = np.r_[np.ones(len(Ep)), np.zeros(len(En))]
                    S['Logistic regression'] = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(X, yy).decision_function(Ete)
                if 'abl' in methods:
                    lo2 = loo_tau(Ep, En, d, neg=False); ts2 = max(lo2, key=lo2.get) if lo2 else 4
                    S['Abl: no negative correction'] = Ete @ proto(Ep, d, ts2)
                    S['Abl: fixed tau=4 (no LOO)'] = Ete @ proto(Ep, d, 4) - bneg
                    S['Abl: classic prototype (no def, no neg)'] = Ete @ proto(Ep, d, 0)
                for m, s in S.items():
                    rec.append(dict(set=name, code=int(k), npos=int(len(pos)), ntrain=int(len(tp)), k='all' if kk is None else kk,
                                    rep=r, method=m, auc=float(roc_auc_score(yte, s)), tau=ts))
    return rec
