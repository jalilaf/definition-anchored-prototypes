"""Pre-specified tau estimators from credibility theory (Buhlmann), plus tau sensitivity curve.
Same splits as the main runs (seed 7). Extra randomness uses a separate generator.

For a given code k and training half:
  every code j gets up to k labelled examples from the training half (code k: its own k-shot set),
  s2_w = pooled within-code spread  sum ||e - mean_j||^2 / (n_j - 1)   (codes with n_j >= 2)
  a    = mean_j ( ||mean_j - m_j||^2 - s2_w / n_j ), floored at 1e-6
  tau  = s2_w / a        (Buhlmann: expected process variance / variance of hypothetical means)
  Variant 'pure'  : m_j = d_j               (prior mean = definition)
  Variant 'offset': m_j = d_j + c, c = mean_j(mean_j - d_j) estimated from the other codes
                    (prior mean = definition moved into the 'answer style' region)
  If no code has n_j >= 2 (k = 1): tau = 1 (final rule; an earlier version used tau = 4).
"""
import json, numpy as np, sys, time
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/home/claude/rig'); sys.path.insert(0, '/home/claude/proto')
from common import load_sets, nz, proto, loo_tau

FIX = [0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]

def buhl(E, Y, Ed, tr, k, tp, kk, srng, offset):
    K = Y.shape[1]; means = {}; ns = {}; ss = 0.0; df = 0
    for j in range(K):
        if j == k: idx = tp
        else:
            pj = tr[Y[tr, j] == 1]
            if len(pj) == 0: continue
            pj = srng.permutation(pj)
            idx = pj if kk is None else pj[:kk]
        m = E[idx].mean(0); means[j] = m; ns[j] = len(idx)
        if len(idx) >= 2: ss += ((E[idx] - m) ** 2).sum(); df += len(idx) - 1
    if df == 0: return 1.0, np.zeros(E.shape[1])  # final rule (fixed 25 Nov 2026): tau = 1 when every code has one example
    s2w = ss / df
    c = np.zeros(E.shape[1])
    if offset:
        others = [j for j in means if j != k]
        if others: c = np.mean([means[j] - Ed[j] for j in others], 0)
    a = np.mean([((means[j] - (Ed[j] + c)) ** 2).sum() - s2w / ns[j] for j in means])
    return float(np.clip(s2w / max(a, 1e-6), 0, 1e4)), c

def run(name, E, Y, Ed, R, KS=(1, 2, 4, 8, None), seed=7):
    rng = np.random.default_rng(seed); N, K = Y.shape; rec = []
    for r in range(R):
        for k in range(K):
            y = Y[:, k]; pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
            if len(pos) < 2: continue
            rp = rng.permutation(pos); rn = rng.permutation(neg)
            ntr = max(1, len(pos) // 2); tr_p, te_p = rp[:ntr], rp[ntr:]; nn = len(neg) // 2; tr_n, te_n = rn[:nn], rn[nn:]
            te = np.r_[te_p, te_n]; yte = y[te]; Ete = E[te]; tr = np.r_[tr_p, tr_n]
            for kk in KS:
                if kk is not None and kk > len(tr_p): continue
                tp = tr_p if kk is None else tr_p[:kk]; Ep, En = E[tp], E[tr_n]; d = Ed[k]
                bneg = Ete @ nz(En.mean(0)); S = {}
                lo = loo_tau(Ep, En, d); ts = max(lo, key=lo.get) if lo else 4
                S['Def-anchored (tau LOO)'] = (Ete @ proto(Ep, d, ts) - bneg, ts)
                srng = np.random.default_rng([seed, r, k, -1 if kk is None else kk])
                tb, _ = buhl(E, Y, Ed, tr, k, tp, kk, srng, False)
                S['Buhlmann tau (pure)'] = (Ete @ proto(Ep, d, tb) - bneg, tb)
                srng = np.random.default_rng([seed, r, k, -1 if kk is None else kk])
                to, c = buhl(E, Y, Ed, tr, k, tp, kk, srng, True)
                S['Buhlmann tau (offset)'] = (Ete @ proto(Ep, nz(d + c), to) - bneg, to)
                for t in FIX: S[f'fixed tau={t}'] = (Ete @ proto(Ep, d, t) - bneg, t)
                for m, (s, t) in S.items():
                    rec.append(dict(set=name, code=int(k), npos=int(len(pos)), k='all' if kk is None else kk, rep=r,
                                    method=m, auc=float(roc_auc_score(yte, s)), tau=float(t)))
    return rec

if __name__ == '__main__':
    import minilm
    pre = {'Experiences': ('/home/claude/proto/E_Experiences.npy', '/home/claude/defs/Ed_official.npy'),
           'Concerns': ('/home/claude/proto/E_Concerns.npy', '/home/claude/defs/Ed_official.npy')}
    for n in ['terror', 'party', 'cand']: pre['ANES_' + n] = (f'/home/claude/anes/E_{n}.npy', f'/home/claude/anes/Ed_{n}.npy')
    rec = []
    for name, (txt, Y, defs, R) in load_sets().items():
        t = time.time()
        if name in pre: E = nz(np.load(pre[name][0])); Ed = nz(np.load(pre[name][1]))
        else: E = nz(np.asarray(minilm.encode(txt))); Ed = nz(np.asarray(minilm.encode(defs)))
        rec += run(name, E, Y, Ed, 50 if name in ('ANES_terror', 'ANES_party', 'ANES_cand') else R)
        print(name, round(time.time() - t), 's', flush=True)
        json.dump(rec, open('/home/claude/rig/res_buhl.json', 'w'))
    print('done', len(rec))
