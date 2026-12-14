import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/rig'); from analyse import *
OUT = '/mnt/user-data/outputs/RQ1_Rigor_Analyses.xlsx'; FIG = '/mnt/user-data/outputs/RQ1_CD_diagrams.png'
base = load(['/home/claude/defs/res_official.json', '/home/claude/anes/res_terror.json', '/home/claude/anes/res_party.json',
             '/home/claude/anes/res_cand.json', '/home/claude/small/res_primary.json', '/home/claude/phys/res_phys.json'])
abl = load(['/home/claude/rig/res_abl.json']); emb = load(['/home/claude/rig/res_emb_spacy.json'])
SHORT = {F: 'Def-anchored', 'Standard prototype': 'Standard proto', 'Logistic regression': 'Log. regression', 'Definition only': 'Definition only'}

# sanity: full method in ablation run must equal main run (same splits)
chk = pd.merge(base[base.method == F][['set', 'code', 'k', 'rep', 'auc']], abl[abl.method == F][['set', 'code', 'k', 'rep', 'auc']], on=['set', 'code', 'k', 'rep'])
maxdiff = float((chk.auc_x - chk.auc_y).abs().max()); print('split check rows', len(chk), 'max diff', maxdiff)

# 1. CI table
ci = ci_table(base, BASE)

# 2. Friedman / Nemenyi / Wilcoxon
fr, wl, figs = [], [], []
for label, k, g in [('k=1, all codes', '1', None), ('k=1, rare codes', '1', 'rare'), ('all examples, all codes', 'all', None), ('all examples, rare codes', 'all', 'rare')]:
    for variant, dd in [('10 datasets', base), ('7 datasets (physics pooled)', None)]:
        M = dataset_matrix(base, BASE, k, g)
        if dd is None:
            ph = M[M.index.str.startswith('Phys_')].mean(); M = M[~M.index.str.startswith('Phys_')]; M.loc['Physics (pooled)'] = ph
        r, chi, p, FF, pF, CD, N = friedman_nemenyi(M)
        fr.append(dict(setting=label, datasets=variant, N=N, **{f'avg rank: {SHORT[m]}': round(r[m], 2) for m in BASE},
                       Friedman_chi2=round(chi, 2), p_Friedman=round(p, 4), Iman_Davenport_F=round(FF, 2), p_ID=round(pF, 4), Nemenyi_CD=round(CD, 2)))
        w = wilcoxon_vs(M, F, BASE[1:]); w.insert(0, 'datasets', variant); w.insert(0, 'setting', label); wl.append(w)
        if variant == '10 datasets': figs.append((label, r, CD, N))
fr = pd.DataFrame(fr); wl = pd.concat(wl).rename(columns={'datasets': 'N'}) if False else pd.concat(wl)

# 3. dataset matrix (used for ranks)
mat = []
for label, k, g in [('k=1, all codes', '1', None), ('k=1, rare codes', '1', 'rare'), ('all examples, all codes', 'all', None), ('all examples, rare codes', 'all', 'rare')]:
    M = dataset_matrix(base, BASE, k, g).round(3).reset_index(); M.insert(0, 'setting', label); mat.append(M)
mat = pd.concat(mat)

# 4. moderator
x = base[base.k == '1'].groupby(['set', 'code', 'method']).auc.mean().unstack()
M1 = dataset_matrix(base, BASE, '1')
mod = []
for lvl, X in [('dataset (N=10)', M1), ('code (N=%d)' % len(x), x)]:
    gain = X[F] - X['Standard prototype']
    for pred, v in [('Definition only AUC', X['Definition only']), ('Definition only minus Standard proto AUC', X['Definition only'] - X['Standard prototype'])]:
        s = stats.spearmanr(v, gain); mod.append(dict(level=lvl, outcome='Gain vs standard prototype (k=1)', predictor=pred, spearman_rho=round(s.statistic, 3), p=s.pvalue))

# 5. ablations
AB = [F, 'Abl: no negative correction', 'Abl: fixed tau=4 (no LOO)', 'Abl: classic prototype (no def, no neg)']
abt = []
for label, k, g in [('k=1, all codes', '1', None), ('k=1, rare codes', '1', 'rare'), ('all examples, all codes', 'all', None), ('all examples, rare codes', 'all', 'rare')]:
    M = dataset_matrix(abl, AB, k, g)
    row = dict(setting=label, **{f'mean AUC: {m}': round(M[m].mean(), 3) for m in AB})
    w = wilcoxon_vs(M, F, AB[1:])
    for _, rr in w.iterrows():
        nm = rr.comparison.split(' vs ')[1]; row[f'diff vs {nm}'] = rr.mean_diff; row[f'wins/losses vs {nm}'] = f"{rr.wins}/{rr.losses}"; row[f'p_Holm vs {nm}'] = round(rr.p_Holm, 4)
    abt.append(row)
abt = pd.DataFrame(abt).T.reset_index(); abt.columns = ['measure'] + list(abt.iloc[0, 1:]); abt = abt.iloc[1:]
abl_mat = []
for label, k, g in [('k=1, all codes', '1', None), ('all examples, all codes', 'all', None)]:
    M = dataset_matrix(abl, AB, k, g).round(3).reset_index(); M.insert(0, 'setting', label); abl_mat.append(M)
abl_mat = pd.concat(abl_mat)

# 6. embeddings
em = []
for label, k, g in [('k=1, all codes', '1', None), ('k=1, rare codes', '1', 'rare'), ('all examples, all codes', 'all', None), ('all examples, rare codes', 'all', 'rare')]:
    for nm, dd in [('MiniLM (all-MiniLM-L6-v2)', base), ('spaCy en_core_web_lg (static GloVe-type)', emb)]:
        M = dataset_matrix(dd, BASE, k, g); r = friedman_nemenyi(M)[0]; w = wilcoxon_vs(M, F, BASE[1:])
        row = dict(setting=label, embedding=nm, **{f'mean AUC: {SHORT[m]}': round(M[m].mean(), 3) for m in BASE}, **{f'avg rank: {SHORT[m]}': round(r[m], 2) for m in BASE})
        for _, rr in w.iterrows():
            o = SHORT[rr.comparison.split(' vs ')[1]]; row[f'W/L vs {o}'] = f"{rr.wins}/{rr.losses}"; row[f'p_Holm vs {o}'] = round(rr.p_Holm, 4)
        em.append(row)
em = pd.DataFrame(em)
emb_mat = []
for label, k in [('k=1, all codes', '1'), ('all examples, all codes', 'all')]:
    M = dataset_matrix(emb, BASE, k).round(3).reset_index(); M.insert(0, 'setting', label); emb_mat.append(M)
emb_mat = pd.concat(emb_mat)

# 7. reproducibility
rep = pd.DataFrame([
    ('Embedding model (main)', 'all-MiniLM-L6-v2, mean pooling, L2-normalised (numpy re-implementation; identical to sentence-transformers output)'),
    ('Embedding model (robustness)', 'spaCy en_core_web_lg 3.8.0 static word vectors, averaged, L2-normalised'),
    ('Split protocol', 'Per code: random 50/50 split of positives and of negatives; k in {1,2,4,8,all} positives drawn from the training half'),
    ('Repetitions', '150 splits per code (Physics PM: 60; spaCy run on the three large ANES sets: 50)'),
    ('Random seed', 'numpy default_rng(7) for all main runs and ablations (identical splits across methods and runs)'),
    ('Hyperparameter selection', 'tau chosen per code and split by leave-one-out on training positives only, grid {0,0.5,1,2,4,8,16,32,64}; tau=4 if fewer than 2 training positives. No test or validation data used ("true few-shot", Perez et al. 2021)'),
    ('Baselines', 'Standard prototype (tau=0), Definition only, Logistic regression (C=1, class_weight=balanced, max_iter=2000); all on the same embeddings'),
    ('Metric', 'ROC AUC on the held-out half'),
    ('Within-dataset inference', 'Mean over codes per split, then Nadeau & Bengio (2003) corrected resampled t: variance x (1/J + n_test/n_train), n_test/n_train = 1'),
    ('Across-dataset inference', 'Friedman test + Iman-Davenport F, Nemenyi critical difference (alpha=0.05); Wilcoxon signed-rank vs each baseline with Holm correction (Demsar 2006)'),
    ('Rare code', 'Fewer than 10 positive answers in the whole dataset'),
    ('Split check', f'Def-anchored AUCs in the ablation run match the main run on {len(chk)} rows (max abs difference {maxdiff:.1e})'),
    ('Software', 'Python 3.13, numpy, scikit-learn, scipy, statsmodels, spaCy 3.8'),
    ('Hardware / time', '2 CPU cores; full protocol about 1 hour per large ANES set'),
], columns=['item', 'value'])
ds = pd.DataFrame([dict(dataset=s, answers=len(Y), codes=int((Y.sum(0) >= 2).sum()), rare_codes=int(((Y.sum(0) >= 2) & (Y.sum(0) < 10)).sum()),
                        median_words=int(np.median([len(str(t).split()) for t in T])), definitions=src)
                   for s, (T, Y, _, _), src in zip(ORDER, [v for v in __import__('common').load_sets().values()],
                   ['Hynes (official, Ch 6.3.2)'] * 2 + ['ANES 2008 official codebook'] * 4 + ['Holmes et al. 2025 short-prompt definitions'] * 4)])

notes = pd.DataFrame({'note': [
    'Sheet guide: CI = per-dataset mean AUC with 95% corrected CI. Friedman/Wilcoxon = across-dataset tests (Demsar 2006). Ablation = component removal. Embeddings = robustness to the embedding model. Moderator = when the method helps.',
    'Across-dataset tests treat each dataset as one observation. The four physics sets come from one survey and share a codebook, so a second variant pools them into one dataset (N=7).',
    'Nemenyi CD with N=10 and 4 methods is 1.48 ranks: two methods differ only if their average ranks differ by more than this. With 10 datasets the test has low power; non-significance is not evidence of equality.',
    'Naive CI half-width (no correction) is shown for comparison; the corrected CI is the one to report.',
    'Code-level moderator correlations are descriptive: codes inside one dataset are not independent, and the second predictor shares the Standard prototype term with the outcome. The dataset-level correlation is the cleaner test.',
]})

with pd.ExcelWriter(OUT, engine='openpyxl') as xw:
    notes.to_excel(xw, 'Notes', index=False); ds.to_excel(xw, 'Datasets', index=False); ci.to_excel(xw, 'CI_95', index=False)
    mat.to_excel(xw, 'Dataset_means', index=False); fr.to_excel(xw, 'Friedman_Nemenyi', index=False); wl.round(4).to_excel(xw, 'Wilcoxon_Holm', index=False)
    mod.__class__ and pd.DataFrame(mod).to_excel(xw, 'Moderator', index=False)
    abt.to_excel(xw, 'Ablation_summary', index=False); abl_mat.to_excel(xw, 'Ablation_by_dataset', index=False)
    em.to_excel(xw, 'Embedding_summary', index=False); emb_mat.to_excel(xw, 'Embedding_by_dataset', index=False); rep.to_excel(xw, 'Reproducibility', index=False)
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
wb = load_workbook(OUT)
for ws in wb:
    for c in ws[1]: c.font = Font(bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='2F4F6F'); c.alignment = Alignment(wrap_text=True, vertical='top')
    for col in ws.columns:
        w = max(len(str(c.value)) if c.value is not None else 0 for c in col); ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 70 if ws.title in ('Notes', 'Reproducibility') else 34)
    ws.freeze_panes = 'A2'
for t in ('Notes', 'Reproducibility'):
    for row in wb[t].iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical='top')
    wb[t].column_dimensions['A'].width = 120 if t == 'Notes' else 28;
wb['Reproducibility'].column_dimensions['B'].width = 110
wb.save(OUT)

# CD diagrams (Demsar style)
fig, axs = plt.subplots(2, 2, figsize=(11, 5.2))
for ax, (label, r, CD, N) in zip(axs.flat, figs):
    kk = len(r); ax.set_xlim(kk + .3, .7); ax.set_ylim(-1.6, 1.3); ax.axis('off')
    ax.hlines(1, 1, kk, color='#333', lw=1)
    for i in range(1, kk + 1): ax.vlines(i, 1, 1.12, color='#333', lw=1); ax.text(i, 1.2, str(i), ha='center', fontsize=9, color='#333')
    srt = r.sort_values()
    for j, (m, v) in enumerate(srt.items()):
        left = j < kk / 2; y = .55 - (j if left else kk - 1 - j) * .45
        ax.vlines(v, y, 1, color='#555', lw=.8); xe = (kk + .2) if not left else .8
        xe = .8 if left else kk + .2
        ax.hlines(y, v, xe if False else (min(v, 1.0) if left else max(v, kk)) , color='#555', lw=.8)
        ax.text(.95 if left else kk + .05, y, f"{SHORT[m]} ({v:.2f})", ha='right' if left else 'left', va='center', fontsize=8.5, color='#111')
    # cliques: groups whose rank range < CD
    vals = srt.values; cl = []
    for i in range(kk):
        j = max(jj for jj in range(i, kk) if vals[jj] - vals[i] <= CD)
        if j > i and not any(a <= i and j <= b for a, b in cl): cl.append((i, j))
    for n_, (a, b) in enumerate(cl): ax.hlines(.8 - n_ * .12, vals[a] - .03, vals[b] + .03, color='#1f5fa8', lw=3)
    ax.hlines(-1.35, 1, 1 + CD, color='#b03a2e', lw=2); ax.text(1 + CD / 2, -1.55, f'CD = {CD:.2f}', ha='center', fontsize=8.5, color='#b03a2e')
    ax.set_title(f'{label} (N={N} datasets)', fontsize=10)
fig.suptitle('Average ranks across datasets (1 = best). Blue bars join methods that are not significantly different (Nemenyi, alpha = 0.05).', fontsize=9.5)
plt.tight_layout(); plt.savefig(FIG, dpi=180); print('saved')
