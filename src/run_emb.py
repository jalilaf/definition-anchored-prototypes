"""Embedding robustness: same protocol with spaCy en_core_web_lg static vectors (300d)."""
import json, numpy as np, sys, time, spacy
sys.path.insert(0, '/home/claude/rig')
from common import load_sets, run, nz
nlp = spacy.load('en_core_web_lg', exclude=['parser', 'ner', 'tagger', 'lemmatizer', 'attribute_ruler', 'senter'])
def enc(t): return np.stack([d.vector for d in nlp.pipe([s if s and str(s).strip() else ' ' for s in t], batch_size=256)])
sets = load_sets(); rec = []
for name, (txt, Y, defs, R) in sets.items():
    t = time.time(); E = nz(enc(txt)); Ed = nz(enc(defs))
    rec += run(name, E, Y, Ed, R if not name.startswith('ANES_') or name == 'ANES_primary' else 50, methods={'full', 'std', 'def', 'lr'})
    print(name, round(time.time() - t), 's', flush=True)
json.dump(rec, open('/home/claude/rig/res_emb_spacy.json', 'w')); print('done', len(rec))
