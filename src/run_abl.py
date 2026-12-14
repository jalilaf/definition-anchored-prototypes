"""Ablations with MiniLM (same splits as main runs). Usage: python run_abl.py"""
import json, numpy as np, sys, time
sys.path.insert(0, '/home/claude/rig'); sys.path.insert(0, '/home/claude/proto')
from common import load_sets, run, nz
pre = {'Experiences': ('/home/claude/proto/E_Experiences.npy', '/home/claude/defs/Ed_official.npy'),
       'Concerns': ('/home/claude/proto/E_Concerns.npy', '/home/claude/defs/Ed_official.npy')}
for n in ['terror', 'party', 'cand']: pre['ANES_' + n] = (f'/home/claude/anes/E_{n}.npy', f'/home/claude/anes/Ed_{n}.npy')
sets = load_sets(); rec = []; import minilm
for name, (txt, Y, defs, R) in sets.items():
    t = time.time()
    if name in pre: E = nz(np.load(pre[name][0])); Ed = nz(np.load(pre[name][1]))
    else: E = nz(np.asarray(minilm.encode(txt))); Ed = nz(np.asarray(minilm.encode(defs)))
    rec += run(name, E, Y, Ed, R, methods={'full', 'abl'})
    print(name, round(time.time() - t), 's', flush=True)
json.dump(rec, open('/home/claude/rig/res_abl.json', 'w')); print('done', len(rec))
