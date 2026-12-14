# LLM baseline for RQ1 (case study). Runs locally on a Mac (Apple GPU via MPS) or CPU.
import json, os, sys, time, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
MAXREP = 5
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
P = json.load(open('llm_input.json')); CODES, DEFS = P['codes'], P['defs']
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if dev == 'mps' else torch.float32).to(dev).eval()
YES = [tok.encode(w, add_special_tokens=False)[0] for w in ['Yes', ' Yes', 'yes']]
NO = [tok.encode(w, add_special_tokens=False)[0] for w in ['No', ' No', 'no']]
def prompt(code, definition, answer, examples):
    ex = ''.join(f'- "{e}"\n' for e in examples)
    ex = f'Examples of answers that have this code:\n{ex}' if examples else ''
    msg = (f'You code open-ended survey answers about AI and misinformation.\n'
           f'Code: {code}\nDefinition: {definition}\n{ex}'
           f'Answer: "{answer}"\nDoes this answer belong to this code? Reply with Yes or No only.')
    return tok.apply_chat_template([{'role': 'user', 'content': msg}], tokenize=False, add_generation_prompt=True)
@torch.no_grad()
def score(prompts, bs=16):
    out = []
    for i in range(0, len(prompts), bs):
        b = tok(prompts[i:i+bs], return_tensors='pt', padding=True, pad_to_multiple_of=32).to(dev)
        lp = torch.log_softmax(model(**b).logits[:, -1, :].float(), -1)
        out += (torch.logsumexp(lp[:, YES], -1) - torch.logsumexp(lp[:, NO], -1)).cpu().tolist()
    return np.array(out)
log = open('llm_log.txt', 'a'); t0 = time.time()
def say(s): print(s, flush=True); log.write(s + '\n'); log.flush()
say(f'start {time.ctime()} device={dev} model={MODEL}')
rows = []
for sh, v in P['data'].items():
    part = f'llm_part_{sh}.csv'
    if os.path.exists(part): rows += pd.read_csv(part).to_dict('records'); say(f'{sh}: already done'); continue
    T, Y = v['text'], np.array(v['Y']); N, K = Y.shape; R = []
    Z = np.zeros((N, K))
    for k in range(K): Z[:, k] = score([prompt(CODES[k], DEFS[k], T[i] or '(empty)', []) for i in range(N)])
    say(f'{sh}: zero-shot done ({time.time()-t0:.0f}s)')
    for j, s in enumerate([s for s in v['splits'] if s['rep'] < MAXREP]):
        k, te = s['code'], np.array(s['test']); y = Y[te, k]
        R.append(dict(set=sh, rep=s['rep'], code=k, npos=s['npos'], k='0', auc=roc_auc_score(y, Z[te, k])))
        for m in (1, 2):
            if len(s['train_pos']) < m: continue
            ex = [T[i] for i in s['train_pos'][:m]]
            sc = score([prompt(CODES[k], DEFS[k], T[i] or '(empty)', ex) for i in te])
            R.append(dict(set=sh, rep=s['rep'], code=k, npos=s['npos'], k=str(m), auc=roc_auc_score(y, sc)))
        say(f'{sh}: split {j+1}/{len(v["splits"])} ({time.time()-t0:.0f}s)')
    pd.DataFrame(R).to_csv(part, index=False); rows += R
res = pd.DataFrame(rows); res['model'] = MODEL; res.to_csv('llm_results.csv', index=False)
say(f'DONE {time.ctime()} ({time.time()-t0:.0f}s)')
