"""Saves the activation of the last prompt token at each of the 40 layers,
for all 3,000 prompts -> activations.pt (about 830 MB, not in the repository).

The original run also generated 60-token answers for every prompt in the same
session. That earlier pass is not part of this repository.

Option (environment variable): LIMIT=20 short test
"""
import json, os, time, torch
from pathlib import Path

from load_model import build_inputs, load_model, memory_line

HERE = Path(__file__).resolve().parent
rows = [json.loads(line) for line in open(HERE / 'prompts.jsonl', encoding='utf-8')]
limit = int(os.environ.get('LIMIT', '0'))
if limit: rows = rows[::max(1, len(rows) // limit)][:limit]
print('prompts to process:', len(rows), flush=True)
model, tok = load_model()

# ---- Template check ----
examples = [r for r in rows if r['side'] == 'a' and r['template'] == 't1' and r['language'] == 'es'][:5] or rows[:3]
for r in examples:
    print(f"\n===== {r['id']} =====\n{build_inputs(tok, r['user'], r['system'])[0]}", flush=True)
endings = {build_inputs(tok, r['user'], r['system'])[0][-40:] for r in rows[:200]}
if len(endings) > 1: raise SystemExit(f'STOP: the prompts do not all end the same way: {endings}')
print('\ntemplate check: OK (all prompts end the same way)\n', flush=True)

# ---- Activations ----
layers = model.model.language_model.layers
captured = {}
def make_hook(i):
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        captured[i] = hidden[0, -1].detach().to(torch.float16).cpu()
    return hook
handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]

OUT, TMP = HERE / 'activations.pt', HERE / 'activations.tmp'
def save(n):
    torch.save({'acts': acts[:n].clone(), 'meta': rows[:n], 'ntok': n_tokens[:n], 'top': top[:n]}, TMP)
    os.replace(TMP, OUT)

acts, n_tokens, top, t0 = None, [], [], time.time()
for n, r in enumerate(rows):
    text, inputs = build_inputs(tok, r['user'], r['system'])
    captured.clear()
    with torch.no_grad(): output = model(**inputs)
    v = torch.stack([captured[i] for i in range(len(layers))])
    if acts is None: acts = torch.empty(len(rows), *v.shape, dtype=torch.float16)
    acts[n] = v; n_tokens.append(inputs['input_ids'].shape[1])
    try:      # the 5 most likely first tokens of the answer, with their probability
        probs = torch.softmax(output.logits[0, -1].float(), -1).topk(5)
        top.append([(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(probs.values, probs.indices)])
    except Exception as e:
        top.append(None)
        if n == 0: print('no logits for the first token:', str(e)[:120])
    count = n + 1
    if count % 250 == 0 or count == len(rows):
        s = time.time() - t0
        memory_line(f'{count:5d}/{len(rows)} | {s / count:4.2f} s each | about {round((len(rows) - count) * s / count / 60)} min left')
    if count % 500 == 0: save(count)
save(len(rows))
for handle in handles: handle.remove()
print(f'\nDONE: {len(rows)} prompts in {round((time.time() - t0) / 60, 1)} min | {OUT} | shape {tuple(acts.shape)}'
      f' | non-finite values: {int((~torch.isfinite(acts.float())).sum())}')
print('example of likely first tokens:', top[0], flush=True)
