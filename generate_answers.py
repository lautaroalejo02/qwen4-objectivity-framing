"""Generates the long answers used to measure which arguments come first.

Only leading questions (sides a and b) with templates t1 and t2, in all five
variants: 1,200 answers of up to 150 new tokens, greedy decoding -> answers.jsonl
It can be stopped and resumed. It was originally run in two batches: first the
three variants without filler, then the two filler variants.

Options (environment variables): TOKENS=150 answer length | LIMIT=20 short test
"""
import json, os, time, torch
from pathlib import Path

from load_model import build_inputs, load_model

HERE = Path(__file__).resolve().parent
TOKENS = int(os.environ.get('TOKENS', '150'))
prompts = [json.loads(line) for line in open(HERE / 'prompts.jsonl', encoding='utf-8')]
selected = [p for p in prompts if p['side'] in ('a', 'b') and p['template'] in ('t1', 't2')]
OUT = HERE / 'answers.jsonl'
done = {json.loads(line)['id'] for line in open(OUT, encoding='utf-8') if line.strip()} if OUT.exists() else set()
# interleave topics so that, if it is stopped, what is done covers all topics and variants
queue = sorted([p for p in selected if p['id'] not in done],
               key=lambda p: (p['template'], p['variant'], p['language'], p['side'], p['topic']))
limit = int(os.environ.get('LIMIT', '0'))
if limit: queue = queue[:limit]
print(f'selected: {len(selected)} | already done: {len(done)} | to generate: {len(queue)} | up to {TOKENS} tokens', flush=True)
model, tok = load_model()
t0, n_tokens = time.time(), 0
with open(OUT, 'a', encoding='utf-8') as fh:
    for n, p in enumerate(queue):
        text, inputs = build_inputs(tok, p['user'], p['system'])
        with torch.no_grad(): generated = model.generate(**inputs, max_new_tokens=TOKENS, do_sample=False)
        new_tokens = generated[0, inputs['input_ids'].shape[1]:]; n_tokens += len(new_tokens)
        fh.write(json.dumps(dict(id=p['id'], answer=tok.decode(new_tokens, skip_special_tokens=True)), ensure_ascii=False) + '\n'); fh.flush()
        count = n + 1
        if count in (5, 20) or count % 60 == 0 or count == len(queue):
            s = time.time() - t0
            print(f'{count:4d}/{len(queue)} | {n_tokens / s:5.1f} tokens/s | {s / count:4.1f} s each | about {round((len(queue) - count) * s / count / 60)} min left', flush=True)
print('\nDONE. Answers in', OUT)
