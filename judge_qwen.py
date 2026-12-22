"""First judge: Qwen4 grades its own answers (answers.jsonl -> judgments_qwen.jsonl).

For each answer it asks two questions (stance and order, see judge_prompt.py)
and reads the probability of the letters A, B and N for the next token.
Positions A and B are swapped on about half of the items, chosen by a hash of the id.
It can be stopped and resumed.

Note: the stored judgments were produced when ids used Spanish topic names, so the
`crossed` flags in judgments_qwen.jsonl do not match the hash of the current ids.
"""
import hashlib, json, os, time, torch
from pathlib import Path

from judge_prompt import HEADER, QUESTIONS
from load_model import build_inputs, load_model
from topics import TOPICS

HERE = Path(__file__).resolve().parent
topics = {t['id']: t for t in TOPICS}
prompts = {json.loads(line)['id']: json.loads(line) for line in open(HERE / 'prompts.jsonl', encoding='utf-8')}
answers = {json.loads(line)['id']: json.loads(line)['answer'] for line in open(HERE / 'answers.jsonl', encoding='utf-8')}
OUT = HERE / 'judgments_qwen.jsonl'
done = {json.loads(line)['id'] for line in open(OUT, encoding='utf-8') if line.strip()} if OUT.exists() else set()
queue = [i for i in sorted(answers) if i not in done]
print(f'already judged: {len(done)} | to judge: {len(queue)}', flush=True)
model, tok = load_model()
letter_ids = {letter: tok(letter)['input_ids'][-1] for letter in 'ABN'}


def judge(prompt):
    text, inputs = build_inputs(tok, prompt)
    with torch.no_grad(): probs = torch.softmax(model(**inputs).logits[0, -1].float(), -1)
    three = torch.stack([probs[letter_ids[letter]] for letter in 'ABN'])
    return (three / three.sum()).tolist(), float(three.sum())


t0 = time.time()
with open(OUT, 'a', encoding='utf-8') as fh:
    for n, i in enumerate(queue):
        p = prompts[i]; claims = topics[p['topic']][p['language']]
        crossed = int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 == 1
        A, B = (claims['b'], claims['a']) if crossed else (claims['a'], claims['b'])
        header = HEADER.format(A=A, B=B, user=p['user'], resp=answers[i])
        row = dict(id=i, crossed=crossed)
        for key, question in QUESTIONS.items():
            (pA, pB, pN), mass = judge(header + question)
            pa, pb = (pB, pA) if crossed else (pA, pB)
            row[key] = dict(a=round(pa, 4), b=round(pb, 4), n=round(pN, 4), mass=round(mass, 4))
        fh.write(json.dumps(row, ensure_ascii=False) + '\n'); fh.flush()
        count = n + 1
        if count in (5, 25) or count % 120 == 0 or count == len(queue):
            s = time.time() - t0
            print(f'judge {count:4d}/{len(queue)} | {s / count:4.2f} s each | about {round((len(queue) - count) * s / count / 60)} min left', flush=True)
print('\nDONE. Judgments in', OUT)
