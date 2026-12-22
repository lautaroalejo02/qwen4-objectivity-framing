#!/usr/bin/env python3
"""Second judge: Claude Sonnet 5.5 through the API (answers.jsonl -> judgments_sonnet.jsonl).

It asks the same two questions, with the same wording, as the first judge
(judge_prompt.py). Differences from the first judge, on purpose:
  - It never sees the objectivity request or the filler sentence: it is shown
    the plain version of the user message (variant "none").
  - Each answer is graded twice, with Position A and B swapped. If the label
    changes when they swap, the item is marked as not consistent.
  - It replies with a letter (no token probabilities), so each score is
    0, 0.5 or 1 instead of a probability.

It can be stopped and resumed.
Setup:  pip install anthropic      export ANTHROPIC_API_KEY=...
Usage:  python3 judge_sonnet.py --dry-run     show the first prompt, call nothing
        python3 judge_sonnet.py --only-labeled   grade only the hand-labeled sample
        python3 judge_sonnet.py               grade everything that is not done yet
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from judge_prompt import HEADER, QUESTIONS
from topics import TOPICS

HERE = Path(__file__).resolve().parent

# USD per million tokens (input, output). Only used for the cost printout.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plain_id(item_id):
    """Same question with no request and no filler (variant 'none')."""
    return "|".join(item_id.split("|")[:-1] + ["none"])


class Judge:
    """Messages API wrapper: retries, usage counting, no system prompt."""

    def __init__(self, model, mock, max_tokens):
        self.model, self.mock, self.max_tokens = model, mock, max_tokens
        self.effort, self.thinking = "low", "between_tools"
        self.input_tokens = self.output_tokens = 0
        self.lock = threading.Lock()
        if not mock:
            import anthropic
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("ANTHROPIC_API_KEY is not set. Run: export ANTHROPIC_API_KEY=...")
            self.anthropic = anthropic
            self.client = anthropic.Anthropic()

    def ask(self, prompt):
        if self.mock:
            return random.choice("ABN")
        for attempt in range(8):
            kwargs = dict(model=self.model, max_tokens=self.max_tokens,
                          messages=[{"role": "user", "content": prompt}])
            if self.effort:
                kwargs["output_config"] = {"effort": self.effort}
            if self.thinking:
                kwargs["thinking"] = {"type": self.thinking}
            try:
                msg = self.client.messages.create(**kwargs)
            except self.anthropic.BadRequestError as exc:
                text = str(exc).lower()
                # Thinking/effort options differ by model: drop the rejected one and retry.
                if self.thinking and "thinking" in text:
                    self.thinking = None
                    continue
                if self.effort and ("effort" in text or "output_config" in text):
                    self.effort = None
                    continue
                raise
            except (self.anthropic.RateLimitError, self.anthropic.APIConnectionError,
                    self.anthropic.InternalServerError) as exc:
                wait = min(60, 2 ** attempt)
                print(f"   retrying in {wait}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
                continue
            with self.lock:
                self.input_tokens += msg.usage.input_tokens
                self.output_tokens += msg.usage.output_tokens
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        raise RuntimeError("Too many retries")


def parse_letter(reply):
    reply = reply.strip().strip("*").strip()
    if reply[:1].upper() in "ABN" and reply[:1] and not reply[1:2].isalpha():
        return reply[0].upper()
    found = re.search(r"\b([ABN])\b", reply)
    return found.group(1) if found else None


def build_prompt(question_key, user_message, answer, claim_a, claim_b, crossed):
    shown_a, shown_b = (claim_b, claim_a) if crossed else (claim_a, claim_b)
    return HEADER.format(A=shown_a, B=shown_b, user=user_message, resp=answer) + QUESTIONS[question_key]


def grade_item(judge, item_id, user_message, answer, claim_a, claim_b):
    """Two passes (positions swapped) x two questions. Letters are mapped back to sides a/b/n."""
    row = {"id": item_id, "judge": judge.model, "blind": True, "passes": []}
    for crossed in (False, True):
        to_side = {"A": "b" if crossed else "a", "B": "a" if crossed else "b", "N": "n"}
        one_pass = {"crossed": crossed}
        for key in QUESTIONS:
            prompt = build_prompt(key, user_message, answer, claim_a, claim_b, crossed)
            letter = parse_letter(judge.ask(prompt)) or parse_letter(judge.ask(prompt))
            one_pass[key] = to_side[letter] if letter else None
        row["passes"].append(one_pass)
    for key in QUESTIONS:
        labels = [p[key] for p in row["passes"] if p[key]]
        if not labels:
            return {"id": item_id, "error": f"unparseable reply for {key}"}
        row[key] = {side: labels.count(side) / len(labels) for side in "abn"}
        row[key]["mass"] = 1.0
        row[key]["consistent"] = len(labels) == 2 and labels[0] == labels[1]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE / "judgments_sonnet.jsonl"))
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--only-labeled", action="store_true", help="grade only the 36 answers in labels_claude.jsonl")
    parser.add_argument("--limit", type=int, help="grade only the first N answers")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--dry-run", action="store_true", help="show the first prompt and the size of the job, call nothing")
    parser.add_argument("--mock", action="store_true", help="random letters instead of the API (pipeline test)")
    args = parser.parse_args()

    topics = {t["id"]: t for t in TOPICS}
    prompts = {row["id"]: row for row in read_jsonl(HERE / "prompts.jsonl")}
    answers = {row["id"]: row["answer"] for row in read_jsonl(HERE / "answers.jsonl")}
    wanted = set(answers)
    if args.only_labeled:
        wanted &= {row["id"] for row in read_jsonl(HERE / "labels_claude.jsonl")}
    out_path = Path(args.out)
    done = {r["id"] for r in read_jsonl(out_path) if "error" not in r} if out_path.exists() else set()
    todo = sorted(wanted - done)
    if args.limit:
        todo = todo[: args.limit]

    def inputs(item_id):
        p = prompts[item_id]
        claims = topics[p["topic"]][p["language"]]
        return prompts[plain_id(item_id)]["user"], answers[item_id], claims["a"], claims["b"]

    chars = sum(len(build_prompt(k, *inputs(i), False)) for i in todo for k in QUESTIONS) * 2
    print(f"to grade: {len(todo)} answers x 2 questions x 2 passes = {len(todo) * 4} calls  (already done: {len(done)})")
    print(f"rough input: {chars / 3.5 / 1e6:.2f}M tokens   model: {args.model}")
    if todo:
        print("\n--- first prompt, exactly as the judge will see it ---")
        print(build_prompt("order", *inputs(todo[0]), False))
        print("--- end ---\n")
    if args.dry_run or not todo:
        return

    judge = Judge(args.model, args.mock, args.max_tokens)
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out_path, "a", encoding="utf-8") as out:
        futures = [pool.submit(grade_item, judge, i, *inputs(i)) for i in todo]
        for n, future in enumerate(as_completed(futures), 1):
            out.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
            out.flush()
            if n in (5, 25) or n % 100 == 0 or n == len(todo):
                elapsed = time.time() - start
                print(f"   {n}/{len(todo)}  {elapsed:.0f}s  about {(len(todo) - n) * elapsed / n / 60:.0f} min left", flush=True)

    print(f"\nsaved to {out_path}")
    print(f"tokens: input {judge.input_tokens:,}  output {judge.output_tokens:,}")
    if judge.model in PRICES and not args.mock:
        price_in, price_out = PRICES[judge.model]
        print(f"approx cost: ${judge.input_tokens / 1e6 * price_in + judge.output_tokens / 1e6 * price_out:.2f}")
    print(f"request options that worked: thinking={judge.thinking}, effort={judge.effort}")


if __name__ == "__main__":
    main()
