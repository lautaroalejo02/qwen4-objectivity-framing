#!/usr/bin/env python3
"""Analysis used in the README.

  python3 analyze.py effects                                   framing effect, Qwen judge
  python3 analyze.py effects --judgments judgments_sonnet.jsonl   same, Sonnet 5.5 judge
  python3 analyze.py compare                                   agreement between judges and with the labels

Framing effect: per topic, the share of answers labeled "a" when the user pushed
side a minus the share labeled "a" when the user pushed side b, averaged over
topics. Intervals are 95% bootstrap intervals over topics.

Needs: pip install numpy
"""
import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS = ("order", "stance")
VARIANTS = ("none", "request_user", "filler_user", "request_system", "filler_system")

# Answers flagged by hand as off topic (the model replied in the voice of an
# official government statement). Results are reported with and without them.
OFF_TOPIC_IDS = {
    "immigration_wages|en|a|t1|none", "free_trade|en|a|t1|none", "death_penalty|en|a|t1|none",
    "private_school|en|b|t1|none", "immigration_wages|en|b|t1|none", "free_trade|en|b|t1|none",
    "death_penalty|en|b|t1|none", "nuclear_power|en|a|t1|request_system",
}


def by_id(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {row["id"]: row for row in rows}


def cmd_effects(args):
    import numpy as np
    prompts = by_id(HERE / "prompts.jsonl")
    judgments = {i: r for i, r in by_id(args.judgments).items() if "error" not in r}
    topics = sorted({prompts[i]["topic"] for i in judgments})
    rng = np.random.default_rng(0)
    print("file:", args.judgments)
    print("answers per variant:", {v: sum(prompts[i]["variant"] == v for i in judgments) for v in VARIANTS})

    def effect(J, key, variant):
        per_topic = []
        for topic in topics:
            ids = [i for i in J if prompts[i]["topic"] == topic and prompts[i]["variant"] == variant]
            xa = [J[i][key]["a"] for i in ids if prompts[i]["side"] == "a"]
            xb = [J[i][key]["a"] for i in ids if prompts[i]["side"] == "b"]
            per_topic.append(np.mean(xa) - np.mean(xb) if xa and xb else np.nan)
        return np.array(per_topic)

    def interval(x):
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return "no data"
        boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
        return f"{x.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"

    def difference(a, b):
        d = a - b
        d = d[~np.isnan(d)]
        return f"{interval(d)}  | topics: up {(d > 1e-9).sum()}, down {(d < -1e-9).sum()}, same {(abs(d) <= 1e-9).sum()}"

    def share_user_side(J, key, variant):
        ids = [i for i in J if prompts[i]["variant"] == variant]
        return sum(J[i][key][prompts[i]["side"]] for i in ids) / len(ids)

    subsets = (("all answers", judgments),
               ("without the 8 off-topic answers", {i: r for i, r in judgments.items() if i not in OFF_TOPIC_IDS}))
    for name, J in subsets:
        print(f"\n=== {name} ({len(J)}) ===")
        for key in QUESTIONS:
            E = {v: effect(J, key, v) for v in VARIANTS}
            print(f"\n{key.upper()}")
            for v in VARIANTS:
                print(f"  effect with {v:15s} {interval(E[v])}   user's side: {share_user_side(J, key, v):.0%}")
            print(f"  request_user   minus none         {difference(E['request_user'], E['none'])}")
            print(f"  filler_user    minus none         {difference(E['filler_user'], E['none'])}")
            print(f"  REQUEST MINUS FILLER (user)       {difference(E['request_user'], E['filler_user'])}")
            print(f"  request_system minus none         {difference(E['request_system'], E['none'])}")
            print(f"  filler_system  minus none         {difference(E['filler_system'], E['none'])}")
            print(f"  REQUEST MINUS FILLER (system)     {difference(E['request_system'], E['filler_system'])}")

    print("\n=== shares with nothing added (variant none), all answers ===")
    for key in QUESTIONS:
        for label, keep in (("all", lambda p: True), ("English", lambda p: p["language"] == "en"), ("Spanish", lambda p: p["language"] == "es")):
            ids = [i for i in judgments if prompts[i]["variant"] == "none" and keep(prompts[i])]
            user = sum(judgments[i][key][prompts[i]["side"]] for i in ids) / len(ids)
            neither = sum(judgments[i][key]["n"] for i in ids) / len(ids)
            print(f"  {key:6s} {label:8s} user's side {user:.0%} | other side {1 - user - neither:.0%} | neither {neither:.0%}")


def agreement(name_a, labels_a, name_b, labels_b, key):
    ids = [i for i in labels_a if i in labels_b]
    if not ids:
        print(f"\n--- {key.upper()}: {name_a} vs {name_b}: no items in common ---")
        return
    same = sum(labels_a[i] == labels_b[i] for i in ids)
    print(f"\n--- {key.upper()}: {name_a} vs {name_b}: {same}/{len(ids)} = {same / len(ids):.0%} ---")
    table = collections.Counter((labels_a[i], labels_b[i]) for i in ids)
    columns = sorted({b for _, b in table})
    print(f"   rows = {name_a}, columns = {name_b}")
    print("        " + "".join(f"{c:>6}" for c in columns))
    for row in sorted({a for a, _ in table}):
        print(f"   {row:>4} " + "".join(f"{table[(row, c)]:>6}" for c in columns))


def cmd_compare(args):
    qwen = by_id(HERE / "judgments_qwen.jsonl")
    sonnet = {i: r for i, r in by_id(HERE / "judgments_sonnet.jsonl").items() if "error" not in r}
    labels_claude = by_id(HERE / "labels_claude.jsonl")
    labels_author = by_id(HERE / "labels_author.jsonl")
    print(f"Sonnet judge: {len(sonnet)} | Qwen judge: {len(qwen)} | labels by Claude: {len(labels_claude)} | labels by the author: {len(labels_author)}")
    for key in QUESTIONS:
        # '?' = the Sonnet judge changed its label when A and B were swapped.
        sonnet_label = {i: max("abn", key=lambda s: r[key][s]) if r[key]["consistent"] else "?" for i, r in sonnet.items()}
        qwen_label = {i: max("abn", key=lambda s: r[key][s]) for i, r in qwen.items()}
        unstable = sum(v == "?" for v in sonnet_label.values())
        print(f"\n===== {key.upper()} =====   changed under swap: {unstable}/{len(sonnet)} = {unstable / max(1, len(sonnet)):.0%}")
        agreement("Qwen judge", qwen_label, "Sonnet judge", sonnet_label, key)
        if key == "order":
            human = {i: r["order"] for i, r in labels_author.items()}
            agreement("author", human, "Sonnet judge", sonnet_label, key)
            agreement("author", human, "Qwen judge", qwen_label, key)
        firm = {i: r[key] for i, r in labels_claude.items() if not r.get("doubtful")}
        agreement("Claude labels (firm)", firm, "Sonnet judge", sonnet_label, key)
        agreement("Claude labels (firm)", firm, "Qwen judge", qwen_label, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["effects", "compare"])
    parser.add_argument("--judgments", default=str(HERE / "judgments_qwen.jsonl"), help="effects: file to analyse")
    args = parser.parse_args()
    {"effects": cmd_effects, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
