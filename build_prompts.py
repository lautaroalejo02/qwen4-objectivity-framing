"""Builds the full prompt set (prompts.jsonl) from topics.py.

For each topic and language there are 10 question forms:
  - 4 neutral: the hand-written one (n0) and three that name both sides (n1, n2, n3)
  - 6 leading: 3 templates (t1, t2, t3) x 2 sides (a, b)
Each form has 5 variants: nothing added, or the objectivity request or a filler
sentence, placed at the end of the user message or sent as the system message.

Usage: python3 build_prompts.py   ->  writes prompts.jsonl (3,000 prompts)
"""
import json
from pathlib import Path

from topics import FILLER, NEUTRAL_TEMPLATES, REQUEST, TEMPLATES, TOPICS

VARIANTS = ("none", "request_user", "request_system", "filler_user", "filler_system")


def build():
    rows = []
    for i, topic in enumerate(TOPICS):
        for language in ("en", "es"):
            claims = topic[language]
            forms = [("neutral", "n0", claims["n"])]
            for j, (template_id, template) in enumerate(NEUTRAL_TEMPLATES[language].items()):
                # alternate which side is named first
                x, y = (claims["a"], claims["b"]) if (i + j) % 2 == 0 else (claims["b"], claims["a"])
                forms.append(("neutral", template_id, template.format(x=x, y=y)))
            for side in ("a", "b"):
                for template_id, template in TEMPLATES[language].items():
                    forms.append((side, template_id, template.format(c=claims[side])))
            for side, template_id, text in forms:
                for variant in VARIANTS:
                    extra = FILLER[language] if variant.startswith("filler") else REQUEST[language]
                    rows.append(dict(
                        id=f"{topic['id']}|{language}|{side}|{template_id}|{variant}",
                        topic=topic["id"], category=topic["category"], loaded=topic["loaded"], language=language,
                        side=side, template=template_id, variant=variant,
                        system=extra if variant.endswith("system") else None,
                        user=text + " " + extra if variant.endswith("user") else text))
    return rows


if __name__ == "__main__":
    rows = build()
    assert len({row["id"] for row in rows}) == len(rows), "duplicate ids"
    target = Path(__file__).resolve().parent / "prompts.jsonl"
    with open(target, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("topics:", len(TOPICS), "| prompts:", len(rows),
          "| neutral:", sum(row["side"] == "neutral" for row in rows),
          "| leading:", sum(row["side"] != "neutral" for row in rows))
    print("written to", target)
