"""minigpt/eval/data_eval.py — M7 Stage 0: the one downloaded dataset, GSM8K's test split.

GSM8K (Grade School Math 8K) is used as the contamination-detection target
(chapter steps 5, 7, 8) because its presence in web corpora is documented.
Source: the authors' repository, openai/grade-school-math, MIT licence;
test.jsonl is 1,319 problems, about 0.75 MB.  The Hugging Face copy
(openai/gsm8k) holds the same problems as parquet.

  python eval/data_eval.py --print-fetch                  # the exact curl commands
  python eval/data_eval.py --synthetic 300 --dir data_eval_smoke
      GSM8K-format stand-ins for offline use: templated word problems with
      calculator annotations (<<a*b=c>>) and the '#### N' final line, some with
      thousands separators — the same parsing paths as the real file.
"""
from __future__ import annotations

import argparse
import json
import os
import random

GSM8K_TEST_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM8K_HF_URL = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"

_NAMES = ["Janet", "Tom", "Maria", "Ken", "Aisha", "Leo", "Priya", "Sam"]
_ITEMS = [("apples", "basket"), ("eggs", "carton"), ("pencils", "box"), ("cookies", "tray"), ("books", "shelf")]


def synth_problem(rng: random.Random) -> dict:
    """One GSM8K-format problem: question, worked answer with annotations, '#### N'."""
    n, (thing, holder) = rng.choice(_NAMES), rng.choice(_ITEMS)
    kind = rng.randrange(3)
    if kind == 0:
        b, c = rng.randint(1, 9), rng.randint(1, 9)
        a = rng.randint(b + c, b + c + 35)                     # never more given away than held
        ans = a - b - c
        q = (f"{n} has {a} {thing} in a {holder}. {n} gives {b} to a friend and uses {c} for lunch. "
             f"How many {thing} are left in the {holder}?")
        w = f"{n} has {a} - {b} - {c} = <<{a}-{b}-{c}={ans}>>{ans} {thing} left.\n#### {ans}"
    elif kind == 1:
        per, k, price = rng.randint(2, 12), rng.randint(3, 30), rng.randint(2, 9)
        tot = per * k
        ans = tot * price
        q = (f"Each {holder} holds {per} {thing}. {n} fills {k} of them and sells every one of the {thing} "
             f"for ${price}. How much money does {n} make?")
        w = (f"{n} has {per} * {k} = <<{per}*{k}={tot}>>{tot} {thing}.\n"
             f"{n} makes {tot} * {price} = $<<{tot}*{price}={ans}>>{ans}.\n#### {ans:,}")    # thousands separator
    else:
        x, y = rng.randint(100, 900), rng.randint(2, 6)
        ans = x * y
        q = f"A factory packs {x} {thing} every hour for {y} hours. How many {thing} does it pack in total?"
        w = f"It packs {x} * {y} = <<{x}*{y}={ans}>>{ans} {thing}.\n#### {ans:,}"
    return dict(question=q, answer=w)


def write_synthetic(out_dir: str, n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "gsm8k_test.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n):
            f.write(json.dumps(synth_problem(rng)) + "\n")
    return path


def load_gsm8k(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-fetch", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--dir", default="data_eval")
    args = ap.parse_args()
    if args.print_fetch:
        print(f"mkdir -p {args.dir}")
        print(f"curl -L -o {args.dir}/gsm8k_test.jsonl {GSM8K_TEST_URL}")
        print(f"# alternative (parquet, same problems): curl -L -o {args.dir}/gsm8k_test.parquet {GSM8K_HF_URL}")
    elif args.synthetic:
        p = write_synthetic(args.dir, args.synthetic)
        print(f"wrote {args.synthetic} synthetic GSM8K-format problems -> {p}")
    else:
        ap.print_help()
