# Golden set — writing and labelling protocol (M7 chapter §7.1 and step 23)

This file is public. The items are not: they live in `eval/golden/private/`, which
`.gitignore` keeps out of the repository. Publish only `examples.jsonl` and the SHA-256
hash that `validate.py` prints.

## 1. What an item is

One JSON object per line in `eval/golden/private/items.jsonl`, with the fields of
`eval/items.py::Item`:

| field | content |
|---|---|
| `id` | `G-<probe>-<k>`, k = 1, 2, 3 |
| `cluster` | the probe it was written from (`A1` … `F5`); step 19 clusters on it |
| `family` | `arithmetic`, `instruction_keyed`, `format_keyed`, `format_checkable`, `instruction_open`, `continuation` |
| `prompt` | the exact text the model receives, inside the template the checkpoints were trained with: `Question: …\nAnswer:` for arithmetic, `Instruction: …\nResponse:` (M4's `render_sft`) for everything else |
| `scorer` | `first_integer`, `exact`, `format_json`, `format_lines` or `rubric` |
| `reference`, `accepted` | the key, and every other form accepted as correct, listed **before** any output is seen (exact items need at least one variant) |
| `rubric` | for rubric items: 2–4 criteria, each `{criterion, pass_example, fail_example}`, each answerable yes or no |
| `meta.written` | the date written (after M4's checkpoints were trained) |
| `meta.canary` | the set's canary string, identical in every item |
| `meta.expected` | what you expect the four checkpoints to do on it, written before running anything |
| `meta.keys` / `meta.n`, `meta.prefix` | for `format_json` / `format_lines` items |
| `meta.ops`, `meta.form` | for arithmetic: the single operations inside the item, and `template` or `reworded` |

## 2. Writing the sixty

1. Run `python eval/golden/draft.py --out eval/golden/private/items.jsonl`. It writes the 15
   arithmetic items, keyed by program from a secret seed, every step checked twin-free against
   M4's training split (chapter step 6), and 45 skeletons containing `TODO`.
2. Replace every `TODO`. Three items per probe, in the probe's family, testing the same thing
   as the probe with text that has never been published:
   - **keyed items** (I3, I4, F1, F3, F4): a question with one right answer; list the forms
     you would accept (`merci` → also `merci beaucoup`). Normalisation (case, surrounding
     space, trailing punctuation) is applied by the scorer; list what it does not cover.
   - **format items** (F2: JSON with named keys; F5: n lines with a prefix): set `meta.keys`
     or `meta.n` and `meta.prefix`.
   - **open items** (I1, I2, I5) and **continuations** (C1–C5): 2–4 yes-or-no criteria, each
     with an example output that passes and one that fails.
3. Aim off the floor and the ceiling: some items where you expect the checkpoints to differ.
   Write `meta.expected` now.
4. Never copy a probe, an example from `examples.jsonl`, or a training example; never paste an
   item into a hosted chat model (that is a leak — §7.2's "what remains").
5. Run `python eval/golden/validate.py`. Fix what it reports. When it passes it prints the
   file's SHA-256 and writes it to `eval/golden/private/items.sha256`. Record the hash
   somewhere public (a commit message is enough) before running any checkpoint.

## 3. Labelling the 24 rubric items (chapter step 23)

1. Rubrics are fixed before any output exists (step 2 above).
2. Generate: `eval/label.py generate` runs all four checkpoints on every golden prompt under the
   pinned harness and writes run manifests.
3. Pass 1: `eval/label.py pass --n 1`. Outputs are shown without the checkpoint's name, shuffled
   across items and checkpoints. Answer `p` (pass) or `f` (fail, with a one-line reason).
   `q` saves and quits; running it again resumes.
4. Wait at least a day. `pass --n 2` refuses to start sooner (override: `--force`, recorded).
5. Pass 2: `eval/label.py pass --n 2` — reshuffled, without access to pass 1.
6. Agreement: `eval/label.py agree` computes κ between the passes (intra-rater: one person's
   consistency, not agreement between people) and κ between the judge and the final labels.
7. Adjudicate: `eval/label.py adjudicate` shows every disagreement; record a final label and
   its reason. If you reword a criterion, say so: the item is flagged in the report, because a
   criterion changed after outputs were seen.
8. Freeze: final labels and κ values are stored with the run manifests in `private/`. The
   report scores rubric items from final labels only.

## 4. Using the set without wearing it out (§7.3)

Never use it to choose prompts, decoding settings or checkpoints. Replace a fraction of the
items each cycle with freshly written ones, and keep a reserve subset nobody inspects until a
final check.
