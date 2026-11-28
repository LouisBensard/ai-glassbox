"""app — M10's cited question-answering system over CPSC recall records.

Run every module from the repository root as `python -m app.<module>`. Chapter
steps are named in each module's docstring; WALKTHROUGH.M10.md maps files to steps.

Stage 0   data.py, explore.py        the records, fetched (or synthesised) and explored     step 7
Stage 1   corpus.py, chunk.py        rendering, ledger, provenance; two chunkers            steps 7, 8, 41
Stage 2   items.py, validate.py      the program-keyed item set and its audit               step 26
Stage 3   lexical.py                 keyword index and BM25                                 steps 9, 15
Stage 4   dense.py                   encoder, vector matrix, contrastive loss, exact search  steps 10-12, 16
Stage 5   fuse.py, rerank.py         reciprocal rank fusion; the cross-encoder              steps 13, 18, 19
Stage 6   context.py, generate.py,   cut-off and abstention, assembly; the generator;       steps 20-23
          check.py                   the answer check
Stage 7   run.py, score.py,          the whole stack on every item; three scores,           steps 24, 25, 37
          report.py                  the two-by-two, latency and cost
Stage 8   ablate.py                  one change at a time, paired, Holm; the k sweep            steps 27, 36, 42
Stage 9   position.py                the truth record at positions 1, 3, 5                      step 29
Stage 10  route.py, alternatives.py, counting route; closed book; the agent over MCP          steps 1, 5, 6, 28
          mcp_recalls.py
Stage 11  finetune.py (+ alternatives.finetuned)  adapter, memory, pairs, training, four cells  steps 30-33
toy.py          the chapter's six invented records and its toy questions (test fixtures)
smoke_models.py offline random-weight stand-in models for the smoke path (infrastructure)
"""
