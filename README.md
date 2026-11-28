# AI Glassbox — learning the field by building it

In 2026, AI is in everything I use and everything I build. Most of it is a black box
to most of the people relying on it. AI Glassbox is my attempt to open it up: to teach
myself the whole field in 2026 by building it, not just reading about it.

So I designed a course to take the whole technology apart: build a language model
from scratch at a small scale, carry it through every stage a frontier model goes
through, and learn the ecosystem around it. Small enough to run on a laptop and one
rented GPU, so nothing stays abstract. Every mechanism in it is the same one the
largest models use; what separates them is scale. This repo holds all of it: the
code, the study chapters, and the results.

## Course map

```mermaid
flowchart TB
    subgraph F["1 · Foundations"]
        direction LR
        M0["M0<br>The Landscape"] --> M1["M1<br>How We Got Here"]
    end
    subgraph B1["2 · Build the model"]
        direction LR
        M2["M2<br>Transformer Internals"] --> M3["M3<br>Pretraining"] --> M4["M4<br>Post-Training"] --> M5["M5<br>Inference Serving"]
    end
    subgraph B2["3 · Reason, evaluate, act"]
        direction LR
        M6["M6<br>Reasoning"] --> M7["M7<br>Evaluation"] --> M8["M8<br>Agents"] --> M9["M9<br>Safety and Security"]
    end
    subgraph E1["4 · Build beyond it"]
        direction LR
        M10["M10<br>Applied Systems"] --> M11["M11<br>Beyond LLMs"]
    end
    subgraph E2["5 · The industry"]
        direction LR
        M12["M12<br>Compute and Economics"] --> M13["M13<br>Labs and Ecosystem"] --> M14["M14<br>Startups"]
    end
    subgraph E3["6 · Society and the future"]
        direction LR
        M15["M15<br>Society and Policy"] --> M16["M16<br>AGI and ASI"] --> M17["M17<br>Horizons"]
    end
    S(["Depth spike: one public result"])

    F --> B1 --> B2 --> E1 --> E2 --> E3 --> S

    classDef done fill:#2da44e,stroke:#1a7f37,color:#ffffff
    classDef wip fill:#d4a72c,stroke:#9a6700,color:#1f2328
    classDef written fill:#eaeef2,stroke:#8c959f,color:#1f2328
    classDef spike fill:#8250df,stroke:#6639ba,color:#ffffff
    class M0,M1,M2 done
    class M3 wip
    class M4,M5,M6,M7,M8,M9,M10,M11,M12,M13,M14,M15,M16,M17 written
    class S spike
```

Green: done · Amber: in progress · Grey: written, not yet worked through. Modules M2–M9 extend one codebase, `minigpt`.

The course runs as 18 modules. The core of it:

- **The model, from scratch (M2):** tokeniser, transformer, and the full training
  loop, forward and backward, written without framework shortcuts.
- **Pretraining (M3):** four models trained at four sizes, and a scaling law fitted
  from them that predicts a fifth model's loss before it is trained.
- **Post-training (M4):** the same model taught to follow instructions, then tuned on
  human preferences, then trained with reinforcement learning against an answer
  checker.
- **Serving (M5):** a working server for the model, with its speed predicted from the
  hardware's limits and then measured.
- **Reasoning (M6):** when a small model asked many times beats a large model asked
  once, measured on my own model.
- **Evaluation (M7):** how to tell whether a claim about AI is real, including my own.
- **Agents and security (M8–M9):** an agent harness built without a framework, then
  attacked and defended.
- **The ecosystem (M10–M17):** building real applications, AI beyond language models,
  the economics of compute and datacenters, the labs, startups, policy, and where it
  all goes next.

The goal is to understand how AI works from the inside, not from headlines: to be able
to derive any cost, explain any design choice, and judge any claim.

## What's in this repo

One folder per module, named `M<number>-<Topic>`. M0 and M1 are reading only and have
no folder.

- **M2–M5:** the `minigpt` code sits at the folder root. `README.md` is the lab guide,
  `WALKTHROUGH.md` maps each function to the concept it implements, `tests/` holds the
  unit tests, and `run_smoke.sh` runs every stage at a tiny size.
- **M6–M12:** the study chapter is in `chapter/` (M8 keeps it at the folder root) and
  the lab is in `code/`, with its own guide, walkthrough, tests and smoke script.
- **M13–M17:** one chapter each, as a Markdown file. M13 also holds
  `ai-2026-errata.md`, the corrections log for earlier chapters, and M17 holds
  `M17-forecast-tracker.xlsx`.

Datasets, checkpoints, run outputs and secrets are not in the repo; each lab guide
has the commands that rebuild the data and outputs. The exception is the M3 results in
`M3-Pretraining/runs_fw/` (the run CSVs, `prediction.json` and `scaling.png`).

---

## How this was made

I designed the curriculum, and worked through every module with an AI assistant
(Claude). The assistant wrote most of the code and drafted the study material. I ran
every stage, trained every model, read and tested every component, and wrote my own
notes. Each module's code ships with a `WALKTHROUGH.md` that maps every function to
the concept it implements, because the point is understanding the code, not just
having it.


## The build: one model, eight modules

Modules M2 to M9 extend one codebase, `minigpt`. Each module starts from the previous
module's code, adds one layer of the real pipeline, and hands it on.

This is what makes the numbers mean something. The scaling law in M3 is fitted from
training runs I executed. The throughput model in M5 predicts the speed of a model
whose parameter count I derived in M2. The accuracy curve in M6 is measured on a model
I post-trained in M4.

| Module | What it adds |
|---|---|
| **M2** | The model from scratch: tokeniser, decoder-only transformer, key-value cache, sampler, training loop, and a script that computes the model's own parameter count and compute cost |
| **M3** | Training at four model sizes on a real web corpus; a scaling law fitted to those runs, then tested by predicting a fifth, larger run before training it; a fixed set of 20 test prompts reused in every later module |
| **M4** | Post-training on the M3 model: instruction tuning, then preference optimisation, then reinforcement learning against an automatic answer checker |
| **M5** | A server for the model: batching many requests at once, memory paging for the cache, speculative decoding, and a model of the hardware that predicts measured throughput |
| **M6** | Reasoning by sampling: many answers per question, a checker that picks correct ones, and the measured trade-off between a small model asked many times and a large model asked once |
| **M7** | An evaluation suite: 60 hand-labelled test cases, checks for test data leaking into training data, and calibration of a model used as a judge |
| **M8** | An agent harness under 500 lines with no agent framework: a tool-calling loop, measured over repeated trials |
| **M9** | Security controls on the agent, with a before-and-after test against a prompt-injection attack |

**One honest break, at M8.** A model this small cannot drive a tool-calling agent.
It can't follow a tool's input format, produce a valid call, or recover from a bad
result. So the agent harness is tested against a hosted frontier model, through an
interface my own model also satisfies. Running the harness on my own model is one of
the exercises, and its failure shows what post-training for tool use actually buys.

**Scale, stated plainly.** The end result is a model of roughly 100–200 million
parameters. It writes simple coherent English, does two-step arithmetic with a
checker's help, and follows a short instruction. It is not useful as a product, and
isn't meant to be. Every mechanism in it is the same mechanism frontier models use;
what separates the two is about four orders of magnitude more compute.

**Where it runs.** Everything runs on a MacBook Pro (M4 Pro, 18 GB) except the larger
training runs, which use a rented NVIDIA GPU. Each lab guide says which machine every
stage needs.

---

## All 18 modules

**Build** marks the modules that add to the code. **Depth** is the deepest level of
technical detail the module reaches, from 1 (named and placed) to 5 (derived and
implemented). **Status:** ✅ done, 🔄 in progress, 📝 chapter and code written but not
yet worked through.

| # | Module | What it covers | Depth | Build | Status |
|---|---|---|---|---|---|
| M0 | The Landscape | Every part of the field named and placed one level deep, so any paper, product, or headline can be located on a map | 2 | — | ✅ Done |
| M1 | How We Got Here | The history from the 1950s to now, and the recurring forces behind every breakthrough | 2 | — | ✅ Done |
| M2 | [Transformer Internals](M2-Transformer-Internals/) | A working language model, tokeniser, and sampler built from scratch, plus the closed-form parameter and compute counts every later module uses | 5 | ✔ | ✅ Done |
| M3 | [Pretraining](M3-Pretraining/) | What a base model costs and why: data pipelines, scaling laws, training across many GPUs, keeping a run alive, extending context length | 5 | ✔ | 🔄 In progress |
| M4 | [Post-Training](M4-Post-train/) | Where most capability gains since 2023 came from: instruction tuning, preference optimisation, reinforcement learning with checkable rewards, training for tool use | 5 | ✔ | 📝 Written |
| M5 | [Inference Serving](M5-Inference-Serving/) | Why a model is expensive to run, turned into arithmetic: memory limits, batching, speculative decoding, quantisation, cost per million tokens | 5 | ✔ | 📝 Written |
| M6 | [Reasoning & Test-Time Compute](M6-Reasoning-Test-Time-Compute/) | Spending compute when answering rather than when training, and when a small model sampled many times beats a large one sampled once | 5 | ✔ | 📝 Written |
| M7 | [Evaluation](M7-Evaluation/) | How to tell whether a capability claim is real, including my own: what a benchmark score is made of, test leakage, confidence intervals | 4 | ✔ | 📝 Written |
| M8 | [Agents](M8-Agents/) | What actually works versus what only demos; why errors compound over many steps; a harness built and measured | 4 | ✔ | 📝 Written |
| M9 | [Safety, Alignment & Security](M9-Safety-Alignment-Security/) | What is known about model internals, the documented incident record, and the security controls agents need, built and tested | 2–4 | ✔ | 📝 Written |
| M10 | [Applied Systems](M10-Applied-Systems/) | Choosing between prompting, retrieval, fine-tuning, and agents, then building one complete application from bought components | 3 | Separate app | 📝 Written |
| M11 | [Beyond LLMs](M11-Beyond-LLMs/) | Image and video generation (derived in full), vision-language models, speech, robotics, autonomous vehicles, AI for science | 2–4 | Optional | 📝 Written |
| M12 | [Compute, Datacenters & Economics](M12-Compute-Economics/) | Why compute and capital explain more of the field than any architecture choice; a cost model for a GPU-hour | 1 | Spreadsheet | 📝 Written |
| M13 | [Labs & the Ecosystem](M13-Labs-Ecosystem/) | Who builds what, how the labs differ technically, and how a frontier lab is organised | 1 | — | 📝 Written |
| M14 | [Startups & White Space](M14-Startups-White-Space/) | Where a new company could be built, derived from adoption data with an explicit filter | 1 | — | 📝 Written |
| M15 | [Society & Policy](M15-Society-Policy/) | Regulation, copyright, labour effects, and the human factors that change product design | 1 | — | 📝 Written |
| M16 | [AGI & ASI](M16-AGI-ASI/) | The competing definitions, what the evidence says, and what would change the picture | 2 | — | 📝 Written |
| M17 | [Horizons: 1, 5, 10 Years](M17-Horizons/) | Falsifiable forecasts with dates, thresholds, and indicators to track | 2 | — | 📝 Written |

**After M17 — the depth spike.** One module taken three times deeper than the course
requires, ending in a public result: a reproduced paper, a contribution to an open
project, or a published measurement.

---

## Results

*(Filled in as modules complete.)*

| Module | Result |
|---|---|
| M2 | |
| M3 | [Scaling law fitted from four runs; predicted vs. measured loss of the fifth run:](M3-Pretraining/) |
| … | |

---

## How each module works

1. **Study.** Each technical module explains its system as one process walked step by
   step: why each step exists, the math, what breaks without it, and one worked
   example carried through every step.
2. **Build.** The module's `code/README.md` is a lab guide: stages in order, each with
   exact commands, the expected output, and a pass/fail check.
3. **Check understanding.** Short directed questions per module, then writing the
   module up from memory.
