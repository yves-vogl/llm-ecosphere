# llm-ecosphere

> A closed world, small enough to explain an LLM ecosystem completely.

[![CI](https://github.com/yves-vogl/llm-ecosphere/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yves-vogl/llm-ecosphere/actions/workflows/ci.yml)
[![Docs](https://github.com/yves-vogl/llm-ecosphere/actions/workflows/docs.yml/badge.svg?branch=main)](https://yves-vogl.github.io/llm-ecosphere/)
[![Coverage](https://raw.githubusercontent.com/yves-vogl/llm-ecosphere/coverage-badge/coverage.svg)](https://github.com/yves-vogl/llm-ecosphere/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/yves-vogl/llm-ecosphere/badge)](https://securityscorecards.dev/viewer/?uri=github.com/yves-vogl/llm-ecosphere)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch, CPU-only](https://img.shields.io/badge/PyTorch-CPU--only-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GitHub Sponsors](https://img.shields.io/github/sponsors/yves-vogl?logo=githubsponsors&logoColor=white&label=Sponsors&color=ea4aaa)](https://github.com/sponsors/yves-vogl)

Build, train, run and *understand* a language model from scratch, in Python.

The model is a real GPT — the same decoder-only Transformer architecture as
GPT-2/3, Llama or Claude, shrunk to ~0.8M parameters — and its entire world
is **Drop-Tac-Toe**: Tic-Tac-Toe on a 3x3 board with Connect-Four gravity.
It learns the game purely from text transcripts of moves, the way a real LLM
learns language purely from text. Because the game is exactly solvable, every
question about the model has a ground-truth answer: we can *measure* what it
learned instead of guessing.

## The game

Columns are `A B C` (x-axis), rows `1 2 3` (y-axis, bottom to top). A move
drops a piece into a column; it lands on the lowest free cell and is written
as that cell: `A1` is bottom-left, `C3` top-right. Pieces never float — `C3`
is only legal once `C1` and `C2` are occupied. `X` moves first; three in a
row (horizontal, vertical, diagonal) wins.

The included solver proves: **with perfect play the game is a draw**. There
are exactly **1,310 possible complete games** across **694 reachable
positions** — a closed world, small enough to enumerate completely.

## The idea: the whole LLM pipeline, scaled down

```mermaid
flowchart LR
    D["<b>Data</b><br/>enumerate all<br/>1,310 games"] --> T["<b>Tokenize</b><br/>moves → ids"]
    T --> P["<b>Pretrain</b><br/>all games →<br/>learns the rules"]
    P --> F["<b>Finetune</b><br/>expert games →<br/>learns to win"]
    F --> E["<b>Evaluate</b><br/>vs random +<br/>vs perfect solver"]
    F --> Y["<b>Play</b><br/>against it,<br/>interactively"]
```

| This repo                                       | Real LLM pipeline                  |
| ----------------------------------------------- | ---------------------------------- |
| Enumerate all 1,310 games                       | Scrape a web-scale text corpus     |
| 15-token move-level vocabulary                  | BPE tokenizer, ~100k tokens        |
| Pretrain on *all* games → learns the rules      | Pretraining → learns grammar/facts |
| Finetune on solver-optimal games, opponent moves masked from the loss | SFT — imitate the assistant, mask the user turns |
| Temperature / top-k sampling, legality masking  | Decoding strategies, guardrails    |
| Legality, refereeing, win-rate metrics          | Evals and benchmarks               |
| `inspect_attention.py`                          | Interpretability research          |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (or any Python 3.12 — see below).
Everything runs on plain CPU.

```bash
make setup      # create .venv and install torch + pytest
make test       # run the unit test suite
make data       # enumerate every game        (seconds)
make pretrain   # learn the rules             (a few minutes on a laptop CPU)
make finetune   # learn to play well          (a few minutes on a laptop CPU)
make eval       # measure what it learned     (seconds to a minute or two)
make play       # play against it!
```

Named scenarios (`pretrain`/`finetune` aliases plus the gambler variant),
and the local model zoo:

```bash
make model-base       # == pretrain
make model-expert     # == finetune (minimax imitation)
make model-gambler    # finetune, winner-imitation variant
make model-rl-gambler # REINFORCE self-play — strongest vs random (see docs/rl-gambler.md)
make zoo              # full {base,expert,gambler} x {move,char} matrix locally
make arena            # pit any model against a human, random, solver, or another model
```

Without uv:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Results

Measured with `python -m minillm.evaluate` (see `runs/eval_pretrain.json`
and `runs/eval.json`). The numbers below come from the default recipe
(`make pretrain`, `make finetune`, default seeds) on torch 2.15, macOS arm64.
The finetuned teacher-forced row uses the 105 held-out games left after
excluding the 26 the finetuning stage trained on (861 positions; pretrained:
131 games, 1,062 positions). Training is seeded but not bit-reproducible across
platforms and torch versions, so expect your numbers to differ somewhat. For
example, the model zoo that CI trained for v0.2.0 reaches 76.5% draws against
the solver, where this table shows 56.0%. Which differences are noise and
which are real is worked out in the
[multi-seed section](docs/09-char-tokenizer-lab.md#multi-seed-which-of-these-numbers-survive-a-reseed):

| Metric                                   | after pretraining | after finetuning |
| ---------------------------------------- | ----------------: | ---------------: |
| Top-choice is a legal move (held-out)    |            100.0% |            99.8% |
| Free-running legality (first try)        |             99.6% |            99.3% |
| Predicts the correct result token        |             99.2% |           100.0% |
| vs random player, win / draw / loss      |  45.0 / 16.5 / 38.5% | 79.2 / 13.8 / 7.0% |
| vs perfect solver, win / draw / loss     |     0 / 8.5 / 91.5%  |  0 / 56.0 / 44.0% |
| Chooses a solver-optimal move            |             71.7% |            86.0% |

The story these numbers tell is the story of modern LLMs: **pretraining
teaches form** (the model plays 100% legally but only imitates the *average*
game — near coin-flip vs a random opponent), **finetuning teaches intent**
(79% wins vs random; 56% draws against the perfect solver, and a draw is the
theoretical ceiling). Even the tiny legality dip after finetuning mirrors the
real-world "alignment tax".

## Playing

```bash
make play                              # you are X, model is finetuned
.venv/bin/python -m minillm.play --human O          # model opens
.venv/bin/python -m minillm.play --raw --show-probs # watch it think, mistakes allowed
.venv/bin/python -m minillm.play --ckpt runs/pretrain/model.pt  # play the rule-learner
```

In-game: `A`/`B`/`C` drops a piece, `p` shows the model's probability
distribution, `u` undoes, `q` quits. The model never sees the board — only
the move sequence, exactly as during training.

## Looking inside

```bash
make sample      # model dreams up full games; each is replayed and verified
make attention   # attention matrices per layer/head for a game prefix
```

## Repo map

The Python package keeps the short import name `minillm`.

```
minillm/
  game.py        the rules ("physics" of the toy world)  — no ML
  solver.py      exact negamax solver: ground truth + data generator
  tokenizer.py   move-level (15 tokens) + char-level (13 tokens) vocabularies
  dataset.py     corpus enumeration, splits, tensors, SFT loss masking
  config.py      ModelConfig dataclass
  model.py       the GPT, from scratch, heavily commented
  train.py       pretrain + finetune loops (AdamW, warmup+cosine, ...)
  sample.py      free-running generation + transcript verification
  evaluate.py    behavioural metrics
  play.py        interactive play
  arena.py       one harness: model vs human / random / solver / another model
  rl.py          REINFORCE self-play "RL gambler" (exercise 10)
  baseline_lookup.py  no-learning lookup-table baseline (exercise 7)
  plot_loss.py   train/val loss curves from log.csv as SVG (exercise 6; needs matplotlib)
  inspect_attention.py  print attention heads
  utils.py       device, seeding, checkpoint loading
tests/           the test suite: rules, solver, tokenizers, masking, causality, arena
docs/            the guided tour (start at docs/00-overview.md)
data/, runs/     generated artifacts (gitignored, reproducible)
.github/         CI, SAST, secret scan, commit lint, Pages deploy, Dependabot
requirements/    hash-pinned lockfiles for the CI toolchain
mkdocs.yml       documentation site config (published to GitHub Pages)
```

## Documentation

**→ Rendered site: <https://yves-vogl.github.io/llm-ecosphere/>**

Read in order — each chapter explains one pipeline stage against this
codebase, with "In a real LLM" asides connecting it to production scale:

1. [Overview](docs/00-overview.md)
2. [The game and its exact solver](docs/01-the-game.md)
3. [From games to a training corpus](docs/02-data.md)
4. [Tokenization](docs/03-tokenization.md)
5. [The Transformer, spelled out](docs/04-model.md)
6. [Training: pretraining and finetuning](docs/05-training.md)
7. [Inference: sampling and playing](docs/06-inference.md)
8. [Evaluation: what did it learn?](docs/07-evaluation.md)
9. [Exercises: make it yours](docs/08-exercises.md)
10. [Lab report: the character-level tokenizer](docs/09-char-tokenizer-lab.md) — exercise 1, solved and measured (spoilers!)
11. [Why GPUs? The hardware under the pipeline](docs/10-gpu-cuda.md)
12. [Lab report: the RL gambler](docs/rl-gambler.md) — exercise 10 (REINFORCE self-play), and a measured "alignment tax"
13. [Lab report: the temperature sweep](docs/temperature-sweep.md) — exercise 4: the two checkpoints respond to temperature in mirror image
14. [Multi-seed reruns](docs/09-char-tokenizer-lab.md#multi-seed-which-of-these-numbers-survive-a-reseed) — the char-vs-move strength claim, re-evaluated across three training seeds
15. [Lab report: the mirror dedup](docs/mirror-dedup.md) — exercise 2: pretrain on half the corpus, deduplicated across the A↔C symmetry
16. [Lab report: the ablations](docs/ablations.md) — exercise 3: depth and head count are not load-bearing; position embeddings are, exactly where order matters
17. [Lab report: the KV cache](docs/kv-cache.md) — exercise 5: opt-in O(T) generation, token-for-token identical to the naive loop
18. [Lab report: the loss curves](docs/loss-curves.md) — exercise 6: the overfitting drama a single "best val loss" number hides, plotted
19. [Lab report: the lookup-table baseline](docs/lookup-baseline.md) — exercise 7: would a hash map have done just as well? (on strength: almost — and where it provably cannot)
20. [Lab report: the attention-head taxonomy](docs/attention-taxonomy.md) — exercise 8: all 16 heads catalogued; the docstring's three species exist, organized by layer
21. [Lab report: 4×4 Connect-3](docs/4x4-connect3.md) — exercise 9: the world outgrows enumeration, the draw disappears, and eval numbers change their meaning

Use it: [get a model and play it](docs/use-a-model.md) ·
[the models in detail](docs/the-models.md) ·
[change the training and watch the effect](docs/hands-on.md).

For teaching: [learning paths + a 3-hour workshop script](docs/learning-paths.md),
and a [glossary](docs/glossary.md) that grounds every LLM term in this repo's code.

Deep dives: [why this exists](docs/motivation.md) ·
[anatomy of the model](docs/anatomy.md) ·
[the mathematics](docs/deep-dive-math.md) ·
[looking inside — the Logit Lens, the Jacobian Lens and J-space](docs/deep-dive-lenses.md) ·
[outlook to frontier models](docs/outlook.md).

## Contributing

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). PRs go
against `main`, commits follow Conventional Commits and are GPG-signed.
Security findings go through [SECURITY.md](SECURITY.md), not public issues.

## License

[MIT](LICENSE) — Copyright (c) 2026 Yves Vogl.
