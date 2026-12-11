# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `models.yml` signs a SLSA build-provenance attestation (`actions/attest`)
  for every zoo asset before uploading it; check a download with
  `gh attestation verify <file> --repo yves-vogl/llm-ecosphere`. Applies
  from the next release on.

## [0.3.0] — 2026-12-11

Lab exercises 2–9, plus the fixes from the 2026-12 repository review
(#103): an honest held-out evaluation, input validation in the CLIs, a
hardened CI and release pipeline, and docs re-measured with the corrected
evaluation.

### Added

- A `--dedup-mirror` flag on `minillm.dataset` (exercise 2): keeps one game
  of each A↔C mirror pair (`dedup_mirror_games` in `minillm/dataset.py`).
  Lab report: [mirror-dedup](docs/mirror-dedup.md).
- Ablations (exercise 3): 1 layer, 1 head and no position embeddings,
  trained and measured against the reference checkpoint. Lab report:
  [ablations](docs/ablations.md).
- An opt-in KV cache, `GPT.generate(use_cache=True)` (exercise 5); off by
  default, greedy output identical with and without it. Lab report:
  [kv-cache](docs/kv-cache.md).
- `minillm.plot_loss` (exercise 6): renders a run's `log.csv` as a
  deterministic SVG. matplotlib stays out of `requirements.txt` on purpose;
  the script exits with an install hint if it is missing. Lab report:
  [loss-curves](docs/loss-curves.md).
- `minillm.baseline_lookup` (exercise 7): a no-learning lookup-table
  baseline that runs through the regular eval stack. Lab report:
  [lookup-baseline](docs/lookup-baseline.md).
- Attention-head taxonomy (exercise 8): all 16 heads catalogued. Lab report:
  [attention-taxonomy](docs/attention-taxonomy.md).
- N-agnostic world plumbing and sampled corpora (exercise 9): `game.py`
  derives its winning lines from `_win_segments(n, win)`, and `solver.py`
  gains `sample_random_games` / `sample_expert_games` behind
  `minillm.dataset --sample N --sample-seed S`. Lab report:
  [4x4-connect3](docs/4x4-connect3.md).

### Changed

- `minillm.evaluate` and `minillm.baseline_lookup` drop the games a
  finetuned checkpoint trained on from the held-out set (26 of 131 for the
  default expert finetune). Results gain `games` and
  `excluded_finetune_train_games`. Every reference number in the README and
  docs is re-measured with this evaluation. (#106, #107)
- Pretrain checkpoints record no finetune objective (`objective: None`).
  (#106)
- `minillm/rl.py` uses `utils.legal_move_logprobs_grad`, the single
  gradient-attached implementation that `utils.legal_move_logprobs` wraps
  in `torch.no_grad()`, instead of its own copy. (#108)
- CI installs from `requirements.txt` (torch from the CPU index), runs on
  pushes to `main` and on pull requests, and adds non-required jobs for
  Python 3.14 and ruff. Coverage is measured over every module except
  `play`, `inspect_attention` and `plot_loss`. (#105, #108)
- `models.yml` validates the release tag, checks out that tag explicitly
  and stops unless it equals `v` + `minillm.__version__`. (#105)

### Fixed

- `train.full_split_loss` skips chunks without targets instead of returning
  NaN, and raises `ValueError` for a split with no targets. (#106)
- `evaluate.model_move_strict` samples on the CPU, so `--temperature > 0`
  works with `--device mps|cuda`. (#106)
- CLI counts and learning rates must be positive and are checked when
  parsing; `--steps 0` and `--lr 0` no longer fall back to the defaults, and
  `--eval-interval 0` no longer divides by zero. (#106)
- The arena's human input uses the board size `N` instead of a hard-coded
  column height of 3. `arena.play_match` and `Tokenizer.load` raise
  `ValueError` instead of using `assert`. (#106)
- `minillm.__version__` matches the latest CHANGELOG release; a test keeps
  the two in step. (#105)

### Security

- Re-resolved the hash-pinned CI toolchains (`requirements/docs.txt`,
  `requirements/sast.txt`), picking up patched certifi, urllib3, pyjwt and
  opentelemetry-api. mcp and wcmatch stay on flagged versions because
  semgrep pins them. (#104)
- `models.yml` and the coverage-badge job pass values through environment
  variables instead of interpolating them into shell scripts. (#105)

### Removed

- The generated `data-mirror/` corpus is no longer tracked. Rebuild it with
  `python -m minillm.dataset --out data-mirror --dedup-mirror`; git ignores
  it. (#105)

## [0.2.0] — 2026-07-14

Lab experiments, round one: a reinforcement-learning stage, a temperature
sweep, and a multi-seed robustness rerun — each measured and verified against
the exact solver.

### Added

- **The RL gambler** (`minillm.rl`): a REINFORCE self-play gambler that
  maximises wins directly against a random opponent — the strongest player
  in the lab when constrained to legal moves, and a measured demonstration
  of the "alignment tax" (optimizing purely for wins collapses free-running
  legality). Lab report in `docs/rl-gambler.md`.
- Scenario Makefile aliases `model-base`, `model-expert`,
  `model-rl-gambler`, and `zoo` (the local model-zoo matrix).
- A `--temperature` flag on `minillm.evaluate` (exercise 4): the strength
  matches can now sample the model's move instead of taking the argmax, so
  playing strength can be measured across a temperature sweep. Temperature 0
  is the exact previous behaviour.
- **Two lab reports for the round-one experiments.** `docs/temperature-sweep.md`
  (exercise 4) shows the move-level and char-level checkpoints respond to
  temperature in mirror image — each greedy policy sits at an opposite
  extreme of the sharp-vs-solid frontier, and temperature nudges both toward
  the middle. A new multi-seed section in `docs/09-char-tokenizer-lab.md`
  reruns the char-vs-move claim across three training seeds and revises the
  single-seed conclusion: the char "wall" is a stable 95% draw rate versus
  the solver on every seed, the move model's draw rate is a high-variance
  checkpoint lottery (61–100%), and the two are statistically tied as
  attackers — the distinguishing axis is consistency, not sharpness.

## [0.1.0] — 2026-07-14

First public release.

### Added

- **The lab.** Drop-Tac-Toe game engine with an exact negamax solver
  (1,310 enumerable games, solver-proven draw), a from-scratch
  ~0.8M-parameter GPT, pretraining plus SFT-style finetuning with
  opponent-move loss masking, a behavioural evaluation suite, interactive
  play, and attention inspection.
- **Two interchangeable tokenizers**: move-level (15 tokens) and
  character-level (13 tokens), selectable via `--tokenizer`; checkpoints
  record their tokenizer.
- **Training scenarios** beyond the base model: the minimax *expert*
  (finetune) and the *gambler* (`--objective gambler`, winner-imitation
  SFT — aggressive and exploitable).
- **The arena** (`minillm.arena`): pit any checkpoint against a human, a
  random player, the perfect solver, or another checkpoint.
- **Model zoo CI** (`models.yml`): trains the full
  {base, expert, gambler} × {move, char} matrix and attaches each model
  plus its `eval.json` to the release.
- **Documentation**: a guided tour (`docs/00`–`docs/10`) plus an on-ramp
  (use a model, the models in detail, a hands-on tutorial), deep dives
  (model anatomy, the mathematics, interpretability lenses including
  Anthropic's 2026 J-space, a frontier outlook), lab reports (character
  tokenizer, RL gambler), a glossary, learning paths, and a motivation
  essay — published via MkDocs Material (with MathJax) to GitHub Pages.
- **Repository infrastructure**: CI (pytest + 85% coverage gate + corpus
  smoke test + no-AI-attribution and SHA-pin gates + a self-hosted coverage
  badge), Semgrep SAST, gitleaks secret scan, commit-message lint,
  OpenSSF Scorecard, Dependabot, and a Pages deploy — all with SHA-pinned
  actions, plus branch protection on `main`.
