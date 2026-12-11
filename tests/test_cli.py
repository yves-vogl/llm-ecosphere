"""Smoke tests for the non-interactive CLI entry points.

Hermetic: one tiny pretrain checkpoint is trained into a pytest tmp_path
(a couple of steps), and every `main()` that needs a checkpoint runs
against it with minimal counts. Only the shape and the files written are
asserted, not playing strength.
"""

import json
import sys

import pytest
import torch

from minillm import arena, baseline_lookup, evaluate, rl, sample, train
from minillm.dataset import write_jsonl
from minillm.game import O, X
from minillm.solver import enumerate_all_games, enumerate_expert_games

TINY = ["--steps", "2", "--eval-interval", "1", "--n-layer", "1",
        "--n-head", "2", "--n-embd", "16", "--batch-size", "8"]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    data_dir = root / "data"
    data_dir.mkdir()
    write_jsonl(data_dir / "all_games.jsonl", enumerate_all_games())
    write_jsonl(data_dir / "expert_games.jsonl",
                enumerate_expert_games(X) + enumerate_expert_games(O))
    out_dir = root / "pre"
    argv = ["train", "--stage", "pretrain", "--data-dir", str(data_dir),
            "--out-dir", str(out_dir), *TINY]
    old_argv, sys.argv = sys.argv, argv
    try:
        train.main()
    finally:
        sys.argv = old_argv
    return data_dir, out_dir / "model.pt", root


def run(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


def test_sample_main_prints_a_verdict_per_game(workspace, monkeypatch, capsys):
    _, ckpt, _ = workspace
    run(monkeypatch, sample, "--ckpt", str(ckpt), "--num", "2", "--seed", "1")
    out = capsys.readouterr().out
    assert "game 1:" in out and "game 2:" in out
    assert "transcripts are fully legal" in out


def test_evaluate_main_writes_json_results(workspace, monkeypatch, capsys):
    data_dir, ckpt, root = workspace
    out_file = root / "eval" / "results.json"
    run(monkeypatch, evaluate, "--ckpt", str(ckpt), "--data-dir", str(data_dir),
        "--rollout-games", "2", "--games-vs-random", "2", "--games-vs-optimal", "2",
        "--agreement-rollouts", "2", "--temperature", "1.0", "--out", str(out_file))
    results = json.loads(out_file.read_text())
    assert results["stage"] == "pretrain"
    assert results["vs_random"]["games"] == 2
    assert "optimal-move rate" in capsys.readouterr().out


def test_baseline_lookup_main_writes_json_results(workspace, monkeypatch, capsys):
    data_dir, ckpt, root = workspace
    out_file = root / "baseline" / "results.json"
    run(monkeypatch, baseline_lookup, "--ckpt", str(ckpt), "--data-dir", str(data_dir),
        "--agreement-rollouts", "3", "--out", str(out_file))
    results = json.loads(out_file.read_text())
    assert results["table_prefixes"] > 0
    assert set(results["val_agreement_by_coverage"]) == {"seen", "unseen"}
    assert "lookup table" in capsys.readouterr().out


@pytest.mark.parametrize("opponent", ["random", "solver"])
def test_arena_main_plays_a_match(workspace, monkeypatch, capsys, opponent):
    _, ckpt, _ = workspace
    run(monkeypatch, arena, "--model", str(ckpt), "--vs", opponent, "--games", "2")
    assert "model:" in capsys.readouterr().out


def test_rl_main_saves_a_checkpoint(workspace, monkeypatch):
    _, ckpt, root = workspace
    out_dir = root / "rl"
    run(monkeypatch, rl, "--init-from", str(ckpt), "--iters", "1",
        "--games-per-iter", "2", "--out-dir", str(out_dir))
    saved = torch.load(out_dir / "model.pt", weights_only=True)
    assert saved["stage"] == "rl"
    assert saved["iters"] == 1


def test_rl_main_rejects_a_missing_checkpoint(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        run(monkeypatch, rl, "--init-from", str(tmp_path / "nope.pt"),
            "--out-dir", str(tmp_path / "out"))
