"""train.py: checkpoint metadata and the exact split loss."""

import math
import sys

import pytest
import torch

from minillm import train
from minillm.config import ModelConfig
from minillm.dataset import write_jsonl
from minillm.game import O, X
from minillm.model import GPT
from minillm.solver import enumerate_all_games, enumerate_expert_games

TINY = ["--steps", "2", "--eval-interval", "1", "--n-layer", "1",
        "--n-head", "2", "--n-embd", "16", "--batch-size", "8"]


def test_pretrain_records_no_objective_and_finetune_keeps_it(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_jsonl(data_dir / "all_games.jsonl", enumerate_all_games())
    write_jsonl(data_dir / "expert_games.jsonl",
                enumerate_expert_games(X) + enumerate_expert_games(O))
    pre_dir, ft_dir = tmp_path / "pre", tmp_path / "ft"

    monkeypatch.setattr(sys, "argv", ["train", "--stage", "pretrain",
                                      "--data-dir", str(data_dir),
                                      "--out-dir", str(pre_dir), *TINY])
    train.main()
    pre = torch.load(pre_dir / "model.pt", weights_only=True)
    assert pre["stage"] == "pretrain"
    assert pre["objective"] is None

    monkeypatch.setattr(sys, "argv", ["train", "--stage", "finetune",
                                      "--data-dir", str(data_dir),
                                      "--out-dir", str(ft_dir),
                                      "--init-from", str(pre_dir / "model.pt"),
                                      *TINY])
    train.main()
    ft = torch.load(ft_dir / "model.pt", weights_only=True)
    assert ft["stage"] == "finetune"
    assert ft["objective"] == "expert"


def tiny_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=15, block_size=16, n_layer=1, n_head=2,
                            n_embd=16, dropout=0.0))
    model.eval()
    return model


def make_batch():
    torch.manual_seed(1)
    x = torch.randint(0, 15, (2, 16))
    y = torch.randint(0, 15, (2, 16))
    y[0] = -1  # row 0 has no real target
    return x, y


def test_full_split_loss_skips_chunks_without_targets():
    model = tiny_model()
    x, y = make_batch()
    got = train.full_split_loss(model, x, y, batch=1)
    assert math.isfinite(got)
    # equals the loss of the one valid row alone
    _, expected = model(x[1:], y[1:])
    assert got == pytest.approx(expected.item())


def test_full_split_loss_raises_when_no_target_exists():
    model = tiny_model()
    x, y = make_batch()
    with pytest.raises(ValueError):
        train.full_split_loss(model, x, torch.full_like(y, -1), batch=1)


# ----------------------------------------------------------------------
# lr_at: linear warmup, cosine decay
# ----------------------------------------------------------------------
LR = {"max_steps": 100, "max_lr": 1e-3, "warmup": 10, "min_lr": 1e-4}


def test_lr_warmup_is_linear_and_peaks_at_max_lr():
    warm = [train.lr_at(s, **LR) for s in range(LR["warmup"])]
    diffs = [b - a for a, b in zip(warm, warm[1:], strict=False)]
    assert all(d == pytest.approx(diffs[0]) for d in diffs)
    assert warm[-1] == pytest.approx(LR["max_lr"])
    # the first step after warmup starts the cosine at max_lr
    assert train.lr_at(LR["warmup"], **LR) == pytest.approx(LR["max_lr"])


def test_lr_decays_monotonically_to_min_lr():
    tail = [train.lr_at(s, **LR) for s in range(LR["warmup"], LR["max_steps"] + 1)]
    assert all(b <= a for a, b in zip(tail, tail[1:], strict=False))
    assert tail[-1] == pytest.approx(LR["min_lr"])
