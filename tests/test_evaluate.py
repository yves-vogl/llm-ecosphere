"""Held-out set construction and the strict move picker in evaluate.py.

Hermetic: corpora are written to a pytest tmp_path exactly the way
`dataset.main` writes them, no data/ or runs/ directory is needed.
"""

import pytest
import torch

from minillm.config import ModelConfig
from minillm.dataset import (split_games, to_gambler_games, write_jsonl)
from minillm.evaluate import (finetune_train_games, held_out_games,
                              model_move_strict)
from minillm.game import Game, O, X
from minillm.model import GPT
from minillm.solver import enumerate_all_games, enumerate_expert_games
from minillm.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    all_games = enumerate_all_games()
    expert_games = enumerate_expert_games(X) + enumerate_expert_games(O)
    write_jsonl(data_dir / "all_games.jsonl", all_games)
    write_jsonl(data_dir / "expert_games.jsonl", expert_games)
    return data_dir, all_games, expert_games


def moves_of(games):
    return {tuple(g["moves"]) for g in games}


def test_pretrain_checkpoint_excludes_nothing(corpus):
    data_dir, all_games, _ = corpus
    ckpt = {"stage": "pretrain", "val_frac": 0.1}
    games, excluded = held_out_games(all_games, ckpt, data_dir)
    assert excluded == 0
    assert games == split_games(all_games, val_frac=0.1)[1]


def test_missing_stage_and_rl_stage_exclude_nothing(corpus):
    data_dir, all_games, _ = corpus
    assert finetune_train_games({}, data_dir) == []
    assert held_out_games(all_games, {"stage": "rl"}, data_dir)[1] == 0


def test_expert_finetune_excludes_its_train_games(corpus):
    data_dir, all_games, expert_games = corpus
    ckpt = {"stage": "finetune", "objective": "expert", "val_frac": 0.1}
    games, excluded = held_out_games(all_games, ckpt, data_dir)
    assert excluded == 26
    train = moves_of(split_games(expert_games, val_frac=0.1)[0])
    assert not moves_of(games) & train
    assert len(games) == len(split_games(all_games, val_frac=0.1)[1]) - 26


def test_missing_objective_defaults_to_expert(corpus):
    data_dir, all_games, _ = corpus
    assert held_out_games(all_games, {"stage": "finetune"}, data_dir)[1] == 26


def test_gambler_finetune_excludes_its_train_games(corpus):
    data_dir, all_games, _ = corpus
    ckpt = {"stage": "finetune", "objective": "gambler", "val_frac": 0.1}
    games, excluded = held_out_games(all_games, ckpt, data_dir)
    assert excluded == 85
    train = moves_of(split_games(to_gambler_games(all_games), val_frac=0.1)[0])
    assert not moves_of(games) & train


# ----------------------------------------------------------------------
# model_move_strict sampling
# ----------------------------------------------------------------------
def tiny_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=15, block_size=16, n_layer=1, n_head=2,
                            n_embd=16, dropout=0.0))
    model.eval()
    return model


def sampled_moves(model, device, seed, n=8):
    tok = Tokenizer()
    generator = torch.Generator().manual_seed(seed)  # CPU generator
    game = Game()
    moves = []
    for _ in range(n):
        move = model_move_strict(model, tok, game, device,
                                 temperature=1.0, generator=generator)
        assert move in game.legal_moves()
        moves.append(move)
        game.push(move)
        if game.is_over():
            break
    return moves


def test_sampled_strict_move_is_legal_and_reproducible_on_cpu():
    model = tiny_model()
    cpu = torch.device("cpu")
    assert sampled_moves(model, cpu, seed=3) == sampled_moves(model, cpu, seed=3)


ACCELERATORS = [d for d, ok in (("mps", torch.backends.mps.is_available()),
                                ("cuda", torch.cuda.is_available())) if ok]


@pytest.mark.skipif(not ACCELERATORS, reason="no mps/cuda device available")
@pytest.mark.parametrize("device_name", ACCELERATORS)
def test_sampled_strict_move_works_with_cpu_generator_on_accelerator(device_name):
    device = torch.device(device_name)
    model = tiny_model().to(device)
    assert sampled_moves(model, device, seed=3) == sampled_moves(model, device, seed=3)
