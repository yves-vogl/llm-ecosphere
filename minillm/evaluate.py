"""Behavioural evaluation: what did the model actually learn?

Loss numbers say "the model fits the data"; these metrics say what that
means in the world the data describes:

  legality     Does the model respect the rules? Measured three ways:
               probability mass it puts on legal moves, how often its
               top choice is legal (teacher-forced on held-out games),
               and how often free-running self-play stays clean.
  refereeing   After a finished game, does it predict the correct
               result token (#X / #O / #=)? Tests that it tracks board
               state well enough to *recognize* wins.
  strength     Win/draw/loss rates against a random player and against
               the perfect solver, plus how often its chosen move is
               one of the solver's optimal moves.

Run: python -m minillm.evaluate --out runs/eval.json   (or `make eval`)
Compare the pretrained vs the finetuned checkpoint with --ckpt to see
what each training stage contributed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from .dataset import read_jsonl, split_games, to_gambler_games
from .game import Game
from .solver import best_moves
from .utils import (default_checkpoint, greedy_unit, legal_move_logprobs,
                    load_model, pick_device, positive_int, sample_unit,
                    tokenizer_for_checkpoint)


def model_move_strict(model, tokenizer, game: Game, device,
                      temperature: float = 0.0, generator=None) -> str:
    """The model's favourite LEGAL move (argmax over legal moves only).

    Moves are ranked by their joint token log-probability, which at
    move level is the familiar argmax over legal tokens and at char
    level chains both characters' conditionals: p("B")·p("2"|"B").

    With ``temperature > 0`` the move is *sampled* from the legal-move
    distribution softmaxed at that temperature (renormalized over the
    legal set), instead of taken greedily — the strict analogue of
    ``play.py``'s sampling. ``temperature == 0`` is exact argmax and is
    byte-for-byte identical to the original behaviour.
    """
    legal = game.legal_moves()
    scores = legal_move_logprobs(model, tokenizer, game.history, legal, device)
    if temperature and temperature > 0.0:
        probs = torch.softmax(scores / temperature, dim=0)
        # Sample on the CPU: a CPU generator cannot drive a device tensor on mps/cuda.
        probs = probs.cpu()
        return legal[int(torch.multinomial(probs, 1, generator=generator))]
    return legal[int(scores.argmax())]


# ----------------------------------------------------------------------
# Held-out games
# ----------------------------------------------------------------------
def finetune_train_games(ckpt: dict, data_dir: str | Path) -> list[dict]:
    """The games a FINETUNED checkpoint trained on (its train split).

    Finetuning re-splits a different corpus than pretraining does
    (expert games, or decisive games for the gambler objective), so
    games in the all_games validation split can still sit in the
    finetuning train split. Returns [] for pretrain / rl checkpoints
    and for checkpoints without a stage.
    """
    if ckpt.get("stage") != "finetune":
        return []
    data_dir = Path(data_dir)
    val_frac = ckpt.get("val_frac", 0.1)
    if ckpt.get("objective", "expert") == "gambler":
        games = to_gambler_games(read_jsonl(data_dir / "all_games.jsonl"))
    else:
        games = read_jsonl(data_dir / "expert_games.jsonl")
    return split_games(games, val_frac=val_frac)[0]


def held_out_games(all_games: list[dict], ckpt: dict,
                   data_dir: str | Path) -> tuple[list[dict], int]:
    """Games the checkpoint never trained on, plus how many were dropped.

    Starts from the validation split of ``all_games`` (same fraction
    training used) and removes every game, matched by its move
    sequence, that the checkpoint's finetuning stage trained on.
    Returns ``(games, n_excluded)``.
    """
    val_games = split_games(all_games, val_frac=ckpt.get("val_frac", 0.1))[1]
    seen = {tuple(g["moves"]) for g in finetune_train_games(ckpt, data_dir)}
    kept = [g for g in val_games if tuple(g["moves"]) not in seen]
    return kept, len(val_games) - len(kept)


# ----------------------------------------------------------------------
# Legality + refereeing on held-out games (teacher forcing)
# ----------------------------------------------------------------------
def eval_on_val_games(model, tokenizer, val_games, device) -> dict:
    n_moves = argmax_legal = 0
    legal_mass = 0.0
    n_results = result_correct = 0

    for g in val_games:
        game = Game()
        for recorded_move in g["moves"]:
            legal = game.legal_moves()
            # Does the model's raw favourite continuation form a legal
            # move? At char level a move only counts if BOTH greedily
            # decoded characters combine to a legal cell.
            if greedy_unit(model, tokenizer, game.history, device) in legal:
                argmax_legal += 1
            # Probability mass on legal moves, joint over each move's tokens.
            legal_mass += legal_move_logprobs(
                model, tokenizer, game.history, legal, device).exp().sum().item()
            n_moves += 1
            game.push(recorded_move)  # follow the recorded game, not the model
        result_correct += greedy_unit(model, tokenizer, game.history, device) == g["result"]
        n_results += 1

    return {
        "positions": n_moves,
        "argmax_legal_rate": argmax_legal / n_moves,
        "mean_legal_prob_mass": legal_mass / n_moves,
        "result_prediction_accuracy": result_correct / n_results,
    }


# ----------------------------------------------------------------------
# Free-running self-play legality
# ----------------------------------------------------------------------
def eval_rollout_legality(model, tokenizer, device, n_games: int, seed: int) -> dict:
    """Sample whole moves with no engine help and count the accidents.

    One "attempt" is one complete move — a single sampled token at move
    level, two at char level — so first_try_legal_rate stays comparable
    across tokenizers: it is always "of the moves the model tried to
    play, how many were legal on the first try".
    """
    generator = torch.Generator().manual_seed(seed)
    total = illegal = clean_games = 0

    for _ in range(n_games):
        game = Game()
        clean = True
        while not game.is_over():
            attempt = sample_unit(model, tokenizer, game.history, device, generator)
            total += 1
            if attempt not in game.legal_moves():
                illegal += 1
                clean = False
                # project onto the legal moves so the rollout can continue
                legal = game.legal_moves()
                legal_probs = legal_move_logprobs(
                    model, tokenizer, game.history, legal, device).exp().cpu()
                pick = int(torch.multinomial(legal_probs / legal_probs.sum(), 1,
                                             generator=generator))
                attempt = legal[pick]
            game.push(attempt)
        clean_games += clean

    return {
        "games": n_games,
        "first_try_legal_rate": 1 - illegal / total,
        "clean_game_rate": clean_games / n_games,
    }


# ----------------------------------------------------------------------
# Playing strength
# ----------------------------------------------------------------------
def play_one(model, tokenizer, device, model_side: str, opponent,
             temperature: float = 0.0, generator=None) -> str:
    game = Game()
    while not game.is_over():
        if game.to_move == model_side:
            move = model_move_strict(model, tokenizer, game, device,
                                     temperature, generator)
        else:
            move = opponent(game)
        game.push(move)
    winner = game.winner()
    if winner is None:
        return "draw"
    return "win" if winner == model_side else "loss"


def eval_matches(model, tokenizer, device, opponent_factory, n_games: int, seed: int,
                 temperature: float = 0.0) -> dict:
    rng = random.Random(seed)
    opponent = opponent_factory(rng)
    # A dedicated torch generator keeps the model's sampling reproducible
    # given --seed; at temperature 0 the model plays greedily and needs none.
    generator = (torch.Generator().manual_seed(seed)
                 if temperature and temperature > 0.0 else None)
    outcomes = Counter(
        play_one(model, tokenizer, device, "X" if i % 2 == 0 else "O", opponent,
                 temperature, generator)
        for i in range(n_games)
    )
    return {
        "games": n_games,
        "win_rate": outcomes["win"] / n_games,
        "draw_rate": outcomes["draw"] / n_games,
        "loss_rate": outcomes["loss"] / n_games,
    }


def random_opponent(rng: random.Random):
    return lambda game: rng.choice(game.legal_moves())


def optimal_opponent(rng: random.Random):
    def policy(game: Game) -> str:
        _, moves = best_moves(tuple(game.stacks))
        return rng.choice(moves)  # any optimal move; random among ties
    return policy


# ----------------------------------------------------------------------
# Agreement with the solver
# ----------------------------------------------------------------------
def eval_expert_agreement(model, tokenizer, device, n_rollouts: int, seed: int) -> dict:
    """Visit positions via random play, ask the model for its move, and
    check whether the solver counts it among the optimal ones.

    Note: the model conditions on the move *history*, the solver on the
    resulting *position* — several histories can share a position. We
    keep the first history seen per position.
    """
    rng = random.Random(seed)
    histories: dict[tuple, list[str]] = {}
    for _ in range(n_rollouts):
        game = Game()
        while not game.is_over():
            histories.setdefault(tuple(game.stacks), list(game.history))
            game.push(rng.choice(game.legal_moves()))

    agree = 0
    for stacks, history in histories.items():
        move = model_move_strict(model, tokenizer, Game.from_moves(history), device)
        _, optimal = best_moves(stacks)
        agree += move in optimal
    return {"positions": len(histories), "optimal_move_rate": agree / len(histories)}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    parser.add_argument("--ckpt", default=None, help="default: finetune, else pretrain")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature for the model's move in the "
                             "strength matches (0 = argmax, the default; >0 "
                             "samples from the legal-move distribution). Affects "
                             "vs_random / vs_optimal only — the solver-agreement "
                             "'optimal-move rate' always measures the argmax move.")
    parser.add_argument("--rollout-games", type=positive_int, default=200)
    parser.add_argument("--games-vs-random", type=positive_int, default=400)
    parser.add_argument("--games-vs-optimal", type=positive_int, default=200)
    parser.add_argument("--agreement-rollouts", type=positive_int, default=300)
    parser.add_argument("--out", default=None, help="also write results as JSON")
    args = parser.parse_args()

    device = pick_device(args.device)
    ckpt_path = Path(args.ckpt or default_checkpoint())
    model, ckpt = load_model(ckpt_path, device)
    tokenizer = tokenizer_for_checkpoint(ckpt)
    # Reuse the val fraction recorded at training time so "held-out"
    # really means held out, even after a non-default --val-frac run,
    # and drop games a finetuned checkpoint trained on.
    val_games, n_excluded = held_out_games(
        read_jsonl(Path(args.data_dir) / "all_games.jsonl"), ckpt, args.data_dir)

    excluded_note = (f", {n_excluded} finetune-train games excluded from held-out"
                     if n_excluded else "")
    temp_note = "" if args.temperature <= 0 else f", strength temp {args.temperature:g}"
    print(f"evaluating {ckpt_path} (stage {ckpt.get('stage')}, "
          f"tokenizer {tokenizer.name}, "
          f"val loss {ckpt.get('val_loss', float('nan')):.4f}{temp_note}{excluded_note})\n")

    teacher_forced = eval_on_val_games(model, tokenizer, val_games, device)
    teacher_forced["games"] = len(val_games)
    teacher_forced["excluded_finetune_train_games"] = n_excluded

    results = {
        "checkpoint": str(ckpt_path),
        "stage": ckpt.get("stage"),
        "tokenizer": tokenizer.name,
        "temperature": args.temperature,
        "legality_teacher_forced": teacher_forced,
        "legality_free_running": eval_rollout_legality(
            model, tokenizer, device, args.rollout_games, args.seed),
        "vs_random": eval_matches(
            model, tokenizer, device, random_opponent, args.games_vs_random,
            args.seed, args.temperature),
        "vs_optimal": eval_matches(
            model, tokenizer, device, optimal_opponent, args.games_vs_optimal,
            args.seed, args.temperature),
        "solver_agreement": eval_expert_agreement(
            model, tokenizer, device, args.agreement_rollouts, args.seed),
    }

    tf = results["legality_teacher_forced"]
    fr = results["legality_free_running"]
    vr, vo = results["vs_random"], results["vs_optimal"]
    ag = results["solver_agreement"]
    print(f"legality   argmax legal          {tf['argmax_legal_rate']:8.1%}   "
          f"({tf['positions']} held-out positions)")
    print(f"           legal prob mass       {tf['mean_legal_prob_mass']:8.1%}")
    print(f"           free-running 1st try  {fr['first_try_legal_rate']:8.1%}   "
          f"({fr['games']} self-play games)")
    print(f"           clean games           {fr['clean_game_rate']:8.1%}")
    print(f"refereeing result prediction     {tf['result_prediction_accuracy']:8.1%}")
    print(f"strength   vs random   W/D/L     {vr['win_rate']:.1%} / "
          f"{vr['draw_rate']:.1%} / {vr['loss_rate']:.1%}   ({vr['games']} games)")
    print(f"           vs optimal  W/D/L     {vo['win_rate']:.1%} / "
          f"{vo['draw_rate']:.1%} / {vo['loss_rate']:.1%}   ({vo['games']} games)")
    print(f"           optimal-move rate     {ag['optimal_move_rate']:8.1%}   "
          f"({ag['positions']} positions)")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
