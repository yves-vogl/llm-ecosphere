"""sample.verify_transcript: every verdict the engine replay can return."""

import random

import pytest

from minillm.game import Game
from minillm.sample import verify_transcript


@pytest.fixture(scope="module")
def finished():
    """A complete random game: its moves and its true result token."""
    rng = random.Random(0)
    game = Game()
    while not game.is_over():
        game.push(rng.choice(game.legal_moves()))
    return list(game.history), game.result_token


def other_result(result):
    return next(r for r in ("#X", "#O", "#=") if r != result)


def test_correct_transcript_is_ok(finished):
    moves, result = finished
    assert verify_transcript([*moves, result, "<eos>"]) == "ok"


def test_illegal_move_is_reported():
    # A3 first: a floating piece, gravity forbids it.
    assert verify_transcript(["A3"]).startswith("illegal move A3")


def test_move_after_game_over_is_reported(finished):
    moves, _ = finished
    verdict = verify_transcript([*moves, "A1"])
    assert verdict == "move A1 played after the game was over"


def test_wrong_result_is_reported(finished):
    moves, result = finished
    wrong = other_result(result)
    verdict = verify_transcript([*moves, wrong, "<eos>"])
    assert verdict == f"wrong result: claimed {wrong}, actually {result}"


def test_result_while_game_running_is_reported():
    assert "still running" in verify_transcript(["A1", "#X"])


def test_duplicate_result_is_reported(finished):
    moves, result = finished
    assert verify_transcript([*moves, result, result]) == f"duplicate result token {result}"


def test_eos_before_result_is_reported(finished):
    moves, _ = finished
    assert verify_transcript([*moves, "<eos>"]) == "<eos> before a result token"


def test_tokens_after_eos_are_reported(finished):
    moves, result = finished
    assert verify_transcript([*moves, result, "<eos>", "A1"]) == "tokens after <eos>"


def test_unexpected_token_is_reported():
    assert verify_transcript(["A1", "A#"]) == "unexpected token A#"


def test_missing_eos_is_reported(finished):
    moves, result = finished
    assert verify_transcript([*moves, result]) == "ran out of tokens without <eos>"
