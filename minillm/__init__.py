"""minillm — a complete, minimal LLM lab.

A from-scratch GPT that learns to play Drop-Tac-Toe (Tic-Tac-Toe with
gravity) purely from game transcripts. Every stage of a real LLM
pipeline exists here in miniature:

    game.py      the "world" the training data describes
    solver.py    exact negamax solver (data generator + gold policy)
    tokenizer.py text <-> token ids
    dataset.py   corpus building, splits, tensorization
    model.py     the Transformer itself
    train.py     pretraining + finetuning loops
    sample.py    free-running generation
    evaluate.py  behavioural metrics
    play.py      interactive human-vs-model games
    inspect_attention.py  look inside the model's heads
    config.py    ModelConfig (the architecture's few numbers)
    utils.py     device/seed/checkpoint helpers + move assembly
    arena.py     model vs human / random / solver / model
    rl.py        REINFORCE self-play (exercise 10)
    baseline_lookup.py  lookup-table baseline (exercise 7)
    plot_loss.py loss curves (exercise 6)

Read docs/00-overview.md for the guided tour.
"""

__version__ = "0.2.0"
