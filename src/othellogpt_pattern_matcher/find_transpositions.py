"""
Find transposition pairs in an Othello corpus.

A transposition pair is two games that reach the IDENTICAL board state
at some ply via DIFFERENT move sequences.

Usage:
    python find_transpositions.py <corpus_path> [output.json]

Output JSON: list of records, each with:
    {
        "ply": int,
        "board": list[int],          # 64 ints, flattened 8x8
        "sequences": [
            ["d3", "c5", ...],       # sequence A (up to ply)
            ["e6", "d3", ...],       # sequence B (up to ply)
            ...
        ]
    }
"""

import sys
import json
from collections import defaultdict
from othello_baseline import load_corpus, split_games, OthelloBoard


def board_snapshot(board: OthelloBoard) -> tuple:
    return tuple(board.board[c][r] for c in range(8) for r in range(8))


def find_transpositions(games: list[list[str]], min_ply: int = 4, max_ply: int = 40):
    """
    Returns a list of transposition groups.
    Each group: { ply, board (flat list), sequences (list of prefixes) }
    Only groups with 2+ distinct sequences are returned.
    """
    state_index: dict[tuple, list[tuple]] = defaultdict(list)

    for game in games:
        board = OthelloBoard()
        for ply in range(len(game)):
            if ply >= min_ply:
                snapshot = (ply,) + board_snapshot(board)
                state_index[snapshot].append(tuple(game[:ply]))
            try:
                board.apply_move(game[ply])
            except ValueError:
                break
            if ply >= max_ply:
                break

    results = []
    seen = set()

    for key, seqs in state_index.items():
        ply = key[0]
        unique_seqs = list({s: None for s in seqs}.keys())
        if len(unique_seqs) < 2:
            continue
        canonical = frozenset(unique_seqs)
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append({
            "ply": ply,
            "board": list(key[1:]),
            "sequences": [list(s) for s in unique_seqs],
        })

    return sorted(results, key=lambda x: x["ply"])


if __name__ == "__main__":
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "liveothello2010.pgn"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "transpositions.json"

    print(f"Loading corpus from '{corpus_path}' ...")
    all_games = load_corpus(corpus_path)

    # Normalize case
    all_games = [[m.lower() for m in game] for game in all_games]

    train_games, test_games = split_games(all_games, test_fraction=0.1)
    print(f"  Total: {len(all_games)}  |  Train: {len(train_games)}  |  Test: {len(test_games)}")

    print("Searching for transpositions ...")
    groups = find_transpositions(train_games)

    print(f"  Found {len(groups)} transposition groups")
    if groups:
        plies = [g["ply"] for g in groups]
        sizes = [len(g["sequences"]) for g in groups]
        print(f"  Ply range : {min(plies)}–{max(plies)}")
        print(f"  Group size: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.1f}")

        print("\nSample (first 3 groups):")
        for g in groups[:3]:
            print(f"  ply={g['ply']}, {len(g['sequences'])} sequences:")
            for seq in g["sequences"][:2]:
                print(f"    {seq}")

    with open(output_path, "w") as f:
        json.dump(groups, f, indent=2)
    print(f"\nSaved to '{output_path}'")
