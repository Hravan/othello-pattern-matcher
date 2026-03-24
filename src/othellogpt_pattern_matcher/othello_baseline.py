"""
Othello Pure Pattern Matcher — Baseline for OthelloGPT experiment.

For positions seen in the corpus, returns the most frequent next move
directly.  For unseen positions (e.g. the held-out opening), falls back
to a pluggable similarity strategy that finds the most similar games in
the corpus and aggregates their next moves.

Available similarity strategies (all purely sequence-based, no board state):
    - LCS       : longest common subsequence (default)
    - EDIT      : edit distance (Levenshtein), inverted to a similarity
    - POSITIONAL: fraction of moves matching at the same ply
    - WEIGHTED  : positional overlap weighted toward recent moves

Corpus loading and train/test splitting are done outside the matcher so
that the same split can be reused across experiments:

    games = load_corpus("pgn_games/")          # file or folder
    train, test = split_games(games, test_fraction=0.1)
    matcher = OthelloPatternMatcher(train, strategy="LCS")

    move = matcher.best_move(["d3", "c5", "f6"])
    dist = matcher.move_distribution(["d3", "c5", "f6"])
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Optional

from tqdm import tqdm


# ---------------------------------------------------------------------------
# PGN parser
# ---------------------------------------------------------------------------

def parse_pgn(path: str | Path) -> list[list[str]]:
    games: list[list[str]] = []
    current: list[str] = []
    in_game = False

    move_line = re.compile(r"^\d+\.\s+(\S+)\s+(\S+)\s*$")
    last_move_line = re.compile(r"^\d+\.\s+(\S+)\s*$")

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("["):
                if in_game and current:
                    games.append(current)
                    current = []
                in_game = True
                continue
            if not line:
                continue
            if re.match(r"^\d+-\d+$", line):
                if current:
                    games.append(current)
                    current = []
                in_game = False
                continue
            m = move_line.match(line)
            if m:
                current.extend([m.group(1), m.group(2)])
                continue
            m2 = last_move_line.match(line)
            if m2:
                current.append(m2.group(1))

    if current:
        games.append(current)
    return games


def parse_pgn_folder(folder: str | Path) -> list[list[str]]:
    """Load and merge every *.pgn file found directly inside *folder*.

    Files are processed in sorted order so results are deterministic.
    Raises ``FileNotFoundError`` if the folder does not exist, and
    ``ValueError`` if it contains no *.pgn files.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a directory: {folder}")
    pgn_files = sorted(folder.glob("*.pgn"))
    if not pgn_files:
        raise ValueError(f"No *.pgn files found in {folder}")
    games: list[list[str]] = []
    for pgn_file in pgn_files:
        games.extend(parse_pgn(pgn_file))
    return games


def load_corpus(path: str | Path) -> list[list[str]]:
    """Return all games from either a PGN file or a folder of PGN files.

    When *path* is a directory every ``*.pgn`` file inside it is loaded and
    merged (sorted order for determinism).  When *path* is a file it is
    loaded directly.
    """
    path = Path(path)
    if path.is_dir():
        pgn_files = sorted(path.glob("*.pgn"))
        if not pgn_files:
            raise ValueError(f"No *.pgn files found in {path}")
        games: list[list[str]] = []
        for pgn_file in pgn_files:
            games.extend(parse_pgn(pgn_file))
        return games
    elif path.is_file():
        return parse_pgn(path)
    else:
        raise FileNotFoundError(f"Path not found: {path}")


def split_games(
    games: list[list[str]],
    test_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[str]]]:
    """Randomly split *games* into ``(train, test)`` lists.

    Parameters
    ----------
    games         : full list of game move sequences
    test_fraction : fraction of games to hold out for testing (default 0.1)
    seed          : random seed for reproducibility

    Returns
    -------
    train, test   : two disjoint lists of games
    """
    import random
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    rng = random.Random(seed)
    shuffled = games[:]
    rng.shuffle(shuffled)
    split = max(1, int(len(shuffled) * test_fraction))
    return shuffled[split:], shuffled[:split]


# ---------------------------------------------------------------------------
# Similarity strategies
# ---------------------------------------------------------------------------

class SimilarityStrategy(ABC):
    """
    Computes a similarity score in [0, 1] between two move sequences.
    Higher = more similar.
    """
    name: str

    @abstractmethod
    def score(self, query: list[str], candidate: list[str]) -> float:
        ...


class LCSSimilarity(SimilarityStrategy):
    """
    Longest Common Subsequence, normalised by the length of the longer
    sequence.  Captures shared moves regardless of contiguity or exact
    position — two games are similar if they share a long common thread.
    """
    name = "LCS"

    def score(self, query: list[str], candidate: list[str]) -> float:
        if not query or not candidate:
            return 0.0
        m, n = len(query), len(candidate)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if query[i - 1] == candidate[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev = curr
        return prev[n] / max(m, n)


class EditSimilarity(SimilarityStrategy):
    """
    1 - normalised Levenshtein distance.  Penalises insertions, deletions,
    and substitutions equally.  More strict than LCS — transpositions cost.
    """
    name = "EDIT"

    def score(self, query: list[str], candidate: list[str]) -> float:
        m, n = len(query), len(candidate)
        if m == 0 and n == 0:
            return 1.0
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            curr = [i] + [0] * n
            for j in range(1, n + 1):
                cost = 0 if query[i - 1] == candidate[j - 1] else 1
                curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
            prev = curr
        return 1.0 - prev[n] / max(m, n)


class PositionalSimilarity(SimilarityStrategy):
    """
    Fraction of plies where both sequences play the same move.
    Comparison is cut off at the shorter sequence.
    Simple and interpretable — directly measures ply-by-ply agreement.
    """
    name = "POSITIONAL"

    def score(self, query: list[str], candidate: list[str]) -> float:
        if not query or not candidate:
            return 0.0
        length = min(len(query), len(candidate))
        matches = sum(query[i] == candidate[i] for i in range(length))
        return matches / max(len(query), len(candidate))


class WeightedPositionalSimilarity(SimilarityStrategy):
    """
    Like POSITIONAL but weights recent plies more heavily (linear ramp).
    Rationale: later moves are more specific to the current game context.
    """
    name = "WEIGHTED"

    def score(self, query: list[str], candidate: list[str]) -> float:
        if not query or not candidate:
            return 0.0
        length = min(len(query), len(candidate))
        total_weight = 0.0
        weighted_matches = 0.0
        for i in range(length):
            w = i + 1
            total_weight += w
            if query[i] == candidate[i]:
                weighted_matches += w
        max_length = max(len(query), len(candidate))
        max_weight = sum(i + 1 for i in range(max_length))
        return weighted_matches / max_weight if max_weight > 0 else 0.0


STRATEGIES: dict[str, SimilarityStrategy] = {
    s.name: s for s in [
        LCSSimilarity(),
        EditSimilarity(),
        PositionalSimilarity(),
        WeightedPositionalSimilarity(),
    ]
}

ALL_SQUARES: list[str] = [
    f"{col}{row}" for col in "abcdefgh" for row in "12345678"
]


# ---------------------------------------------------------------------------
# Suffix matcher
# ---------------------------------------------------------------------------

class SuffixMatcher:
    """
    Exact match on the last n moves.

    - When fewer than n moves have been played, falls back to exact full-prefix
      match (same as OthelloPatternMatcher's primary lookup).
    - When nothing matches at all, returns a random square.
    - No fuzzy matching of any kind.

    Parameters
    ----------
    n     : maximum suffix window size
    chain : if True, fall back to n-1, n-2, ... 1 before giving up
    """

    def __init__(self, games: list[list[str]], n: int = 5, chain: bool = False):
        import random as _random
        self.n = n
        self.chain = chain
        self._rng = _random.Random(42)
        # one trie per window size 1..n, plus the prefix trie for early plies
        self._suffix_tries: dict[int, dict[tuple, dict[str, int]]] = {
            w: defaultdict(lambda: defaultdict(int)) for w in range(1, n + 1)
        }
        self._prefix_trie: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._build(games)

    def _build(self, games: list[list[str]]) -> None:
        for game in games:
            for i in range(len(game) - 1):
                next_move = game[i]
                if i < self.n:
                    self._prefix_trie[tuple(game[:i])][next_move] += 1
                for w in range(1, min(self.n, i + 1) + 1):
                    suffix = tuple(game[i - w:i])
                    self._suffix_tries[w][suffix][next_move] += 1

    def best_move(self, moves_so_far: list[str]) -> str:
        dist = self.move_distribution(moves_so_far)
        if not dist:
            return self._rng.choice(ALL_SQUARES)
        return max(dist, key=dist.get)

    def move_distribution(self, moves_so_far: list[str]) -> dict[str, int]:
        length = len(moves_so_far)
        # opening position — key is the empty tuple, stored under window size 1
        if length == 0:
            return dict(self._suffix_tries[1].get((), {}))
        # try the longest matching window first, down to 1 if chain=True
        max_w = min(self.n, length)
        sizes = range(max_w, 0, -1) if self.chain else [max_w]
        for w in sizes:
            suffix = tuple(moves_so_far[-w:])
            dist = self._suffix_tries[w].get(suffix, {})
            if dist:
                return dict(dist)
        return {}


# ---------------------------------------------------------------------------
# Pattern matcher
# ---------------------------------------------------------------------------

class OthelloPatternMatcher:
    """
    Primary lookup: exact prefix match (fast, always used first).
    Fallback for unseen positions: similarity search over the full corpus.

    Parameters
    ----------
    games    : pre-loaded list of game move sequences (e.g. the training split
               returned by ``split_games``).  Corpus loading and splitting are
               intentionally kept outside this class.
    strategy : similarity strategy for unseen positions
               one of "LCS", "EDIT", "POSITIONAL", "WEIGHTED"
    top_k    : number of most-similar games to aggregate over in fallback
    """

    def __init__(
        self,
        games: list[list[str]],
        strategy: str = "LCS",
        top_k: int = 10,
        suffix_n: int = 5,
        suffix_chain: bool = False,
    ):
        import random as _random
        all_strategies = list(STRATEGIES) + ["SUFFIX"]
        if strategy not in all_strategies:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {all_strategies}")
        self.games = games
        self.strategy_name = strategy
        self.top_k = top_k
        self._trie: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._rng = _random.Random(42)
        if strategy == "SUFFIX":
            self._suffix_matcher = SuffixMatcher(games, n=suffix_n, chain=suffix_chain)
            self.strategy = None
        else:
            self._suffix_matcher = None
            self.strategy = STRATEGIES[strategy]
        self._build()

    def _build(self) -> None:
        for game in self.games:
            for i in range(len(game) - 1):
                prefix = tuple(game[:i])
                next_move = game[i]
                self._trie[prefix][next_move] += 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def best_move(self, moves_so_far: list[str]) -> str:
        """Most likely next move. Exact match → fallback → random."""
        dist = self.move_distribution(moves_so_far)
        if not dist:
            return self._rng.choice(ALL_SQUARES)
        return max(dist, key=dist.get)

    def move_distribution(self, moves_so_far: list[str]) -> dict[str, float]:
        """
        Frequency table of next moves.

        1. Exact prefix match (always tried first).
        2. Fallback: suffix match (SUFFIX strategy) or similarity search.
        Returns empty dict only if the fallback also finds nothing.
        """
        key = tuple(moves_so_far)

        if key in self._trie:
            return dict(self._trie[key])

        if self._suffix_matcher is not None:
            return self._suffix_matcher.move_distribution(moves_so_far)

        return self._similarity_distribution(moves_so_far)

    def _similarity_distribution(self, query: list[str]) -> dict[str, float]:
        """
        Score every game in the corpus by similarity to the query prefix,
        take the top-k, then compute a similarity-weighted vote over the
        move each game plays at position len(query).
        """
        ply = len(query)
        scored: list[tuple[float, list[str]]] = []

        for game in self.games:
            if len(game) <= ply:
                continue
            sim = self.strategy.score(query, game[:ply])
            scored.append((sim, game))

        if not scored:
            return {}

        scored.sort(key=lambda x: -x[0])
        top = scored[:self.top_k]

        votes: dict[str, float] = defaultdict(float)
        for sim, game in top:
            next_move = game[ply]
            votes[next_move] += sim

        return dict(votes)

    def coverage(self, moves_so_far: list[str]) -> int:
        """Number of corpus games that passed through this exact prefix."""
        key = tuple(moves_so_far)
        return sum(self._trie.get(key, {}).values())

    def is_exact_match(self, moves_so_far: list[str]) -> bool:
        """True if this position was seen in the corpus."""
        return tuple(moves_so_far) in self._trie

    # ------------------------------------------------------------------
    # Corpus statistics
    # ------------------------------------------------------------------

    def coverage_by_ply(self) -> dict[int, float]:
        """Fraction of corpus positions at each ply with an exact match."""
        from collections import Counter
        ply_total: Counter = Counter()
        ply_covered: Counter = Counter()
        for game in self.games:
            for i in range(len(game) - 1):
                ply_total[i] += 1
                if tuple(game[:i]) in self._trie:
                    ply_covered[i] += 1
        return {
            ply: ply_covered[ply] / ply_total[ply]
            for ply in sorted(ply_total)
            if ply_total[ply] > 0
        }

    def __repr__(self) -> str:
        return (
            f"OthelloPatternMatcher("
            f"{len(self.games)} train games, "
            f"{len(self._trie)} unique prefixes, "
            f"strategy={self.strategy_name}, "
            f"top_k={self.top_k})"
        )



# ---------------------------------------------------------------------------
# Othello board — used for legality checking
# ---------------------------------------------------------------------------

class OthelloBoard:
    """
    Minimal Othello board for legality checking.

    Squares are referenced by algebraic notation: a1–h8.
    Columns a–h map to x=0–7, rows 1–8 map to y=0–7.

    Black moves first.  When one side has no legal moves, that side passes
    automatically — the other side keeps playing until both pass or the board
    is full.
    """

    BLACK =  1
    WHITE = -1
    EMPTY =  0

    DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    @staticmethod
    def _parse(move: str) -> tuple[int, int]:
        col = ord(move[0].lower()) - ord("a")
        row = int(move[1]) - 1
        return col, row

    @staticmethod
    def _unparse(col: int, row: int) -> str:
        return f"{chr(ord('a') + col)}{row + 1}"

    def __init__(self) -> None:
        self.board = [[self.EMPTY] * 8 for _ in range(8)]
        # Standard opening position
        self.board[3][3] = self.WHITE
        self.board[4][4] = self.WHITE
        self.board[3][4] = self.BLACK
        self.board[4][3] = self.BLACK
        self.turn = self.BLACK  # Black moves first

    def _flips(self, col: int, row: int, color: int) -> list[tuple[int,int]]:
        """Return all squares that would be flipped by playing color at (col, row)."""
        opp = -color
        flipped = []
        for dc, dr in self.DIRS:
            c, r = col + dc, row + dr
            line = []
            while 0 <= c < 8 and 0 <= r < 8 and self.board[c][r] == opp:
                line.append((c, r))
                c += dc
                r += dr
            if line and 0 <= c < 8 and 0 <= r < 8 and self.board[c][r] == color:
                flipped.extend(line)
        return flipped

    def legal_moves(self) -> list[str]:
        """Return all legal moves for the current player as algebraic strings."""
        moves = []
        for col in range(8):
            for row in range(8):
                if self.board[col][row] == self.EMPTY:
                    if self._flips(col, row, self.turn):
                        moves.append(self._unparse(col, row))
        return moves

    def apply_move(self, move: str) -> None:
        """
        Apply a move for the current player.  Advances turn automatically,
        skipping a player who has no legal moves.
        Raises ValueError if the move is illegal.
        """
        col, row = self._parse(move)
        flips = self._flips(col, row, self.turn)
        if not flips:
            raise ValueError(f"Illegal move {move!r} for {'BLACK' if self.turn == self.BLACK else 'WHITE'}")
        self.board[col][row] = self.turn
        for c, r in flips:
            self.board[c][r] = self.turn
        # Advance turn, passing if necessary
        self.turn = -self.turn
        if not self.legal_moves():
            self.turn = -self.turn  # opponent also has no moves — game over or pass back



# ---------------------------------------------------------------------------
# SuffixMatcher unit tests
# ---------------------------------------------------------------------------

def test_suffix_matcher():
    """
    Verify that SuffixMatcher correctly indexes all contiguous subsequences
    and predicts the right next move.

    Game: [A, B, C, D, E]
    At each position i, every window of length 1..min(n,i) ending at i
    should map to game[i].
    """
    games = [['A', 'B', 'C', 'D', 'E']]
    matcher = SuffixMatcher(games, n=5, chain=True)

    cases = [
        # query              expected   description
        ([],                 'A',       "opening position -> first move"),
        (['A'],              'B',       "after A -> B"),
        (['A', 'B'],         'C',       "full prefix [A,B] -> C"),
        (['B'],              'C',       "suffix [B] -> C"),
        (['A', 'B', 'C'],   'D',       "full prefix [A,B,C] -> D"),
        (['B', 'C'],         'D',       "suffix [B,C] -> D"),
        (['C'],              'D',       "suffix [C] -> D"),
    ]

    all_passed = True
    for query, expected, description in cases:
        result = matcher.best_move(query)
        status = "OK  " if result == expected else "FAIL"
        print(f"  {status}  {description}: best_move({query}) = {result!r}  (expected {expected!r})")
        if result != expected:
            all_passed = False

    print()
    if all_passed:
        print("  All tests passed.")
    else:
        print("  Some tests FAILED.")
    print()


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Othello pattern matcher baseline")
    parser.add_argument("corpus", help="PGN file or folder of PGN files")
    parser.add_argument("--strategy", default="SUFFIX", choices=list(STRATEGIES) + ["SUFFIX"],
                        help="Prediction strategy (default: SUFFIX)")
    parser.add_argument("--suffix-n", type=int, default=5,
                        help="Suffix window size for SUFFIX strategy (default: 5)")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Top-k games for similarity fallback (default: 10)")
    parser.add_argument("--test-fraction", type=float, default=0.1,
                        help="Fraction of games held out for testing (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/test split (default: 42)")
    parser.add_argument("--n-test-games", type=int, default=None,
                        help="Limit evaluation to first N test games (default: all)")
    parser.add_argument("--chain", action="store_true",
                        help="Fall back to shorter suffixes if no match found (SUFFIX only)")
    args = parser.parse_args()

    # --- Run unit tests ------------------------------------------------
    test_suffix_matcher()

    # --- Load, split, build matcher on train only -----------------------
    print(f"Loading corpus from '{args.corpus}' ...")
    all_games = load_corpus(args.corpus)
    train_games, test_games = split_games(all_games, test_fraction=args.test_fraction, seed=args.seed)
    print(f"  Total: {len(all_games)} games  |  Train: {len(train_games)}  |  Test: {len(test_games)}")
    print()

    matcher = OthelloPatternMatcher(train_games, strategy=args.strategy, top_k=args.top_k, suffix_n=args.suffix_n, suffix_chain=args.chain)
    print(matcher)
    print()

    # --- Quick sanity check on a known position from train --------------
    seen = ["d3", "c5"]
    print(f"Train position {seen}  (exact={matcher.is_exact_match(seen)}):")
    print(f"  best move    : {matcher.best_move(seen)}")
    print(f"  distribution : {matcher.move_distribution(seen)}")
    print()

    # --- Evaluate on the test set ---------------------------------------
    # For each test game, present the first N moves and ask for the next one.
    correct = 0
    legal   = 0
    total   = 0
    exact_correct = 0
    exact_total   = 0

    test_games = test_games[:args.n_test_games]
    for game in tqdm(test_games, desc='Iterating over games'):
        board = OthelloBoard()
        for ply in tqdm(range(len(game) - 1), desc='Iterating over sequences in one game'):
            prefix    = game[:ply]
            true_move = game[ply]
            predicted = matcher.best_move(prefix)
            is_exact  = matcher.is_exact_match(prefix)
            legal_now = board.legal_moves()

            if predicted.lower() in legal_now:
                legal += 1
            if predicted == true_move:
                correct += 1
                if is_exact:
                    exact_correct += 1
            total += 1
            if is_exact:
                exact_total += 1

            # Advance board with the ground-truth move
            try:
                board.apply_move(true_move.lower())
            except ValueError:
                break  # malformed game — stop here

    overall_acc  = correct / total if total else 0.0
    legality_acc = legal   / total if total else 0.0
    exact_acc    = exact_correct / exact_total if exact_total else 0.0
    fallback_total   = total - exact_total
    fallback_correct = correct - exact_correct
    fallback_acc     = fallback_correct / fallback_total if fallback_total else 0.0

    print("Test-set evaluation:")
    print(f"  Positions evaluated : {total}")
    print(f"  Overall accuracy    : {overall_acc:.3f}  ({correct}/{total})")
    print(f"  Legality accuracy   : {legality_acc:.3f}  ({legal}/{total})")
    print(f"  Exact-match acc     : {exact_acc:.3f}  ({exact_correct}/{exact_total})")
    print(f"  Fallback acc        : {fallback_acc:.3f}  ({fallback_correct}/{fallback_total})")
    print()
