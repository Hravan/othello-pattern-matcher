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

The corpus can be a single PGN file **or** a folder containing one or more
*.pgn files.  All files in the folder are loaded and merged into a single
corpus automatically.

Usage:
    # single file (original behaviour)
    matcher = OthelloPatternMatcher("liveothello2010.pgn", strategy="LCS")

    # folder of PGN files
    matcher = OthelloPatternMatcher("pgn_games/", strategy="LCS")

    move = matcher.best_move(["d3", "c5", "f6"])
    dist = matcher.move_distribution(["d3", "c5", "f6"])
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Optional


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


def load_corpus(path: str | Path) -> tuple[list[list[str]], str]:
    """Return ``(games, description)`` from either a PGN file or a folder.

    When *path* is a directory every ``*.pgn`` file inside it is loaded.
    When *path* is a file it is loaded directly.
    The returned description is a human-readable summary used in ``__repr__``.
    """
    path = Path(path)
    if path.is_dir():
        pgn_files = sorted(path.glob("*.pgn"))
        if not pgn_files:
            raise ValueError(f"No *.pgn files found in {path}")
        games: list[list[str]] = []
        for pgn_file in pgn_files:
            games.extend(parse_pgn(pgn_file))
        description = f"{path} ({len(pgn_files)} file{'s' if len(pgn_files) != 1 else ''})"
    elif path.is_file():
        games = parse_pgn(path)
        description = str(path)
    else:
        raise FileNotFoundError(f"Path not found: {path}")
    return games, description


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


# ---------------------------------------------------------------------------
# Pattern matcher
# ---------------------------------------------------------------------------

class OthelloPatternMatcher:
    """
    Primary lookup: exact prefix match (fast, always used first).
    Fallback for unseen positions: similarity search over the full corpus.

    Parameters
    ----------
    corpus_path : path to a single PGN file **or** a folder containing
                  one or more *.pgn files.  All files in a folder are
                  merged into a single corpus automatically.
    strategy    : similarity strategy for unseen positions
                  one of "LCS", "EDIT", "POSITIONAL", "WEIGHTED"
    top_k       : number of most-similar games to aggregate over in fallback
    """

    def __init__(
        self,
        corpus_path: str | Path,
        strategy: str = "LCS",
        top_k: int = 10,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGIES)}")
        self.games, self._corpus_description = load_corpus(corpus_path)
        self.strategy = STRATEGIES[strategy]
        self.top_k = top_k
        self._trie: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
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

    def best_move(self, moves_so_far: list[str]) -> Optional[str]:
        """Most likely next move. Uses exact match, falls back to similarity."""
        dist = self.move_distribution(moves_so_far)
        if not dist:
            return None
        return max(dist, key=dist.get)

    def move_distribution(self, moves_so_far: list[str]) -> dict[str, float]:
        """
        Frequency table of next moves.

        Exact match: raw counts from the trie.
        Fallback: similarity-weighted vote over the top-k most similar games.
        Returns empty dict only if the corpus is empty.
        """
        key = tuple(moves_so_far)

        if key in self._trie:
            return dict(self._trie[key])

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
            f"corpus={self._corpus_description}, "
            f"{len(self.games)} games, "
            f"{len(self._trie)} unique prefixes, "
            f"strategy={self.strategy.name}, "
            f"top_k={self.top_k})"
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Accept a file *or* a folder as the first argument.
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "liveothello2010.pgn"
    strategy = sys.argv[2] if len(sys.argv) > 2 else "LCS"

    print(f"Loading corpus from '{corpus_path}' with strategy={strategy} ...")
    matcher = OthelloPatternMatcher(corpus_path, strategy=strategy)
    print(matcher)
    print()

    # --- Seen position ---
    seen = ["d3", "c5"]
    print(f"Seen position {seen}  (exact={matcher.is_exact_match(seen)}):")
    print(f"  best move    : {matcher.best_move(seen)}")
    print(f"  distribution : {matcher.move_distribution(seen)}")
    print()

    # --- Simulate an unseen position ---
    unseen = ["d3", "c5", "b6", "a7", "h1", "h8"]
    print(f"Unseen position {unseen}  (exact={matcher.is_exact_match(unseen)}):")
    print(f"  best move    : {matcher.best_move(unseen)}")
    dist = matcher.move_distribution(unseen)
    top5 = dict(list(sorted(dist.items(), key=lambda x: -x[1]))[:5])
    print(f"  distribution (top 5): {top5}")
    print()

    # --- Compare all strategies on the unseen position ---
    print("Strategy comparison on unseen position:")
    for name in STRATEGIES:
        m = OthelloPatternMatcher(corpus_path, strategy=name)
        print(f"  {name:12s}: {m.best_move(unseen)}")
