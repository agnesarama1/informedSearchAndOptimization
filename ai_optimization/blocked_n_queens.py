"""Blocked N-Queens: board validation, four heuristics (one admissible) and A* search."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
import re

# Model

@dataclass(frozen=True)
class QueenProblem:
    n: int
    blocked: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self):
        if self.n < 1:
            raise ValueError('n must be positive')
        if any(not (0 <= r < self.n and 0 <= c < self.n) for r, c in self.blocked):
            raise ValueError('blocked coordinates outside board')

def legal_columns(problem: QueenProblem, state: tuple[int, ...], row: int | None = None) -> list[int]:
    if row is None:
        row = len(state)
    used = set(state)
    return [c for c in range(problem.n)
            if (row, c) not in problem.blocked and c not in used
            and all(abs(c - prev) != abs(row - r) for r, prev in enumerate(state))]


def forward_feasible(problem: QueenProblem, state: tuple[int, ...]) -> bool:
    """Necessary (not sufficient) condition: every remaining row has a legal square."""
    return all(legal_columns(problem, state, row) for row in range(len(state), problem.n))

def validate_solution(problem: QueenProblem, placement: tuple[int, ...]) -> bool:
    return (len(placement) == problem.n and len(set(placement)) == problem.n
            and all(0 <= c < problem.n and (r, c) not in problem.blocked
                    for r, c in enumerate(placement))
            and all(abs(placement[i] - placement[j]) != j - i
                    for i in range(problem.n) for j in range(i + 1, problem.n)))


# Heuristics

HEURISTICS = ('remaining', 'blocked_pressure', 'domain_pressure', 'admissible_matching')


def _has_perfect_matching(problem: QueenProblem, state: tuple[int, ...]) -> bool:
    """Relaxed problem: remaining rows must get distinct free columns (like rooks).

    Allowed squares: not blocked, column unused, not attacked diagonally by a
    placed queen. Diagonal conflicts between *future* queens are ignored, so
    this is a relaxation: if even it has no solution, the real state has none.
    """
    rows = range(len(state), problem.n)
    options = {r: legal_columns(problem, state, r) for r in rows}
    match_col: dict[int, int] = {}   # column -> row

    def augment(row: int, seen: set[int]) -> bool:
        for col in options[row]:
            if col in seen:
                continue
            seen.add(col)
            if col not in match_col or augment(match_col[col], seen):
                match_col[col] = row
                return True
        return False

    return all(augment(r, set()) for r in sorted(rows, key=lambda r: len(options[r])))


def heuristic(problem: QueenProblem, state: tuple[int, ...], name: str) -> float:
    missing = problem.n - len(state)
    if name == 'remaining':
        return float(missing)
    if name == 'blocked_pressure':
        blocked_future = sum((r, c) in problem.blocked
                             for r in range(len(state), problem.n) for c in range(problem.n))
        return missing + blocked_future / max(1, problem.n)
    if name == 'domain_pressure':
        candidate_counts = [len(legal_columns(problem, state, r)) for r in range(len(state), problem.n)]
        return missing + sum((problem.n - x) / problem.n for x in candidate_counts)
    if name == 'admissible_matching':
        # Built from what heuristics #2/#3 measure (blocked squares and remaining
        # options per row), keeping only the part that never overestimates:
        # h = N - k if the relaxed rook matching exists, otherwise infinity.
        return float(missing) if _has_perfect_matching(problem, state) else float('inf')
    raise ValueError(f'unknown heuristic {name!r}')


# Astar

@dataclass
class QueenResult:
    placement: tuple[int, ...] | None
    expanded: int
    generated: int
    heuristic: str
    pruned: int = 0


def solve_astar(problem: QueenProblem, heuristic_name: str = 'remaining', max_expanded: int = 500_000) -> QueenResult:
    if heuristic_name not in HEURISTICS:
        raise ValueError('unknown heuristic')
    sequence = count()
    # An A* heap with f=g+h; secondary tie-break uses most-constrained
    # continuation to improve performance without misrepresenting h.
    queue: list[tuple[float, float, int, tuple[int, ...]]] = []
    heappush(queue, (heuristic(problem, (), heuristic_name), 0, next(sequence), ()))
    expanded = generated = pruned = 0
    while queue:
        _, _, _, state = heappop(queue)
        if len(state) == problem.n:
            return QueenResult(state, expanded, generated, heuristic_name, pruned)
        if expanded >= max_expanded:
            raise RuntimeError(f'A* node expansion limit reached: {max_expanded}')
        expanded += 1
        options = legal_columns(problem, state)
        children = []
        for col in options:
            child = state + (col,)
            if forward_feasible(problem, child):
                children.append(child)
        # Prefer child having fewer options for the immediately following row
        # when f ties (search ordering only).
        children.sort(key=lambda x: len(legal_columns(problem, x)) if len(x) < problem.n else 0)
        for child in children:
            g = len(child)
            h = heuristic(problem, child, heuristic_name)
            if h == float('inf'):
                pruned += 1      # proven dead end, never enters the open list
                continue
            heappush(queue, (g+h, -g, next(sequence), child))
            generated += 1
    return QueenResult(None, expanded, generated, heuristic_name, pruned)


# Io

def parse_asp(path: str | Path) -> QueenProblem:
    """Official ASP input: num(1)..num(N), block(row,col), 1-based."""
    text = Path(path).read_text(encoding='utf-8')
    text = '\n'.join(line.split('%')[0] for line in text.splitlines())
    nums = {int(x) for x in re.findall(r'\bnum\s*\(\s*(\d+)\s*\)\s*\.', text)}
    if not nums or nums != set(range(1, max(nums) + 1)):
        raise ValueError('num(i) must enumerate 1..N')
    n = max(nums)
    blocked = frozenset((int(r)-1, int(c)-1)
                        for r, c in re.findall(r'\bblock\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*\.', text))
    return QueenProblem(n, blocked)

def asp_output(placement: tuple[int, ...]) -> str:
    return '\n'.join(f'queen({r+1},{c+1}).' for r, c in enumerate(placement))
