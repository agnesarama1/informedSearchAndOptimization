"""SAT guest seating: exact Boolean CNF encoding and optional PySAT solve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from itertools import combinations

# Model

@dataclass(frozen=True)
class Seating:
    guests: int
    tables: int
    capacity: int
    genders: tuple[str, ...]
    apart: tuple[tuple[int, int], ...] = ()
    together: tuple[tuple[int, int], ...] = ()
    tolerance: int = 3

    @staticmethod
    def from_json(path: str | Path) -> 'Seating':
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        return Seating(int(raw['guests']), int(raw['tables']), int(raw['capacity']),
                       tuple(raw['genders']), tuple(map(tuple, raw.get('apart', []))),
                       tuple(map(tuple, raw.get('together', []))), int(raw.get('tolerance', 3)))

    def check(self) -> None:
        if self.guests < 1 or self.tables < 1 or self.capacity < 1:
            raise ValueError('positive guest, table and capacity counts required')
        if self.guests != self.tables * self.capacity:
            raise ValueError('seats must equal number of guests')
        if len(self.genders) != self.guests or any(x not in ('M','F') for x in self.genders):
            raise ValueError("genders must be 'M' or 'F', one per guest")
        if self.tolerance < 0:
            raise ValueError('tolerance must be nonnegative')
        for a, b in (*self.apart, *self.together):
            if a == b or not(0 <= a < self.guests and 0 <= b < self.guests):
                raise ValueError('guest pairs must contain different valid zero-based IDs')
        if set(map(frozenset, self.apart)) & set(map(frozenset, self.together)):
            raise ValueError('a pair cannot be both apart and together')

def validate_seating(problem: Seating, allocation: list[list[int]]) -> bool:
    if len(allocation) != problem.tables or any(len(t) != problem.capacity for t in allocation):
        return False
    if sorted(g for table in allocation for g in table) != list(range(problem.guests)):
        return False
    seat = {g: t for t, members in enumerate(allocation) for g in members}
    return (all(seat[a] != seat[b] for a,b in problem.apart)
            and all(seat[a] == seat[b] for a,b in problem.together)
            and all(abs(sum(problem.genders[g] == 'M' for g in members) -
                        sum(problem.genders[g] == 'F' for g in members)) <= problem.tolerance
                    for members in allocation))


# Cnf

class CNF:
    def __init__(self):
        self.count = 0
        self.clauses: list[list[int]] = []

    def new(self) -> int:
        self.count += 1
        return self.count

    def add(self, *literals: int) -> None:
        self.clauses.append(list(literals))

    def at_most(self, xs: list[int], k: int) -> None:
        """Sinz sequential encoding of sum(xs)<=k, including boundary cases."""
        n = len(xs)
        if k < 0:
            self.add()  # empty clause is contradiction
            return
        if k >= n:
            return
        if k == 0:
            for x in xs:
                self.add(-x)
            return
        # S[i,j] = at least j of first i+1 literals are true (one-way).
        # Standard sequential at-most K encoding for i=0..n-2.
        s = [[self.new() for _ in range(k)] for _ in range(n-1)]
        self.add(-xs[0], s[0][0])
        for j in range(1, k):
            self.add(-s[0][j])
        for i in range(1, n-1):
            self.add(-xs[i], s[i][0])
            self.add(-s[i-1][0], s[i][0])
            for j in range(1, k):
                self.add(-xs[i], -s[i-1][j-1], s[i][j])
                self.add(-s[i-1][j], s[i][j])
            self.add(-xs[i], -s[i-1][k-1])
        self.add(-xs[-1], -s[-1][k-1])

    def at_least(self, xs: list[int], k: int) -> None:
        self.at_most([-x for x in xs], len(xs)-k)

    def exactly(self, xs: list[int], k: int) -> None:
        self.at_most(xs, k)
        self.at_least(xs, k)

    def dimacs(self) -> str:
        return f'p cnf {self.count} {len(self.clauses)}\n' + ''.join(
            ' '.join(map(str, clause)) + ' 0\n' for clause in self.clauses)


# Encoding

@dataclass
class Encoding:
    cnf: CNF
    variables: dict[tuple[int,int], int]

    def decode(self, true_literals: set[int], problem: Seating) -> list[list[int]]:
        allocation = [[] for _ in range(problem.tables)]
        for (guest, table), var in self.variables.items():
            if var in true_literals:
                allocation[table].append(guest)
        if not validate_seating(problem, allocation):
            raise ValueError('decoded SAT model fails seating constraints')
        return allocation


def encode(problem: Seating) -> Encoding:
    problem.check()
    c = CNF()
    x = {(g, t): c.new() for g in range(problem.guests) for t in range(problem.tables)}
    for g in range(problem.guests):
        # exactly one table (pairwise encoding efficient for ten tables)
        vs = [x[g,t] for t in range(problem.tables)]
        c.add(*vs)
        for a,b in combinations(vs, 2):
            c.add(-a, -b)
    for t in range(problem.tables):
        c.exactly([x[g,t] for g in range(problem.guests)], problem.capacity)
        males = [x[g,t] for g in range(problem.guests) if problem.genders[g] == 'M']
        # With table capacity C: |M-F|<=delta implies (C-delta)/2 <= M <= (C+delta)/2.
        lower = (problem.capacity - problem.tolerance + 1)//2  # ceil
        upper = (problem.capacity + problem.tolerance)//2
        c.at_least(males, lower)
        c.at_most(males, upper)
        # Female balance is implied by capacity and the male bound.
        # Avoid redundant cardinality constraints (~20% smaller CNF).
    for a,b in problem.apart:
        for t in range(problem.tables):
            c.add(-x[a,t], -x[b,t])
    for a,b in problem.together:
        for t in range(problem.tables):
            c.add(-x[a,t], x[b,t])
            c.add(-x[b,t], x[a,t])
    return Encoding(c, x)


# Solver

def solve(problem: Seating) -> list[list[int]] | None:
    """Use a real SAT solver (PySAT). Install with: pip install -r requirements.txt"""
    try:
        from pysat.solvers import Solver
    except ImportError as exc:
        raise RuntimeError('SAT solving requires python-sat. Run: pip install -r requirements.txt') from exc
    encoding = encode(problem)
    with Solver(name='glucose3', bootstrap_with=encoding.cnf.clauses) as solver:
        if not solver.solve():
            return None
        return encoding.decode(set(x for x in solver.get_model() if x > 0), problem)
