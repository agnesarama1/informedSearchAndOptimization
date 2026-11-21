"""Killer Sudoku CSP: constraints, propagation and MRV backtracking."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

# Model

DIGITS = frozenset(range(1,10))
CELLS = tuple((r,c) for r in range(9) for c in range(9))
Cell = tuple[int,int]
UNITS: tuple[frozenset[Cell], ...] = tuple(
    [frozenset((r,c) for c in range(9)) for r in range(9)] +
    [frozenset((r,c) for r in range(9)) for c in range(9)] +
    [frozenset((r,c) for r in range(br,br+3) for c in range(bc,bc+3))
     for br in range(0,9,3) for bc in range(0,9,3)])
PEERS = {cell: frozenset().union(*(unit - {cell} for unit in UNITS if cell in unit)) for cell in CELLS}


@dataclass(frozen=True)
class Cage:
    total: int
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class KillerPuzzle:
    cages: tuple[Cage, ...]
    givens: tuple[tuple[int,int,int], ...] = ()

    @staticmethod
    def load(path: str | Path) -> 'KillerPuzzle':
        data = json.loads(Path(path).read_text(encoding='utf8'))
        cages = tuple(Cage(int(c['sum']), tuple(tuple(map(int, xy)) for xy in c['cells']))
                      for c in data['cages'])
        givens = tuple((int(r),int(c),int(v)) for r,c,v in data.get('givens', []))
        return KillerPuzzle(cages, givens)

    def check(self) -> None:
        positions = [cell for cage in self.cages for cell in cage.cells]
        if len(positions) != 81 or set(positions) != set(CELLS):
            raise ValueError('cages must partition all 81 cells exactly once')
        for cage in self.cages:
            # Standard Killer Sudoku cages are orthogonally connected.
            cells = set(cage.cells)
            seen: set[Cell] = set()
            stack = [next(iter(cells))] if cells else []
            while stack:
                r, c = stack.pop()
                if (r, c) in seen:
                    continue
                seen.add((r, c))
                stack.extend(pos for pos in ((r+1,c), (r-1,c), (r,c+1), (r,c-1))
                             if pos in cells and pos not in seen)
            if seen != cells:
                raise ValueError('each Killer Sudoku cage must be orthogonally connected')
            k = len(cage.cells)
            if not 1 <= k <= 9 or not sum(range(1,k+1)) <= cage.total <= sum(range(10-k,10)):
                raise ValueError('impossible cage size or sum')
        if len({(r,c) for r,c,_ in self.givens}) != len(self.givens):
            raise ValueError('duplicate given cell')
        if any((r,c) not in CELLS or v not in DIGITS for r,c,v in self.givens):
            raise ValueError('invalid given position or digit')


def validate(puzzle: KillerPuzzle, solution: list[list[int]]) -> bool:
    if len(solution) != 9 or any(len(r)!=9 for r in solution):
        return False
    if any({solution[r][c] for r,c in unit} != DIGITS for unit in UNITS):
        return False
    if any(solution[r][c] != val for r,c,val in puzzle.givens):
        return False
    return all(sum(solution[r][c] for r,c in cage.cells) == cage.total
               and len({solution[r][c] for r,c in cage.cells}) == len(cage.cells)
               for cage in puzzle.cages)


# Constraints

def cage_reduce(domains: dict[Cell,set[int]], cage: Cage) -> bool:
    """Exact cage tuple support filtering via backtracking over domains."""
    cells = sorted(cage.cells, key=lambda pos: len(domains[pos]))
    supported = {pos: set() for pos in cells}
    choices: dict[Cell,int] = {}
    def visit(i: int, left: int, used: set[int]) -> bool:
        if i == len(cells):
            if left != 0:
                return False
            for pos, value in choices.items():
                supported[pos].add(value)
            return True
        pos = cells[i]
        remaining = len(cells)-i-1
        found = False
        for value in domains[pos] - used:
            if value > left:
                continue
            next_unused = sorted(DIGITS - used - {value})
            if len(next_unused) < remaining or sum(next_unused[:remaining]) > left-value:
                continue
            if remaining and sum(next_unused[-remaining:]) < left-value:
                continue
            choices[pos] = value
            if visit(i+1, left-value, used | {value}):
                found = True
        choices.pop(pos,None)
        return found
    if not visit(0, cage.total, set()):
        return False
    for pos in cells:
        domains[pos].intersection_update(supported[pos])
        if not domains[pos]:
            return False
    return True


def propagate(domains: dict[Cell,set[int]], puzzle: KillerPuzzle) -> bool:
    """Fixed point: singleton elimination, hidden singles, cage sum supports."""
    while True:
        before = sum(len(s) for s in domains.values())
        for unit in UNITS:
            fixed = [next(iter(domains[c])) for c in unit if len(domains[c]) == 1]
            if len(set(fixed)) != len(fixed):
                return False
            for c in unit:
                if len(domains[c]) > 1:
                    domains[c].difference_update(fixed)
                    if not domains[c]:
                        return False
            for digit in DIGITS:
                locations = [c for c in unit if digit in domains[c]]
                if not locations:
                    return False
                if len(locations) == 1:
                    domains[locations[0]] = {digit}
        for cage in puzzle.cages:
            if not cage_reduce(domains, cage):
                return False
        after = sum(len(s) for s in domains.values())
        if after == before:
            return True


# Solver

@dataclass
class KillerResult:
    board: list[list[int]] | None
    expanded: int


def solve(puzzle: KillerPuzzle, max_nodes: int = 200_000) -> KillerResult:
    puzzle.check()
    domains = {cell: set(DIGITS) for cell in CELLS}
    for r,c,v in puzzle.givens:
        domains[(r,c)] = {v}
    expanded = 0
    def search(d: dict[Cell,set[int]]) -> dict[Cell,set[int]] | None:
        nonlocal expanded
        if not propagate(d, puzzle):
            return None
        if all(len(x)==1 for x in d.values()):
            return d
        if expanded >= max_nodes:
            raise RuntimeError(f'CSP expansion limit reached: {max_nodes}')
        expanded += 1
        cell = min((c for c in CELLS if len(d[c]) > 1),
                   key=lambda c:(len(d[c]), -sum(len(d[p]) == 2 for p in PEERS[c])))
        for value in sorted(d[cell]):
            next_d = {pos: values.copy() for pos, values in d.items()}
            next_d[cell] = {value}
            answer = search(next_d)
            if answer is not None:
                return answer
        return None
    found = search(domains)
    board = [[next(iter(found[(r,c)])) for c in range(9)] for r in range(9)] if found else None
    if board is not None and not validate(puzzle,board):
        raise AssertionError('internal CSP solution failed validation')
    return KillerResult(board,expanded)


def count_solutions(puzzle: KillerPuzzle, limit: int = 2, max_nodes: int = 200_000) -> int:
    """Count solutions up to `limit` (limit=2 proves the puzzle is unique)."""
    puzzle.check()
    domains = {cell: set(DIGITS) for cell in CELLS}
    for r,c,v in puzzle.givens:
        domains[(r,c)] = {v}
    found = expanded = 0
    def search(d: dict[Cell,set[int]]) -> None:
        nonlocal found, expanded
        if found >= limit or not propagate(d, puzzle):
            return
        if all(len(x)==1 for x in d.values()):
            found += 1
            return
        expanded += 1
        if expanded > max_nodes:
            raise RuntimeError(f'CSP expansion limit reached: {max_nodes}')
        cell = min((c for c in CELLS if len(d[c]) > 1), key=lambda c: len(d[c]))
        for value in sorted(d[cell]):
            next_d = {pos: values.copy() for pos, values in d.items()}
            next_d[cell] = {value}
            search(next_d)
    search(domains)
    return found
