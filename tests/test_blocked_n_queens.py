"""Tests for A* Blocked N-Queens and its admissible heuristic."""
import unittest
from pathlib import Path

from ai_optimization.blocked_n_queens import HEURISTICS, QueenProblem, parse_asp, solve_astar, validate_solution, heuristic

ROOT = Path(__file__).resolve().parents[1]

class TestQueens(unittest.TestCase):
    def test_official_example(self):
        p=parse_asp(ROOT/'examples/blocked_4.asp')
        self.assertEqual(p.n,4)
        for h in HEURISTICS:
            solution=solve_astar(p,h)
            self.assertIsNotNone(solution.placement)
            self.assertTrue(validate_solution(p,solution.placement))

    def test_unsat(self):
        self.assertIsNone(solve_astar(QueenProblem(2)).placement)
        self.assertIsNone(solve_astar(QueenProblem(4,frozenset((0,c) for c in range(4)))).placement)

    def test_admissible_exact_cost_for_solvable_partial(self):
        p=QueenProblem(4)
        for state in [(),(1,),(1,3)]:
            self.assertEqual(heuristic(p,state,'remaining'),4-len(state))

    def test_matching_detects_dead_end(self):
        # Rows 2 and 3 can only use column 0 -> no distinct columns -> h = inf.
        blocked=frozenset((r,c) for r in (2,3) for c in range(1,4))
        p=QueenProblem(4,blocked)
        self.assertEqual(heuristic(p,(),'admissible_matching'),float('inf'))
        self.assertIsNone(solve_astar(p,'admissible_matching').placement)

    def test_matching_is_admissible(self):
        # Never above the true remaining cost (N-k) on any state A* reaches
        # that still has a solution.
        p=parse_asp(ROOT/'examples/blocked_20.asp')
        sol=solve_astar(p,'remaining').placement
        for k in range(p.n+1):
            self.assertLessEqual(heuristic(p,sol[:k],'admissible_matching'),p.n-k)

    def test_matching_not_worse_than_remaining(self):
        p=parse_asp(ROOT/'examples/blocked_20.asp')
        a=solve_astar(p,'remaining'); b=solve_astar(p,'admissible_matching')
        self.assertTrue(validate_solution(p,b.placement))
        self.assertLessEqual(b.expanded,a.expanded)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            QueenProblem(4,frozenset({(4,1)}))
