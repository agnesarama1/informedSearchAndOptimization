"""Tests for A* Blocked N-Queens and its admissible heuristic."""
import unittest
from pathlib import Path

from ai_optimization.blocked_n_queens import QueenProblem, parse_asp, solve_astar, validate_solution, heuristic

ROOT = Path(__file__).resolve().parents[1]

class TestQueens(unittest.TestCase):
    def test_official_example(self):
        p=parse_asp(ROOT/'examples/blocked_4.asp')
        self.assertEqual(p.n,4)
        for h in ('remaining','blocked_pressure','domain_pressure'):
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

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            QueenProblem(4,frozenset({(4,1)}))
