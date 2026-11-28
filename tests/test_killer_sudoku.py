"""Tests for Killer Sudoku CSP propagation and solving."""
import unittest
from pathlib import Path

from ai_optimization.killer_sudoku import KillerPuzzle, Cage, count_solutions, solve as solve_sudoku, validate as sudoku_valid

ROOT = Path(__file__).resolve().parents[1]

class TestKiller(unittest.TestCase):
    def test_sample_solves(self):
        puzzle=KillerPuzzle.load(ROOT/'examples/killer_sample.json')
        result=solve_sudoku(puzzle)
        self.assertIsNotNone(result.board)
        self.assertTrue(sudoku_valid(puzzle,result.board))
        self.assertGreater(len(puzzle.cages),1)

    def test_no_givens(self):
        puzzle=KillerPuzzle.load(ROOT/'examples/killer_sample.json')
        puzzle=KillerPuzzle(puzzle.cages)
        result=solve_sudoku(puzzle,max_nodes=5000)
        self.assertIsNotNone(result.board)
        self.assertTrue(sudoku_valid(puzzle,result.board))

    def test_real_killer_needs_search(self):
        # Real Killer Sudoku: only cages, no givens, exactly one solution,
        # and propagation alone is not enough (backtracking is used).
        puzzle=KillerPuzzle.load(ROOT/'examples/killer_hard.json')
        self.assertEqual(puzzle.givens,())
        self.assertEqual(count_solutions(puzzle,limit=2),1)
        result=solve_sudoku(puzzle)
        self.assertTrue(sudoku_valid(puzzle,result.board))
        self.assertGreater(result.expanded,0)

    def test_sudoku_com_puzzle(self):
        # Puzzle transcribed from sudoku.com/killer: unique with and without givens.
        puzzle=KillerPuzzle.load(ROOT/'examples/killer_sudoku_com.json')
        self.assertEqual(count_solutions(puzzle,limit=2),1)
        result=solve_sudoku(puzzle)
        self.assertTrue(sudoku_valid(puzzle,result.board))
        cages_only=KillerPuzzle(puzzle.cages)
        self.assertEqual(count_solutions(cages_only,limit=2),1)
        self.assertEqual(solve_sudoku(cages_only).board,result.board)

    def test_contradictory_givens(self):
        p=KillerPuzzle.load(ROOT/'examples/killer_sample.json')
        p=KillerPuzzle(p.cages,((0,0,5),(0,1,5)))
        self.assertIsNone(solve_sudoku(p).board)

    def test_invalid_cages(self):
        with self.assertRaises(ValueError):
            KillerPuzzle((Cage(1,((0,0),)),)).check()
