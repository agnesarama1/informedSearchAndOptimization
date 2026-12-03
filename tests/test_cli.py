"""End-to-end smoke tests of the four CLI commands."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from main import main

ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def run_cli(self, *args: str) -> str:
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(list(args)), 0)
        return out.getvalue()

    def test_queens_cli(self):
        output = self.run_cli('queens', str(ROOT / 'examples/blocked_4.asp'))
        self.assertIn('queen(1,3)', output)

    def test_sat_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = str(Path(temp) / 'seating.cnf')
            self.run_cli('sat', str(ROOT / 'examples/seating_100.json'), '--output', destination)
            self.assertTrue(Path(destination).read_text().startswith('p cnf'))

    def test_sudoku_cli(self):
        output = self.run_cli('sudoku', str(ROOT / 'examples/killer_sample.json'))
        self.assertIn('5 3 4 6 7 8 9 1 2', output)

    def test_torso_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = str(Path(temp) / 'submission.json')
            output = self.run_cli('torso', str(ROOT / 'examples/torso_example.gr'),
                                  '--steps', '4', '--generations', '1',
                                  '--population', '4', '--output', destination)
            self.assertIn('Non-dominated solutions', output)
            self.assertIn('Final ESA score: -', output)
            self.assertTrue(Path(destination).exists())

    def test_torso_dynamic_cli_progress_and_output(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'dynamic.json'
            output = self.run_cli(
                'torso', str(ROOT / 'examples/torso_example.gr'),
                '--algorithm', 'neuro', '--neuro-variant', 'dynamic', '--neuro-progress',
                '--generations', '0', '--population', '4', '--output', str(destination),
            )
            self.assertIn('Neuroevolution dynamic generation=0 best_fitness=', output)
            self.assertIn('unique_permutations=', output)
            self.assertIn('genome_cache_hits=', output)
            self.assertIn('permutation_cache_hits=', output)
            self.assertIn('elapsed_seconds=', output)
            self.assertIn('Final ESA score: -', output)
            self.assertTrue(destination.exists())
