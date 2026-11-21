"""Tests for ESA Torso objectives and optimization methods."""
import unittest
from pathlib import Path

from ai_optimization.torso_decomposition import (Graph, elimination_outdegrees, widths_for_thresholds, min_degree_order, quality,
    evaluate, hill_climb, neural_order, neuroevolution, pareto_front, submission, WEIGHTS)

ROOT = Path(__file__).resolve().parents[1]

class TestTorso(unittest.TestCase):
    def setUp(self):
        self.graph=Graph.load(ROOT/'examples/torso_example.gr')

    def test_fill_in_outdegrees(self):
        # On path 0-1-2, eliminating middle first adds the edge 0-2.
        graph=Graph(3,frozenset({(0,1),(1,2)}))
        self.assertEqual(elimination_outdegrees(graph,(1,0,2)),[2,1,0])
        self.assertEqual(evaluate(graph,(1,0,2),1),(2,1))
        self.assertEqual(evaluate(graph,(1,0,2),0),(3,2))

    def test_esa_example(self):
        perm=(0,1,2,4,5,3,6,8,9,7)
        self.assertEqual(evaluate(self.graph,perm,6),(4,2))

    def test_hill_is_nonworse_than_start(self):
        baseline=widths_for_thresholds(self.graph,tuple(range(self.graph.n)))
        from ai_optimization.torso_decomposition import quality
        perm,score=hill_climb(self.graph,steps=30,restarts=2,seed=9)
        self.assertEqual(set(perm),set(range(self.graph.n)))
        self.assertGreaterEqual(score,quality(baseline))

    def test_neuroevolution_is_deterministic_and_valid(self):
        a=neuroevolution(self.graph,generations=2,population=4,seed=5)
        b=neuroevolution(self.graph,generations=2,population=4,seed=5)
        self.assertEqual(a,b)
        self.assertEqual(set(a[0]),set(range(self.graph.n)))
        self.assertEqual(len(neural_order(self.graph,[0.0]*WEIGHTS)),self.graph.n)

    def test_front_pareto_and_export(self):
        hill,_=hill_climb(self.graph,steps=15,restarts=2)
        neuro,_=neuroevolution(self.graph,generations=1,population=4)
        front=pareto_front(self.graph,[('hill',hill),('neuro',neuro)])
        self.assertTrue(1<=len(front)<=20)
        for x in front:
            self.assertEqual(evaluate(self.graph,x.permutation,x.threshold),(x.size,x.width))
            self.assertFalse(any(y.size>=x.size and y.width<=x.width and y!=x for y in front))
        record=submission(front,'small-graph')
        self.assertEqual(record[0]['challenge'],'spoc-3-torso-decompositions')
        self.assertEqual(len(record[0]['decisionVector'][0]),self.graph.n+1)

    def test_min_degree_is_valid_and_good(self):
        order=min_degree_order(self.graph)
        self.assertEqual(sorted(order),list(range(self.graph.n)))
        identity=quality(widths_for_thresholds(self.graph,tuple(range(self.graph.n))))
        self.assertGreaterEqual(quality(widths_for_thresholds(self.graph,order)),identity)

    def test_hill_never_worse_than_min_degree(self):
        start=quality(widths_for_thresholds(self.graph,min_degree_order(self.graph)))
        _,score=hill_climb(self.graph,steps=20,restarts=2,seed=3)
        self.assertGreaterEqual(score,start)

    def test_invalid_perm(self):
        with self.assertRaises(ValueError):
            elimination_outdegrees(self.graph,tuple([0]*self.graph.n))
