"""Tests for ESA Torso objectives and optimization methods."""
import unittest
from pathlib import Path

from ai_optimization.torso_decomposition import (Graph, elimination_outdegrees, widths_for_thresholds, min_degree_order, quality,
    evaluate, hill_climb, neural_order, neuroevolution, pareto_front, submission, WEIGHTS,
    hypervolume, penalized_widths, select_points, esa_evaluate, archive_front)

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

    def test_hypervolume_known(self):
        self.assertEqual(hypervolume([(1357,20)],1357),1814309)
        self.assertEqual(hypervolume([(3,2),(2,1),(1,0),(2,2)],3),6)

    def test_penalty_before_threshold(self):
        self.assertEqual(penalized_widths([501,2,0]),[501,501,501])
        g=Graph(503,frozenset((0,v) for v in range(1,503)))
        self.assertEqual(esa_evaluate(g,tuple(range(503)),502),(1,501))
        self.assertEqual(penalized_widths([500,0]),[500,0])

    def test_selection_and_archive(self):
        points=[(i,i-1) for i in range(1,41)]
        chosen=select_points(points,40)
        self.assertEqual(len(chosen),20)
        self.assertLessEqual(hypervolume(chosen,40),hypervolume(points,40))
        archive={}
        _,score=hill_climb(self.graph,steps=5,restarts=2,archive=archive)
        front=archive_front(self.graph,archive)
        self.assertGreaterEqual(hypervolume([(p.size,p.width) for p in front],self.graph.n),score)

    def test_easy_min_degree_target(self):
        graph=Graph.load(ROOT/'examples/easy.gr')
        perm,score=hill_climb(graph,steps=0,restarts=1)
        self.assertGreaterEqual(score,1_000_000)
        front=pareto_front(graph,[('hill',perm)])
        self.assertEqual(score,hypervolume([(p.size,p.width) for p in front],graph.n))
