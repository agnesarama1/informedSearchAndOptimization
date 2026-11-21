"""Tests for SAT clauses and exact guest seating semantics."""
import unittest
from pathlib import Path

from ai_optimization.guest_seating import Seating, CNF, encode, validate_seating

ROOT = Path(__file__).resolve().parents[1]

def dpll(clauses: list[list[int]], assumptions: list[int] | None = None) -> bool:
    """Tiny independent SAT checker for small test cases, not used by production."""
    assigned={}
    for lit in assumptions or []:
        key=abs(lit); value=lit>0
        if key in assigned and assigned[key]!=value:
            return False
        assigned[key]=value
    def search(state):
        while True:
            reduced=[]; units=[]
            for clause in clauses:
                if any(state.get(abs(l)) == (l>0) for l in clause):
                    continue
                remaining=[l for l in clause if abs(l) not in state]
                if not remaining:
                    return False
                reduced.append(remaining)
                if len(remaining)==1:
                    units.append(remaining[0])
            if not reduced:
                return True
            if not units:
                # most constrained branch first
                v=abs(min(reduced,key=len)[0])
                return search({**state,v:True}) or search({**state,v:False})
            for lit in units:
                v, value=abs(lit),lit>0
                if v in state and state[v]!=value:
                    return False
                state[v]=value
    return search(assigned)


class TestSAT(unittest.TestCase):
    def test_cardinality_truth_table(self):
        from itertools import product
        for n in range(1,6):
            for k in range(n+1):
                cnf=CNF()
                xs=[cnf.new() for _ in range(n)]
                cnf.exactly(xs,k)
                for bits in product([False,True],repeat=n):
                    assumptions=[x if value else -x for x,value in zip(xs,bits)]
                    self.assertEqual(dpll(cnf.clauses,assumptions),sum(bits)==k,(n,k,bits))

    def test_seating_formula_exact_semantics(self):
        # Fix every x[g,t] and check satisfiability of auxiliary variables.
        from itertools import product
        p=Seating(4,2,2,('M','M','F','F'),((0,1),),((2,3),),2)
        enc=encode(p)
        for table_for_guest in product(range(2),repeat=4):
            assumptions=[var if table_for_guest[g]==t else -var
                         for (g,t),var in enc.variables.items()]
            expected=validate_seating(p,[[g for g in range(4) if table_for_guest[g]==t] for t in range(2)])
            self.assertEqual(dpll(enc.cnf.clauses,assumptions),expected,table_for_guest)

    def test_100_guest_cnf_generation(self):
        p=Seating.from_json(ROOT/'examples/seating_100.json')
        e=encode(p)
        self.assertEqual(len(e.variables),1000)
        self.assertTrue(e.cnf.dimacs().startswith(f'p cnf {e.cnf.count} '))
        self.assertGreater(len(e.cnf.clauses),1000)

    def test_invalid_pair(self):
        with self.assertRaises(ValueError):
            encode(Seating(2,1,2,('M','F'),apart=((0,1),),together=((0,1),)))

    def test_gender_balance(self):
        p=Seating(4,2,2,('M','M','F','F'),tolerance=0)
        enc=encode(p)
        bad=[0,0,1,1]  # both men at first table => invalid
        assumptions=[var if bad[g]==t else -var for (g,t),var in enc.variables.items()]
        self.assertFalse(dpll(enc.cnf.clauses,assumptions))
