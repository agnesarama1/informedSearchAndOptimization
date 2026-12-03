"""Command line launcher for Artificial Intelligence 2026 - Assignment 2."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from ai_optimization.blocked_n_queens import HEURISTICS, parse_asp, solve_astar, asp_output, validate_solution
from ai_optimization.guest_seating import Seating, encode, solve as solve_sat
from ai_optimization.killer_sudoku import KillerPuzzle, solve as solve_killer
from ai_optimization.torso_decomposition import Graph, hill_climb, neuroevolution, archive_front, hypervolume, submission


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Artificial Intelligence - Assignment 2')
    sub=parser.add_subparsers(dest='problem',required=True)
    queens=sub.add_parser('queens',help='Blocked N-Queens A* with heuristics')
    queens.add_argument('instance',type=Path)
    queens.add_argument('--heuristic',choices=[*HEURISTICS,'all'],default='all')
    queens.add_argument('--max-expanded',type=int,default=20000)
    sat=sub.add_parser('sat',help='SAT CNF for guest seating, optionally solve')
    sat.add_argument('instance',type=Path)
    sat.add_argument('--output',type=Path,default=Path('seating.cnf'))
    sat.add_argument('--solve',action='store_true')
    sudoku=sub.add_parser('sudoku',help='Killer Sudoku constraint programming')
    sudoku.add_argument('instance',type=Path)
    sudoku.add_argument('--max-nodes',type=int,default=200000)
    torso=sub.add_parser('torso',help='ESA torso Hill Climbing / neural evolution')
    torso.add_argument('graph',type=Path)
    torso.add_argument('--algorithm',choices=['hill','neuro','both'],default='both')
    torso.add_argument('--steps',type=int,default=250)
    torso.add_argument('--restarts',type=int,default=3)
    torso.add_argument('--neuro-variant', choices=['static', 'dynamic'], default='static',
                       help='rank once or update neural rankings after each elimination')
    torso.add_argument('--neuro-progress', action='store_true',
                       help='print Neuroevolution statistics after each generation')
    torso.add_argument('--generations',type=int,default=20)
    torso.add_argument('--population',type=int,default=12)
    torso.add_argument('--seed',type=int,default=42)
    torso.add_argument('--problem-id',choices=['small-graph','medium-graph','large-graph'],default='small-graph')
    torso.add_argument('--output',type=Path,default=Path('torso_submission.json'))
    args=parser.parse_args(argv)
    if args.problem == 'queens':
        instance=parse_asp(args.instance)
        names=HEURISTICS if args.heuristic=='all' else (args.heuristic,)
        for name in names:
            try:
                result=solve_astar(instance,name,args.max_expanded)
            except RuntimeError as exc:
                print(f'Heuristic: {name}; {exc}')
                continue
            print(f'Heuristic: {name}; expanded={result.expanded}, generated={result.generated}, pruned={result.pruned}')
            if result.placement is None:
                print('UNSAT (no valid placement)')
            else:
                assert validate_solution(instance,result.placement)
                print(asp_output(result.placement))
    elif args.problem == 'sat':
        instance=Seating.from_json(args.instance)
        encoding=encode(instance)
        args.output.write_text(encoding.cnf.dimacs(),encoding='utf8')
        print(f'SAT CNF: {encoding.cnf.count} variables, {len(encoding.cnf.clauses)} clauses -> {args.output}')
        if args.solve:
            allocation=solve_sat(instance)
            if allocation is None:
                print('UNSAT')
            else:
                print('SAT')
                for t,guests in enumerate(allocation,1):
                    print(f'Table {t}: {[g+1 for g in sorted(guests)]}')
    elif args.problem == 'sudoku':
        instance=KillerPuzzle.load(args.instance)
        result=solve_killer(instance,args.max_nodes)
        print(f'CSP expanded: {result.expanded}')
        if result.board is None:
            print('UNSAT')
        else:
            for row in result.board:
                print(' '.join(map(str,row)))
    else:
        graph=Graph.load(args.graph)
        archive={}
        if args.algorithm in ('hill','both'):
            perm,score=hill_climb(graph,args.steps,args.restarts,args.seed,archive=archive)
            print(f'Hill climbing best-permutation ESA score={-score:.0f}')
        if args.algorithm in ('neuro','both'):
            def report_progress(update):
                print(f'Neuroevolution {args.neuro_variant} generation={update.generation} '
                      f'best_fitness={update.best_fitness} unique_permutations={update.unique_permutations} '
                      f'genome_cache_hits={update.genome_cache_hits} '
                      f'permutation_cache_hits={update.permutation_cache_hits} '
                      f'penalized_permutations={update.penalized_permutations} '
                      f'elapsed_seconds={update.elapsed_seconds:.6f}', flush=True)

            _,score=neuroevolution(graph,args.generations,args.population,args.seed,
                                  archive=archive, variant=args.neuro_variant,
                                  progress=report_progress if args.neuro_progress else None)
            print(f'Neuroevolution best-permutation ESA score={-score:.0f}')
        front=archive_front(graph,archive)
        hv=hypervolume([(p.size,p.width) for p in front],graph.n)
        print(f"Final Hypervolume: {hv}")
        print(f"Final ESA score: {-hv}")
        data=submission(front,args.problem_id)
        args.output.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
        print('Non-dominated solutions (size, width, algorithm):')
        for entry in front:
            print(f'{entry.size:>5} {entry.width:>5} {entry.algorithm:>8}')
        print(f'Exported {len(front)} vectors -> {args.output}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
