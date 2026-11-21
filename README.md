# Informed Search and Optimization — AI Assignment 2

Implementation of the four problems in [Detyra 2 – Artificial Intelligence 2026](https://github.com/adrianymeri/Artificial-Intelligence-2026/blob/main/Detyra2.md).

**Qëllimi:** zgjidhje të sakta, kod i lexueshëm dhe testet që e verifikojnë. Nuk përdorim framework ose abstraksione të panevojshme.

## Struktura

```text
informedSearchAndOptimization/
├── main.py                         # Një CLI për të katër detyrat
├── ai_optimization/
│   ├── blocked_n_queens.py          # Modeli, 3 heuristika, A*, validimi
│   ├── guest_seating.py             # Modeli, SAT formula/CNF, PySAT solver
│   ├── killer_sudoku.py             # Kufizimet, CSP + MRV + propagation
│   └── torso_decomposition.py       # Grafi, objektivi, Hill Climbing, neuroevolution, Pareto
├── examples/                       # Instancat hyrëse që mund të ekzekutohen
├── tests/                          # Teste të ndara sipas problemit
└── requirements.txt
```

**Pse një modul për detyrë?** Katër detyra, katër module. Brenda secilit janë ndarë funksionet sipas përgjegjësisë (`Model`, `Algorithm`, `Validation`) për lehtësi leximi. Nëse rritet kompleksiteti, mund të ndahen në më shumë fajlla; për momentin s'ka nevojë.

## Instalimi

Kërkon Python **3.10+**. Nga root i projektit:

```bash
cd /Users/agnesarama/Workspace/informedSearchAndOptimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # vetëm PySAT për opsionin --solve
python3 -m unittest discover -s tests -v
```

Tre detyrat e tjera dhe gjenerimi i formulës SAT funksionojnë edhe pa instaluar paketa të jashtme. `python-sat` nevojitet për **ekzekutimin** e solver-it SAT (`--solve`), jo për formulën.

## 1. Blocked N-Queens — A*

```bash
python3 main.py queens examples/blocked_4.asp --heuristic all
python3 main.py queens examples/blocked_20.asp --heuristic all
# ose: --heuristic remaining|blocked_pressure|domain_pressure|admissible_matching
```

- **Gjendja:** `state=(c0,c1,...)`, ku indeksi është rreshti dhe vlera është kolona.
- **Lëvizja:** vendos një mbretëreshë në rreshtin pasues, në kolonë të lirë dhe pa konflikt.
- **Kostoja:** `g(state) = numri i mbretëreshave të vendosura`, me kosto 1 për lëvizje.
- **Tri heuristikat:** (1) `remaining` (`N - placed`), (2) `blocked_pressure` (penalitet për katrorët e bllokuar në rreshtat e mbetur), (3) `domain_pressure` (penalitet për rreshtat me pak alternativa).
- **Rezultatet** (`examples/blocked_20.asp`, `--heuristic all`):

  | Heuristika | Expanded | Pruned | Admissible? |
  |---|---|---|---|
  | `remaining` | 167 | 0 | Po (trivial) |
  | `blocked_pressure` | 167 | 0 | Jo |
  | `domain_pressure` | > 20 000 (limit) | 0 | Jo |
  | `admissible_matching` | **132** | **26** | **Po** |

- **Çka tregojnë rezultatet:** `blocked_pressure` nuk ndryshon asgjë, sepse penaliteti është pothuajse i njëjtë për të gjithë fëmijët. `domain_pressure` mbivlerëson: nyjet më të thella marrin penalitet më të madh, prandaj A* kthehet në kërkim gati *breadth-first* dhe shpërthen.
- **Heuristika admissible e propozuar — `admissible_matching`:** merr nga #2/#3 vetëm pjesën që nuk mbivlerëson kurrë. Problemi relaksohet në *rooks*: çdo rresht i mbetur duhet të marrë një kolonë të ndryshme, në katror të pabllokuar dhe pa sulm diagonal nga mbretëreshat e vendosura (konfliktet diagonale mes mbretëreshave të ardhshme injorohen). Nëse ky *bipartite matching* nuk ekziston, `h = ∞` (gjendja s'ka zgjidhje); përndryshe `h = N - k`. Meqë relaksimi ka më pak kufizime, `h ≤ h*` gjithmonë, pra është **admissible**. Gjendjet me `h = ∞` nuk futen fare në open list (`pruned`).
- **Optimizim:** mos gjenero pozita me konflikt dhe përdor kontrollin *forward feasibility* për rreshtat e mbetur. `--max-expanded` (default 20 000) ndalon kërkimin që zgjat shumë; CLI vazhdon me heuristikën tjetër.

Formati `.asp`: `num(1). ... num(N).`, `block(row,col).` me indekse 1-based sipas [benchmark-ut të profesorit](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml).

**Shënim:** është kërkim i vërtetë A*, por për këtë model të gjithë zgjidhjet kanë kosto `N` dhe heuristika admissible `remaining` jep `f=g+h=N` në çdo gjendje të zgjidhshme. Prandaj A* këtu nuk ka avantazhin klasike të një kostoje të ndryshme; metrikat e zgjerimeve dhe heuristikat alternative janë pjesë e analizës.

## 2. SAT — Guest Seating

```bash
python3 main.py sat examples/seating_100.json --output seating.cnf
python3 main.py sat examples/seating_100.json --solve
```

Variabla booleane `x[g,t]` = mysafiri `g` ulet në tavolinën `t`. Kushtet janë:

1. Çdo mysafir në **saktësisht një** tavolinë.
2. Çdo tavolinë me **saktësisht 10** mysafirë.
3. Çiftet `apart` nuk lejohen në të njëjtën tavolinë.
4. Çiftet `together` duhet të jenë në të njëjtën tavolinë.
5. Diferenca meshkuj–femra në tavolinë është maksimum `3`. Për tavolinë me 10 vende, kjo nënkupton 4–6 meshkuj dhe 4–6 femra.

**Optimizim:** kushtet “saktësisht K” përdorin *sequential counter* (Sinz) dhe jo të gjitha kombinimet e mundshme, duke shmangur shpërthimin kombinatorik. Kufiri i femrave del drejtpërdrejt nga kapaciteti dhe kufiri i meshkujve, prandaj nuk dublikohet.

Input JSON përdor **indekse 0-based** për çiftet e mysafirëve. `seating.cnf` është formulë DIMACS për solvers SAT. Kërkesa e profesorit është formulimi SAT; `--solve` është funksionalitet shtesë.

## 3. Killer Sudoku — CSP

```bash
python3 main.py sudoku examples/killer_hard.json     # Killer i vërtetë: vetëm cages
python3 main.py sudoku examples/killer_sample.json   # shembull i thjeshtë me givens
```

- Variablat: 81 qeliza, secila me domain `{1,...,9}`.
- Kufizimet: rreshta, kolona, blloqe 3x3 (**AllDifferent**) dhe cages (**shuma fikse + shifra pa përsëritje**).
- **Constraint propagation:** eleminim i vlerave të zëna, hidden singles dhe përhapje e shumave të cages.
- **Backtracking:** MRV (*minimum remaining values*) zgjedh qelizën më të kufizuar; gjendjet e pavlefshme ndërpriten herët.
- Validimi final kontrollon **të gjitha** kufizimet.

Input JSON: `cages: [{"sum": 3, "cells": [[0,0],[0,1]]}, ...]` me indekse 0-based, `givens` opsionale.

- `examples/killer_hard.json` — Killer Sudoku sipas rregullave të sudoku.com/killer: **asnjë numër i dhënë**, 32 cages. Zgjidhja është **unike** (e provuar me `count_solutions(puzzle, limit=2) == 1`), dhe propagation vetëm nuk mjafton: solver-i bën backtracking (8 nyje).
- `examples/killer_sample.json` — shembull i lehtë me 25 givens; zgjidhet vetëm me propagation (0 nyje).

## 4. Torso Decompositions — Hill Climbing + Neuroevolution

```bash
python3 main.py torso examples/torso_example.gr --algorithm both \
    --steps 250 --restarts 3 --generations 20 --population 12 \
    --output torso_submission.json
```

- **Input:** graf i padrejtuar në edge-list `u v`, me nyje `0..n-1`.
- **Decision vector:** permutimi i `n` nyjeve dhe pragu `t` (`n+1` numra).
- **Size:** `n-t`, duhet maksimizuar.
- **Width:** shkalla maksimale dalëse gjatë eliminimit, duke përfshirë *fill-in edges*, duhet minimizuar.
- **Min-degree (konstruktiv):** eliminon gjithmonë nyjen me shkallën *aktuale* më të vogël (duke llogaritur fill-in), me heap.
- **Hill Climbing:** restart-i 0 nis nga min-degree, restart-et tjera nga min-degree me zhurmë të vogël (GRASP), pastaj përmirësim me shkëmbime/reversime.
- **Neuroevolution:** rrjet neural i vogël `6 → 8 → 1` rendit nyjet nga karakteristikat e grafit. Algoritmi evolutiv ndryshon peshat e rrjetit dhe ruan më të mirat (*elitism*). Ky është neuro-evolution i vërtetë, **jo NEAT**.
- **Objective proxy:** `sum((n-t)/(n*(1+width[t])))` për të gjithë pragjet. Përdoret vetëm gjatë kërkimit dhe **nuk është ESA hypervolume**.
- **Pareto:** nga kandidatët nxirren zgjidhjet jo të dominuara; eksportohen maksimum 20 `decisionVector` në JSON-in e ESA-s.

**Rezultatet në grafin zyrtar `easy.gr`** (1357 nyje, 2280 brinjë; parametrat default, ~7 s):

| | Para (start sipas degree) | Tani (start min-degree) |
|---|---|---|
| Hill Climbing proxy | 12.10 | **32.34** |
| Gjerësia për gjithë grafin (size 1357) | 69 | **20** |
| Pika të mesme të frontit (neuroevolution) | (251, 4) … (265, 18) | (248, 1) … (266, 19) |

Fronti i ri e dominon plotësisht të vjetrin. Dy metodat plotësojnë njëra-tjetrën: Hill Climbing jep pikat me size të madh, neuroevolution pikat e mesme me gjerësi të vogël. **Vërejtje:** nga përkufizimi, k nyjet e fundit të çdo permutimi formojnë klikë, pra size=k ka gjithmonë width ≤ k−1; pjesa interesante e frontit është size i madh me width të vogël.

Nuk garantohet optimumi global: të dy metodat janë **metaheuristika**. Vlerësimi i gjerësisë është i saktë për permutimin e dhënë; kërkimi i permutimit më të mirë është heuristik.

Për grafet reale të ESA-s (`easy.gr`, `medium.gr`, `hard.gr`) shkarkoji nga [repo zyrtare](https://github.com/esa/SpOC3/tree/main/Challenge%201%20Torso%20Decompositions/data), pastaj:

```bash
python3 main.py torso easy.gr --algorithm hill --steps 150 --restarts 2 --problem-id small-graph
```

Për testim të shpejtë nis me `--algorithm hill`; neuroevolution mbi grafet e mëdha është më i kushtueshëm. Mbi grafe të mëdha, ul `--steps`, `--population` dhe `--generations` ose prit kohë më të gjatë të llogaritjes. Këto kufij janë parametra praktikë, jo kërkesa të profesorit.

## Testimi dhe kontrolli

```bash
python3 -m unittest discover -s tests -v
python3 main.py --help
python3 main.py queens --help
python3 main.py sat --help
python3 main.py sudoku --help
python3 main.py torso --help
```

Testet verifikojnë formatet hyrëse, kufizimet, formulën e SAT me *truth tables* të vogla, CSP, A* dhe objektivin real të Torso (përfshirë shembullin e ESA-s).


## Burime

- [Udhëzimi zyrtar – Detyra 2](https://github.com/adrianymeri/Artificial-Intelligence-2026/blob/main/Detyra2.md)
- [Blocked N-Queens benchmark](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml)
- [Killer Sudoku](https://sudoku.com/killer)
- [ESA – Torso Decompositions](https://github.com/esa/SpOC3/tree/main/Challenge%201%20Torso%20Decompositions)
