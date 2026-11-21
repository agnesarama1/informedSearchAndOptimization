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
├── docs/MBROJTJA.md                # Rrjedha dhe pyetje për mbrojtjen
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
# ose: --heuristic remaining|blocked_pressure|domain_pressure
```

- **Gjendja:** `state=(c0,c1,...)`, ku indeksi është rreshti dhe vlera është kolona.
- **Lëvizja:** vendos një mbretëreshë në rreshtin pasues, në kolonë të lirë dhe pa konflikt.
- **Kostoja:** `g(state) = numri i mbretëreshave të vendosura`, me kosto 1 për lëvizje.
- **Heuristikat:** `remaining` (`N - placed`), `blocked_pressure` (penalitet bllokimi), `domain_pressure` (penalitet për alternativa të kufizuara).
- **Admissible:** `remaining` është gjithmonë kufi i poshtëm për çdo gjendje të zgjidhshme; madje është kostoja e saktë e mbetur. Dy të tjerat janë **heuristika eksperimentale jo të garantuara admissible**.
- **Optimizim:** mos gjenero pozita me konflikt dhe përdor kontrollin *forward feasibility* për rreshtat e mbetur. `--max-expanded` mbron nga kërkimi që zgjat shumë.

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
python3 main.py sudoku examples/killer_sample.json
```

- Variablat: 81 qeliza, secila me domain `{1,...,9}`.
- Kufizimet: rreshta, kolona, blloqe 3x3 (**AllDifferent**) dhe cages (**shuma fikse + shifra pa përsëritje**).
- **Constraint propagation:** eleminim i vlerave të zëna, hidden singles dhe përhapje e shumave të cages.
- **Backtracking:** MRV (*minimum remaining values*) zgjedh qelizën më të kufizuar; gjendjet e pavlefshme ndërpriten herët.
- Validimi final kontrollon **të gjitha** kufizimet.

Input JSON: `cages: [{"sum": 3, "cells": [[0,0],[0,1]]}, ...]` me indekse 0-based, `givens` opsionale. `examples/killer_sample.json` është shembull i testueshëm, jo matje e performancës mbi të gjitha puzzlet zyrtare.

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
- **Hill Climbing:** start me renditje sipas degree, përmirësim përmes shkëmbimeve/reversimeve, restarts.
- **Neuroevolution:** rrjet neural i vogël `6 → 8 → 1` rendit nyjet nga karakteristikat e grafit. Algoritmi evolutiv ndryshon peshat e rrjetit dhe ruan më të mirat (*elitism*). Ky është neuro-evolution i vërtetë, **jo NEAT**.
- **Objective proxy:** `sum((n-t)/(n*(1+width[t])))` për të gjithë pragjet. Përdoret vetëm gjatë kërkimit dhe **nuk është ESA hypervolume**.
- **Pareto:** nga kandidatët nxirren zgjidhjet jo të dominuara; eksportohen maksimum 20 `decisionVector` në JSON-in e ESA-s.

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

Për shpjegimin e rrjedhës dhe pyetjet që mund t'i bëjë profesori, lexo [`docs/MBROJTJA.md`](docs/MBROJTJA.md).

## Burime

- [Udhëzimi zyrtar – Detyra 2](https://github.com/adrianymeri/Artificial-Intelligence-2026/blob/main/Detyra2.md)
- [Blocked N-Queens benchmark](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml)
- [Killer Sudoku](https://sudoku.com/killer)
- [ESA – Torso Decompositions](https://github.com/esa/SpOC3/tree/main/Challenge%201%20Torso%20Decompositions)
