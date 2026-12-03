"""ESA Torso Decompositions: scoring, hill climbing and neuroevolution."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import random
import heapq
import math
from time import perf_counter

# Graph

@dataclass(frozen=True)
class Graph:
    n: int
    edges: frozenset[tuple[int,int]]

    def __post_init__(self):
        if self.n < 2 or any(not (0 <= a < b < self.n) for a,b in self.edges):
            raise ValueError('graph must have n>=2 and normalized edges')

    @classmethod
    def load(cls, path: str | Path) -> 'Graph':
        edges: set[tuple[int,int]] = set()
        vertices: set[int] = set()
        for line in Path(path).read_text(encoding='utf8').splitlines():
            line = line.split('#')[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError('edge-list format expects exactly two integers per line')
            a,b = map(int,parts)
            if a < 0 or b < 0 or a == b:
                raise ValueError('invalid undirected edge')
            vertices.update((a,b))
            edges.add((min(a,b),max(a,b)))
        if not vertices or vertices != set(range(max(vertices)+1)):
            raise ValueError('vertex labels must be consecutive starting at 0')
        return cls(max(vertices)+1, frozenset(edges))

    def adjacency(self) -> list[set[int]]:
        adj = [set() for _ in range(self.n)]
        for a,b in self.edges:
            adj[a].add(b); adj[b].add(a)
        return adj


# Objective

def validate_permutation(graph: Graph, permutation: tuple[int,...]) -> None:
    if len(permutation) != graph.n or set(permutation) != set(range(graph.n)):
        raise ValueError('permutation must contain every graph vertex exactly once')


def elimination_outdegrees(graph: Graph, permutation: tuple[int,...]) -> list[int]:
    """Exact fill-in elimination widths, using Python-int bitsets for medium graphs."""
    validate_permutation(graph, permutation)
    degree: list[int] = []
    n = graph.n
    if n <= 10000:
        # Bitsets store edges compactly and carry out clique completions
        # with native integer operations instead of millions of Python loops.
        adj = [0] * n
        for a,b in graph.edges:
            adj[a] |= 1 << b
            adj[b] |= 1 << a
        for vertex in permutation:
            neighbors = adj[vertex]
            degree.append(neighbors.bit_count())
            remaining = neighbors
            remove_v = ~(1 << vertex)
            while remaining:
                low = remaining & -remaining
                u = low.bit_length() - 1
                # Remaining neighbors become a clique on eliminating vertex.
                adj[u] = (adj[u] | (neighbors & ~low)) & remove_v
                remaining ^= low
            adj[vertex] = 0
    else:
        # Avoid quadratic bitset memory on very large instances.
        adj = graph.adjacency()
        for vertex in permutation:
            neighbors = adj[vertex]
            degree.append(len(neighbors))
            for u in neighbors:
                adj[u].update(neighbors)
                adj[u].discard(u)
                adj[u].discard(vertex)
            adj[vertex] = set()
    return degree


def widths_for_thresholds(graph: Graph, perm: tuple[int,...]) -> list[int]:
    degrees = elimination_outdegrees(graph,perm)
    widths = degrees.copy()
    for i in range(graph.n-2, -1,-1):
        widths[i] = max(degrees[i],widths[i+1])
    return widths


def evaluate(graph: Graph, permutation: tuple[int,...], threshold: int) -> tuple[int,int]:
    if not (0 <= threshold < graph.n):
        raise ValueError('threshold must be in 0..n-1')
    return graph.n-threshold, widths_for_thresholds(graph, permutation)[threshold]


ESA_MAX_WIDTH = 500
ESA_PENALTY_WIDTH = 501


def penalized_widths(widths: list[int]) -> list[int]:
    return [ESA_PENALTY_WIDTH] * len(widths) if widths[0] > ESA_MAX_WIDTH else widths


def esa_evaluate(graph: Graph, permutation: tuple[int, ...], threshold: int) -> tuple[int,int]:
    if not 0 <= threshold < graph.n:
        raise ValueError('invalid threshold')
    return graph.n-threshold, penalized_widths(widths_for_thresholds(graph, permutation))[threshold]


def nondominated(points):
    """Return unique (size,width) points in ascending size order."""
    front=[]
    best=math.inf
    for size,width in sorted(set(points), key=lambda p: (-p[0],p[1])):
        if width < best:
            front.append((size,width)); best=width
    return front[::-1]


def hypervolume(points, n: int) -> int:
    """Exact 2D dominated area, reference (width=n, threshold=n)."""
    points=list(points)
    if any(not (1 <= size <= n and 0 <= width <= n) for size,width in points):
        raise ValueError('point outside reference bounds')
    area=previous=0
    for size,width in nondominated(points):
        area += (size-previous)*(n-width)
        previous=size
    return area


def select_points(points, n: int, limit: int = 20):
    """Greedy least-exclusive-HV removal, not globally optimal subset selection."""
    if not 1 <= limit <= 20:
        raise ValueError('limit must be 1..20')
    front=nondominated(points)
    while len(front)>limit:
        def contribution(i):
            size,width=front[i]
            previous=front[i-1][0] if i else 0
            next_width=front[i+1][1] if i+1<len(front) else n
            return (size-previous)*(next_width-width)
        del front[min(range(len(front)), key=contribution)]
    return front


def quality(widths: list[int]) -> int:
    """Positive exact HV of a selected <=20-vector front; maximize internally."""
    n=len(widths)
    points=[(n-t,w) for t,w in enumerate(penalized_widths(widths))]
    return hypervolume(select_points(points,n),n)


def record_candidate(archive, method, permutation, widths):
    if archive is None:
        return
    n=len(widths)
    for size,width in nondominated((n-t,w) for t,w in enumerate(penalized_widths(widths))):
        old=archive.get(size)
        if old is None or width < old.width:
            archive[size]=TorsoVector(permutation,n-size,size,width,method)


# Constructive heuristic

def min_degree_order(graph: Graph, bias: list[float] | None = None) -> tuple[int,...]:
    """Greedy elimination: repeatedly eliminate the vertex of smallest *current*
    degree (fill-in included), i.e. the classic min-degree heuristic.

    `bias[v]` is added to the degree of v. bias=None is plain min-degree; small
    random bias gives randomized (GRASP-style) starts; a neural network's output
    gives the learned ordering used by neuroevolution.
    """
    bias = bias if bias is not None else [0.0]*graph.n
    if len(bias) != graph.n:
        raise ValueError('bias must have one value per vertex')
    adj = graph.adjacency()
    heap = [(len(adj[v]) + bias[v], v) for v in range(graph.n)]
    heapq.heapify(heap)
    eliminated = [False]*graph.n
    order: list[int] = []
    while heap:
        priority, v = heapq.heappop(heap)
        if eliminated[v] or priority != len(adj[v]) + bias[v]:
            continue  # stale heap entry (degree changed after it was pushed)
        eliminated[v] = True
        order.append(v)
        neighbors = adj[v]
        for u in neighbors:
            adj[u] |= neighbors
            adj[u].discard(u)
            adj[u].discard(v)
            heapq.heappush(heap, (len(adj[u]) + bias[u], u))
        adj[v] = set()
    return tuple(order)


# Hill Climbing

def hill_climb(graph: Graph, steps: int = 250, restarts: int = 3, seed: int = 42, *, archive=None) -> tuple[tuple[int,...],float]:
    """First-improvement stochastic hill climbing (2-swap / segment reversal)
    with restarts. Restart 0 starts from min-degree; later restarts start from
    randomized min-degree orders, so every restart begins in a good region."""
    if steps < 0 or restarts < 1:
        raise ValueError('steps must be >=0 and restarts must be >=1')
    rng = random.Random(seed)
    best_perm: tuple[int,...] | None = None
    best_score = -math.inf
    for restart in range(restarts):
        noise = None if restart == 0 else [rng.uniform(0, 2) for _ in range(graph.n)]
        permutation = list(min_degree_order(graph, noise))
        widths = widths_for_thresholds(graph,tuple(permutation))
        record_candidate(archive, "hill", tuple(permutation), widths)
        current = quality(widths)
        if current > best_score:
            best_perm, best_score = tuple(permutation), current
        for _ in range(steps):
            a,b = rng.sample(range(graph.n),2)
            candidate = permutation.copy()
            if rng.random() < .25:
                a,b = sorted((a,b))
                candidate[a:b+1] = reversed(candidate[a:b+1])
            else:
                candidate[a],candidate[b] = candidate[b],candidate[a]
            widths = widths_for_thresholds(graph,tuple(candidate))
            record_candidate(archive, "hill", tuple(candidate), widths)
            score = quality(widths)
            if score > current + 1e-12:
                permutation,current = candidate,score
                if score > best_score:
                    best_perm,best_score = tuple(permutation),score
    assert best_perm is not None
    return best_perm,best_score


# Neuroevolution

# Simple MLP: six graph-state features -> 8 tanh hidden units -> one score.
INPUTS = 6
HIDDEN = 8
WEIGHTS = (INPUTS + 1)*HIDDEN + (HIDDEN + 1)


def mlp(weights: list[float], features: list[float]) -> float:
    cursor = 0
    hidden=[]
    for _ in range(HIDDEN):
        value = sum(weights[cursor+i]*features[i] for i in range(INPUTS))
        cursor += INPUTS
        value += weights[cursor]; cursor += 1
        hidden.append(math.tanh(value))
    return sum(weights[cursor+i]*hidden[i] for i in range(HIDDEN)) + weights[-1]


def neural_order(graph: Graph, genome: list[float], *, features: tuple[tuple[float, ...], ...] | None = None) -> tuple[int,...]:
    """Use a neural network to rank graph vertices for elimination.

    Static local graph features allow many candidate genomes to be evaluated
    on full ESA-style graphs without recomputing the network for each step.
    """
    if len(genome) != WEIGHTS:
        raise ValueError('neural genome has wrong length')
    if features is None:
        features = graph_features(graph)
    if len(features) != graph.n:
        raise ValueError('feature table must have one row per graph vertex')
    scored = [(mlp(genome, list(row)), vertex) for vertex, row in enumerate(features)]
    return tuple(vertex for _, vertex in sorted(scored))


def graph_features(graph: Graph) -> tuple[tuple[float, ...], ...]:
    """Compute all static graph features once, reusable across generations."""
    adj = graph.adjacency()
    n = graph.n
    degrees = [len(x) for x in adj]
    maximum = max(1,max(degrees))
    average = sum(degrees)/n
    all_features=[]
    for vertex in range(n):
        neighbors = adj[vertex]
        d = degrees[vertex]
        links = sum(len(neighbors & adj[u]) for u in neighbors)/2
        features = [d/maximum,
                    d/max(1,n-1),
                    (d*(d-1)/2-links)/max(1,d*(d-1)/2),
                    (sum(degrees[u] for u in neighbors)/max(1,d))/maximum,
                    (max((degrees[u] for u in neighbors),default=0))/maximum,
                    d/max(1,average)]
        all_features.append(tuple(features))
    return tuple(all_features)


def dynamic_neural_order(graph: Graph, genome: list[float]) -> tuple[int, ...]:
    """Rank the current torso after every elimination, with vertex-ID tie breaking."""
    if len(genome) != WEIGHTS:
        raise ValueError('neural genome has wrong length')

    original = [0] * graph.n
    for a, b in graph.edges:
        original[a] |= 1 << b
        original[b] |= 1 << a
    adjacency = original.copy()
    initial_degrees = [neighbors.bit_count() for neighbors in original]
    degree_scale = graph.n - 1
    feature_scores: dict[tuple[int, int, int], float] = {}

    def rank(degree: int, original_remaining: int, initial: int) -> float:
        key = (degree, original_remaining, initial)
        if key not in feature_scores:
            fill = degree - original_remaining
            lost = initial - original_remaining
            # Fixed scales keep scores of unaffected vertices valid.
            feature_scores[key] = mlp(genome, [
                degree / degree_scale,
                original_remaining / degree_scale,
                fill / degree_scale,
                fill / max(1, degree),
                lost / max(1, initial),
                initial / degree_scale,
            ])
        return feature_scores[key]

    scores = {
        v: rank(degree, degree, degree) for v, degree in enumerate(initial_degrees)
    }
    heap = [(score, v) for v, score in scores.items()]
    heapq.heapify(heap)
    permutation = []
    while scores:
        score, vertex = heapq.heappop(heap)
        if scores.get(vertex) != score:
            continue
        del scores[vertex]
        permutation.append(vertex)
        neighbors = adjacency[vertex]
        keep = ~(1 << vertex)
        pending = neighbors
        while pending:
            bit = pending & -pending
            u = bit.bit_length() - 1
            updated = (adjacency[u] | (neighbors ^ bit)) & keep
            adjacency[u] = updated
            new_score = rank(updated.bit_count(), (updated & original[u]).bit_count(),
                             initial_degrees[u])
            if new_score != scores[u]:
                scores[u] = new_score
                heapq.heappush(heap, (new_score, u))
            pending ^= bit
        # Bound stale entries accumulated by lazy updates on dense graphs.
        if len(heap) > 3 * len(scores):
            heap = [(current_score, v) for v, current_score in scores.items()]
            heapq.heapify(heap)
    return tuple(permutation)


@dataclass(frozen=True)
class NeuroProgress:
    generation: int
    best_fitness: int
    unique_permutations: int
    genome_cache_hits: int
    permutation_cache_hits: int
    penalized_permutations: int
    elapsed_seconds: float


def neuroevolution(graph: Graph, generations: int = 20, population: int = 12,
                   seed: int = 42, *, archive=None, variant: str = 'static',
                   progress: Callable[[NeuroProgress], None] | None = None
                   ) -> tuple[tuple[int, ...], int]:
    """Evolve neural weights with static or fill-in-aware permutation construction."""
    if population < 4 or generations < 0:
        raise ValueError('population>=4 and generations>=0 are required')
    if variant not in ('static', 'dynamic'):
        raise ValueError('unknown Neuroevolution variant')
    start = perf_counter()
    rng = random.Random(seed)
    features = graph_features(graph) if variant == 'static' else None
    genomes = [[rng.gauss(0, 0.75) for _ in range(WEIGHTS)] for _ in range(population)]
    if variant == 'dynamic':
        # Seed one genome whose score increases strictly with current degree.
        # This gives the population a min-degree policy alongside random policies.
        genomes[0] = [0.0] * WEIGHTS
        genomes[0][0] = 1.0
        genomes[0][-HIDDEN - 1] = 1.0

    best_perm = None
    best_fitness = -1
    score_cache: dict[tuple[int, ...], int] = {}
    genome_cache: dict[tuple[float, ...], tuple[int, ...]] = {}
    genome_hits = permutation_hits = penalized = 0

    def assess(genome: list[float]) -> tuple[int, tuple[int, ...]]:
        nonlocal genome_hits, permutation_hits, penalized
        key = tuple(genome)
        if key in genome_cache:
            genome_hits += 1
            perm = genome_cache[key]
            return score_cache[perm], perm

        if variant == 'dynamic':
            perm = dynamic_neural_order(graph, genome)
        else:
            perm = neural_order(graph, genome, features=features)
        genome_cache[key] = perm
        if perm in score_cache:
            permutation_hits += 1
        else:
            widths = widths_for_thresholds(graph, perm)
            penalized += widths[0] > ESA_MAX_WIDTH
            record_candidate(archive, 'neuro' if variant == 'static' else 'neuro-dynamic',
                             perm, widths)
            score_cache[perm] = quality(widths)
        return score_cache[perm], perm

    for gen in range(generations + 1):
        scored = sorted(((*assess(g), g) for g in genomes), key=lambda x: x[0], reverse=True)
        score, permutation, _ = scored[0]
        if score > best_fitness:
            best_fitness, best_perm = score, permutation
        if progress is not None:
            progress(NeuroProgress(gen, best_fitness, len(score_cache), genome_hits,
                                   permutation_hits, penalized, perf_counter() - start))
        if gen == generations:
            break
        elite_count = max(2, population // 4)
        elites = [g.copy() for _, _, g in scored[:elite_count]]
        children = elites.copy()
        sigma = max(.06, .4 * (1 - gen / max(1, generations)))
        while len(children) < population:
            parent = rng.choice(elites)
            child = [w + rng.gauss(0, sigma) if rng.random() < .35 else w for w in parent]
            children.append(child)
        genomes = children
    assert best_perm is not None
    return best_perm, best_fitness


# Pareto

@dataclass(frozen=True)
class TorsoVector:
    permutation: tuple[int, ...]
    threshold: int
    size: int
    width: int
    algorithm: str

    def vector(self) -> list[int]:
        return [*self.permutation, self.threshold]

def archive_front(graph: Graph, archive: dict, limit: int = 20) -> list[TorsoVector]:
    selected=select_points(((v.size,v.width) for v in archive.values()),graph.n,limit)
    return [archive[size] for size,width in selected]


def pareto_front(graph: Graph, candidates: list[tuple[str,tuple[int,...]]], limit: int = 20) -> list[TorsoVector]:
    if not candidates:
        raise ValueError('at least one candidate permutation required')
    archive={}
    for method,permutation in candidates:
        record_candidate(archive,method,permutation,widths_for_thresholds(graph,permutation))
    return archive_front(graph,archive,limit)


def submission(front: list[TorsoVector], problem_id: str) -> list[dict]:
    if problem_id not in ('small-graph','medium-graph','large-graph'):
        raise ValueError('ESA problem IDs: small-graph, medium-graph, large-graph')
    if not 1 <= len(front) <= 20:
        raise ValueError('ESA accepts between 1 and 20 decision vectors')
    return [{'decisionVector':[p.vector() for p in front],
             'problem':problem_id,'challenge':'spoc-3-torso-decompositions'}]
