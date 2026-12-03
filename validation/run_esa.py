"""Re-evaluate the committed submissions using the original ESA Python files."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
EVALUATORS = {
    "easy": "small-graph-1711380312223",
    "medium": "medium-graph-1711380328535",
    "hard": "large-graph-1711380341869",
}


def check_sha256(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def evaluate(graph, evaluator_dir, stage, evidence):
    dataset = ROOT / "examples" / f"{graph}.gr"
    submission = ROOT / "submissions" / f"torso_{graph}_neuro.json"
    evaluator = evaluator_dir / f"spoc-3-torso-decompositions-{EVALUATORS[graph]}.py"
    for path, key in (
        (dataset, "dataset_sha256"),
        (submission, "submission_sha256"),
        (evaluator, "evaluator_sha256"),
    ):
        check_sha256(path, evidence[key])

    # The original module resolves data/spoc3/torso relative to its own location.
    shutil.copyfile(dataset, stage / "data" / "spoc3" / "torso" / dataset.name)
    source = stage / evaluator.name
    shutil.copyfile(evaluator, source)
    spec = importlib.util.spec_from_file_location(f"esa_{graph}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    record, = json.loads(submission.read_bytes())
    vectors = record["decisionVector"]
    start = perf_counter()
    points = [module.udp.fitness(vector) for vector in vectors]
    score = module.combine_scores(points)
    elapsed = perf_counter() - start
    width_thresholds = [[int(width), int(threshold)] for width, threshold in points]
    n = int(module.udp.n_nodes)
    hypervolume = module.pg.hypervolume(points).compute([n, n])
    if (
        width_thresholds != evidence["official_objectives"]
        or score != evidence["official_esa_score"]
        or hypervolume != -score
    ):
        raise ValueError(f"Official evaluation differs from the archived results for {graph}")
    print(f"{graph}: {len(vectors)} vectors, hypervolume {hypervolume:.0f}, "
          f"ESA score {score:.0f}, official evaluation {elapsed:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluator_dir", type=Path)
    args = parser.parse_args()
    report = json.loads((ROOT / "validation" / "esa-validation-results.json").read_bytes())
    with TemporaryDirectory(prefix="esa-torso-") as directory:
        stage = Path(directory)
        (stage / "data" / "spoc3" / "torso").mkdir(parents=True)
        for graph in EVALUATORS:
            evaluate(graph, args.evaluator_dir, stage, report["graphs"][graph])


if __name__ == "__main__":
    main()
