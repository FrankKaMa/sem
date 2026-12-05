"""Time one E-step of structural EM in the demo setting: 5 species, 200 sites.

The E-step takes almost all of the time of an EM step. The script runs with this version and
with the version before the cleanup (commit 056b4d8), so the numbers in docs/performance.md
can be reproduced. From the repository root, after `pip install -e .`:

    python benchmarks/e_step.py               # this version
    python benchmarks/e_step.py --profile     # also the functions that take the most time

    git worktree add ../sem-056b4d8 056b4d8   # the version before the cleanup
    PYTHONPATH=../sem-056b4d8 python benchmarks/e_step.py --profile
    git worktree remove ../sem-056b4d8

Both versions draw the same trees and the same alignment.
"""

import argparse
import cProfile
import pstats
import random
import time

import numpy as np

import sem

PRIORS = {"A": 0.2, "C": 0.3, "G": 0.2, "T": 0.3}
P_STAY = 0.97
MATRIX = [[P_STAY if a == b else (1 - P_STAY) / 3 for b in range(4)] for a in range(4)]
NODES, SITES, ROOT = 8, 200, "7"


def prepare():
    """Draw the trees and the alignment and return (version, one E-step as a function)."""
    random.seed(0)
    np.random.seed(0)
    if hasattr(sem, "SubstitutionModel"):
        from sem.em import expected_counts

        model = sem.SubstitutionModel(list(PRIORS), MATRIX, PRIORS)
        true_tree, start = sem.random_tree(NODES), sem.random_tree(NODES)
        alignment = sem.simulate_alignment(true_tree, SITES, model)
        return "after the cleanup", lambda: expected_counts(start, ROOT, alignment, model)

    # the API before the cleanup
    from sem.sem import approximated_expected_counts

    sem.set_states(list(PRIORS))
    sem.set_transition_probabilities(MATRIX)
    forest = sem.Forest()
    forest.rand_forest(2, NODES)
    start = forest.get_tree("tree_2")
    alignment = sem.simulate_multiples_alignment(forest.get_tree("tree_1"), SITES, PRIORS)
    return "before the cleanup", lambda: approximated_expected_counts(ROOT, alignment, start, PRIORS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--profile", action="store_true", help="run once more under cProfile and show the top functions"
    )
    args = parser.parse_args()

    version, e_step = prepare()
    e_step()  # warm-up
    start = time.perf_counter()
    e_step()
    print(f"One E-step {version}: {time.perf_counter() - start:.3f} s")

    if args.profile:
        profile = cProfile.Profile()
        profile.runcall(e_step)
        pstats.Stats(profile).sort_stats("tottime").print_stats(10)


if __name__ == "__main__":
    main()
