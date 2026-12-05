import itertools
import random

import numpy as np
import pytest

from sem.em import local_score, maximum_spanning_tree, optimize_branch_length
from tests.helpers import PRIORS, STATES, f81_matrix, is_connected, pruefer_edges


@pytest.mark.parametrize("true_length", [1, 2, 5, 13, 40])
def test_optimize_branch_length_finds_the_true_branch_length(f81, true_length):
    """M-step I: with the expected counts of a branch of length t the score is maximal at t."""
    power = np.linalg.matrix_power(np.array(f81_matrix(0.1)), true_length)
    counts = np.array([[1000 * PRIORS[a] * power[i, j] for j in range(4)] for i, a in enumerate(STATES)])
    length, score = optimize_branch_length(counts, f81, 1e-12)
    assert length == true_length
    assert score == pytest.approx(local_score(counts, true_length, f81))
    assert max(range(1, 200), key=lambda t: local_score(counts, t, f81)) == true_length


@pytest.mark.parametrize("seed", range(5))
def test_maximum_spanning_tree_has_the_largest_total_weight(seed):
    """M-step II: compared with all 6^4 = 1296 spanning trees of the complete graph on 6 nodes."""
    nodes = 6
    rng = random.Random(seed)
    links = {
        (str(a), str(b)): (rng.randint(1, 9), rng.gauss(0, 1))
        for a, b in itertools.combinations(range(1, nodes + 1), 2)
    }
    weight = {frozenset(pair): w for pair, (_, w) in links.items()}
    length = {frozenset(pair): t for pair, (t, _) in links.items()}

    tree = maximum_spanning_tree(links)

    assert len(tree.edges()) == nodes - 1
    assert is_connected(tree)
    best = max(
        sum(weight[frozenset((str(a), str(b)))] for a, b in pruefer_edges(sequence, nodes))
        for sequence in itertools.product(range(1, nodes + 1), repeat=nodes - 2)
    )
    assert sum(weight[frozenset(edge)] for edge in tree.edges()) == pytest.approx(best)
    for a, b in tree.edges():
        assert tree.branch_length(a, b) == length[frozenset((a, b))]
