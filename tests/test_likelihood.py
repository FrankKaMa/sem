import itertools
import math

import pytest

import sem
from sem.likelihood import edge_log_likelihood
from tests.helpers import PRIORS, STATES, brute_force_log_likelihood, f81_matrix


@pytest.mark.parametrize("nodes", [6, 8, 12, 14])
def test_log_likelihood_equals_brute_force_sum(f81, nodes):
    """Message passing gives the plain sum over all ancestors: 4^6 terms per site for 14 nodes."""
    tree = sem.random_tree(nodes)
    alignment = sem.simulate_alignment(tree, 4, f81)
    expected = brute_force_log_likelihood(alignment, tree, PRIORS, f81_matrix(0.1), root=str(nodes))
    assert sem.log_likelihood(alignment, tree, f81) == pytest.approx(expected, rel=1e-10)


def test_log_likelihood_does_not_depend_on_the_root(f81):
    """With a reversible model every inner node i and neighbor j give the same likelihood."""
    tree = sem.random_tree(12)
    alignment = sem.simulate_alignment(tree, 10, f81)
    values = [
        edge_log_likelihood(tree, i, j, alignment, f81)
        for i in tree.nodes()
        if tree.degree(i) == 3
        for j in tree.neighbors(i)
    ]
    assert len(values) == 15
    assert values == pytest.approx([values[0]] * len(values), rel=1e-10)


def test_probabilities_of_all_possible_sites_sum_to_one():
    """Also for a model that is not reversible: the 4^4 columns of 4 species are all outcomes."""
    model = sem.SubstitutionModel(STATES, [[0.9 if a == b else 0.1 / 3 for b in range(4)] for a in range(4)], PRIORS)
    tree = sem.random_tree(6)
    total = sum(
        math.exp(sem.log_likelihood(dict(zip(["1", "2", "3", "4"], column, strict=True)), tree, model))
        for column in itertools.product(STATES, repeat=4)
    )
    assert total == pytest.approx(1.0, rel=1e-12)
