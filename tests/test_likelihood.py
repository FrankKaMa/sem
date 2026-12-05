import itertools
import math

import numpy as np
import pytest

import sem
from sem.sem import log_likelihood_incomplete_data, transition_matrix_power
from tests.helpers import PRIORS, STATES, brute_force_log_likelihood


def random_tree(nodes):
    tree = sem.Graph()
    tree.rand_tree(nodes)
    return tree


@pytest.mark.parametrize("t", [1, 2, 7, 50])
def test_transition_matrix_power_is_the_matrix_power(f81, t):
    power = transition_matrix_power(t)
    np.testing.assert_allclose(power, np.linalg.matrix_power(np.array(f81), t))
    np.testing.assert_allclose(power.sum(axis=1), 1.0)


@pytest.mark.parametrize("nodes", [6, 8, 12, 14])
def test_log_likelihood_equals_brute_force_sum(f81, nodes):
    """Message passing gives the plain sum over all ancestors: 4^6 terms per site for 14 nodes."""
    tree = random_tree(nodes)
    alignment = sem.simulate_multiples_alignment(tree, 4, PRIORS)
    expected = brute_force_log_likelihood(alignment, tree, PRIORS, f81, root=str(nodes))
    assert sem.log_likelihood(alignment, tree, PRIORS) == pytest.approx(expected, rel=1e-10)


def test_log_likelihood_does_not_depend_on_the_root(f81):
    """With a reversible model every inner node i and neighbor j give the same likelihood."""
    tree = random_tree(12)
    alignment = sem.simulate_multiples_alignment(tree, 10, PRIORS)
    values = [
        log_likelihood_incomplete_data(i, j, PRIORS, alignment, tree)
        for i in tree.nodes()
        if tree.degree(i) == 3
        for j in tree.neighbors(i)
    ]
    assert len(values) == 15
    assert values == pytest.approx([values[0]] * len(values), rel=1e-10)


def test_probabilities_of_all_possible_sites_sum_to_one():
    """Also for a model that is not reversible: the 4^4 columns of 4 species are all outcomes."""
    sem.set_states(list(STATES))
    sem.set_transition_probabilities([[0.9 if a == b else 0.1 / 3 for b in range(4)] for a in range(4)])
    tree = random_tree(6)
    total = sum(
        math.exp(sem.log_likelihood(dict(zip(["1", "2", "3", "4"], column, strict=True)), tree, PRIORS))
        for column in itertools.product(STATES, repeat=4)
    )
    assert total == pytest.approx(1.0, rel=1e-12)
