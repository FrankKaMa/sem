import numpy as np
import pytest

import sem
from tests.helpers import PRIORS, STATES, f81_matrix


@pytest.mark.parametrize("t", [1, 2, 7, 50])
def test_transition_matrix_is_the_matrix_power(f81, t):
    power = f81.transition_matrix(t)
    np.testing.assert_allclose(power, np.linalg.matrix_power(np.array(f81_matrix(0.1)), t))
    np.testing.assert_allclose(power.sum(axis=1), 1.0)


def test_rows_and_columns_follow_the_order_of_the_states():
    """The matrix is not reordered: row k belongs to states[k], whatever their order."""
    states = ["T", "G", "C", "A"]
    matrix = [[0.7 if a == b else 0.1 for b in range(4)] for a in range(4)]
    matrix[0] = [0.4, 0.3, 0.2, 0.1]
    model = sem.SubstitutionModel(states, matrix, PRIORS)
    assert model.index["T"] == 0
    assert model.transition_matrix(1)[model.index["T"], model.index["A"]] == 0.1
    assert model.priors.tolist() == [PRIORS[s] for s in states]


@pytest.mark.parametrize(
    ("states", "matrix", "priors", "message"),
    [
        (["A", "A", "G", "T"], f81_matrix(0.1), PRIORS, "different"),
        (STATES, [row[:3] for row in f81_matrix(0.1)], PRIORS, "4x4 matrix"),
        (STATES, [[0.5] * 4] * 4, PRIORS, "sum to 1"),
        (STATES, [[1.1, -0.1, 0, 0]] * 4, PRIORS, "sum to 1"),
        (STATES, f81_matrix(0.1), {"A": 0.5, "C": 0.5}, "one probability for each"),
        (STATES, f81_matrix(0.1), {"A": 0.4, "C": 0.4, "G": 0.4, "T": 0.4}, "positive and sum to 1"),
    ],
)
def test_invalid_models_are_rejected(states, matrix, priors, message):
    with pytest.raises(ValueError, match=message):
        sem.SubstitutionModel(states, matrix, priors)


def test_branch_lengths_below_one_are_rejected(f81):
    with pytest.raises(ValueError, match="at least 1"):
        f81.transition_matrix(0)
