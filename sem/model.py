"""The substitution model: how a base changes along a branch of the tree."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


class SubstitutionModel:
    """Discrete-time Markov chain on the states, e.g. the bases A, C, G and T.

    states:  the symbols in the sequences; row and column k of the matrix belong to states[k]
    matrix:  substitution probabilities per time step, matrix[a][b] = P(a -> b); rows sum to 1
    priors:  probability of each state at the root of the tree, e.g. {'A': 0.2, 'C': 0.3, ...}

    Branch lengths are whole numbers of time steps: after t steps the substitution
    probabilities are the matrix power P^t.
    """

    def __init__(self, states: Sequence[str], matrix: Sequence[Sequence[float]], priors: Mapping[str, float]):
        self.states = list(states)
        self.index = {state: k for k, state in enumerate(self.states)}
        if len(self.index) != len(self.states):
            raise ValueError(f"the states must be different from each other, not {self.states}")

        self.matrix = np.array(matrix, dtype=float)
        size = len(self.states)
        if self.matrix.shape != (size, size):
            raise ValueError(f"{size} states need a {size}x{size} matrix, not {self.matrix.shape}")
        if (self.matrix < 0).any() or not np.allclose(self.matrix.sum(axis=1), 1):
            raise ValueError("every row of the matrix must hold probabilities that sum to 1")

        if set(priors) != set(self.states):
            raise ValueError(f"the priors need one probability for each of the states {self.states}")
        if any(p <= 0 for p in priors.values()) or not math.isclose(sum(priors.values()), 1):
            raise ValueError("the priors must be positive and sum to 1")
        self.priors = np.array([priors[state] for state in self.states], dtype=float)
        self.log_priors = np.log(self.priors)

        self._powers: dict[int, np.ndarray] = {}

    def transition_matrix(self, t: int) -> np.ndarray:
        """P^t: the substitution probabilities over t time steps (t >= 1), computed once per t."""
        if t < 1:
            raise ValueError(f"a branch length must be at least 1, not {t}")
        t = int(t)
        if t not in self._powers:
            self._powers[t] = np.linalg.matrix_power(self.matrix, t)
        return self._powers[t]
