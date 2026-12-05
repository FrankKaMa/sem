"""Simulation of DNA sequences along a tree."""

from __future__ import annotations

import numpy as np

from .model import SubstitutionModel
from .tree import Graph


def _draw(cumulative: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Inverse transform sampling: for each row, the first state whose cumulative probability exceeds the sample."""
    states = (samples[:, None] >= cumulative).sum(axis=1)
    return np.minimum(states, cumulative.shape[1] - 1)  # in case rounding leaves the last bound below 1


def simulate_alignment(tree: Graph, sites: int, model: SubstitutionModel) -> dict[str, str]:
    """Simulate an alignment of the given length for the leaves '1' ... 'n' of a binary tree.

    The node with the highest number gets random states drawn from the priors. Along every
    edge, directed away from it, each site then changes according to P^t, where t is the
    length of the edge. Draws from numpy's global random state, so numpy.random.seed makes
    the result reproducible.
    """
    nodes = len(tree.nodes())
    root = str(nodes)
    states = {root: _draw(np.cumsum(model.priors)[None, :], np.random.random_sample(sites))}
    for parent, child in tree.dfs_edges(root):
        cumulative = np.cumsum(model.transition_matrix(tree.branch_length(parent, child)), axis=1)
        states[child] = _draw(cumulative[states[parent]], np.random.random_sample(sites))
    leaves = nodes // 2 + 1
    return {str(leaf): "".join(model.states[k] for k in states[str(leaf)]) for leaf in range(1, leaves + 1)}
