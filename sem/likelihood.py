"""Likelihood of a tree by message passing along its edges (Felsenstein's pruning algorithm).

The bases of the inner nodes are not observed. At one site of the alignment, the message from
node i to its neighbor j sums over them on i's side of the edge (i, j):

    subtree_likelihoods(i, j)[a] = P(bases of the leaves on i's side | X_i = a)
    message(i, j)[b]             = P(bases of the leaves on i's side | X_j = b)
                                 = sum over a of P^t(b -> a) * subtree_likelihoods(i, j)[a]

where t is the length of the edge. Putting the prior on one end i of an edge (i, j) gives
the probability of the whole column:

    P(column) = sum over a of p(a) * subtree_likelihoods(i, j)[a] * message(j, i)[a]
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .model import SubstitutionModel
from .tree import Graph, first_inner_neighbor

Alignment = Mapping[str, str]


def subtree_likelihoods(
    tree: Graph, node: str, toward: str, site: int, alignment: Alignment, model: SubstitutionModel
) -> np.ndarray:
    """P(bases of the leaves on node's side of the edge (node, toward) | X_node = a), for each state a."""
    if tree.degree(node) == 1:
        likelihoods = np.zeros(len(model.states))
        likelihoods[model.index[alignment[node][site]]] = 1.0
        return likelihoods
    likelihoods = np.ones(len(model.states))
    for neighbor in tree.neighbors(node):
        if neighbor != toward:
            likelihoods = likelihoods * message(tree, neighbor, node, site, alignment, model)
    return likelihoods


def message(
    tree: Graph, node: str, toward: str, site: int, alignment: Alignment, model: SubstitutionModel
) -> np.ndarray:
    """P(bases of the leaves on node's side of the edge (node, toward) | X_toward = b), for each state b."""
    p = model.transition_matrix(tree.branch_length(node, toward))
    if tree.degree(node) == 1:
        return p[:, model.index[alignment[node][site]]]
    return p.dot(subtree_likelihoods(tree, node, toward, site, alignment, model))


def column_probability(
    tree: Graph, node: str, neighbor: str, site: int, alignment: Alignment, model: SubstitutionModel
) -> float:
    """P(bases of all leaves at the site), with the prior on node."""
    below = model.priors * subtree_likelihoods(tree, node, neighbor, site, alignment, model)
    return float((below * message(tree, neighbor, node, site, alignment, model)).sum())


def edge_log_likelihood(tree: Graph, node: str, neighbor: str, alignment: Alignment, model: SubstitutionModel) -> float:
    """log P(alignment | tree) as a sum over the sites, with the prior on node."""
    sites = len(next(iter(alignment.values())))
    total = 0.0
    for site in range(sites):
        total += np.log(column_probability(tree, node, neighbor, site, alignment, model))
    return float(total)


def likelihood_root(tree: Graph) -> str:
    """The node the algorithm treats as root: 2n - 3 for a tree with 2n - 2 nodes."""
    return str(len(tree.nodes()) - 1)


def log_likelihood(alignment: Alignment, tree: Graph, model: SubstitutionModel) -> float:
    """log P(alignment | tree, branch lengths) of a binary tree whose leaves are named like the sequences.

    The log-likelihood does not underflow like the likelihood itself, which falls below 1e-308
    for a few hundred sites. For a reversible model it does not depend on where the prior is
    placed; this function places it on the first inner neighbor of likelihood_root(tree).
    """
    root = likelihood_root(tree)
    return edge_log_likelihood(tree, first_inner_neighbor(tree, root), root, alignment, model)
