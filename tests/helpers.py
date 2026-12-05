"""Reference implementations that the tests compare the package against."""

import itertools
import math

import numpy as np

import sem

STATES = ["A", "C", "G", "T"]
PRIORS = {"A": 0.2, "C": 0.3, "G": 0.2, "T": 0.3}


def f81_matrix(mu, priors=PRIORS):
    """Substitution matrix per time step: with probability mu a base is redrawn from the priors.

    The priors are its stationary distribution and the model is reversible, so the likelihood
    of an unrooted tree does not depend on the node chosen as root.
    """
    pi = [priors[s] for s in STATES]
    return [[(1 - mu) * (a == b) + mu * pi[b] for b in range(4)] for a in range(4)]


def is_connected(tree):
    seen = {"1"}
    stack = ["1"]
    while stack:
        for neighbor in tree.neighbors(stack.pop()):
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return len(seen) == len(tree.nodes())


def assert_bifurcating(tree, nodes):
    """Unrooted binary tree: leaves '1' ... 'n' with one neighbor, inner nodes with three."""
    leaves = nodes // 2 + 1
    assert sorted(tree.nodes(), key=int) == [str(k) for k in range(1, nodes + 1)]
    assert len(tree.edges()) == nodes - 1
    assert is_connected(tree)
    for k in range(1, nodes + 1):
        assert tree.degree(str(k)) == (1 if k <= leaves else 3), f"node {k}"


def pruefer_edges(sequence, nodes):
    """Edges of the tree on the nodes 1 ... nodes with this Pruefer sequence (length nodes - 2).

    Every sequence gives a different tree, so all nodes**(nodes - 2) sequences give all trees.
    """
    degree = dict.fromkeys(range(1, nodes + 1), 1)
    for k in sequence:
        degree[k] += 1
    edges = []
    for k in sequence:
        leaf = min(j for j in degree if degree[j] == 1)
        edges.append((leaf, k))
        degree[leaf] -= 1
        degree[k] -= 1
    edges.append(tuple(j for j in degree if degree[j] == 1))
    return edges


def random_labelled_tree(nodes, rng):
    """Uniformly random tree on the nodes '1' ... str(nodes), with any node degrees."""
    tree = sem.Graph()
    sequence = [rng.randint(1, nodes) for _ in range(nodes - 2)]
    for a, b in pruefer_edges(sequence, nodes):
        tree.add_edge(str(a), str(b), rng.randint(1, 5))
    return tree


def brute_force_log_likelihood(alignment, tree, priors, matrix, root):
    """Log-likelihood as the plain sum over the bases of all inner nodes, site by site.

    Each term: prior of the base at root times P^t(base of parent -> base of child) along
    every branch, directed away from root.
    """
    index = {s: k for k, s in enumerate(STATES)}
    branches = []
    stack = [(root, None)]
    while stack:
        node, parent = stack.pop()
        for child in tree.neighbors(node):
            if child != parent:
                power = np.linalg.matrix_power(np.array(matrix), tree.branch_length(node, child))
                branches.append((node, child, power))
                stack.append((child, node))
    inner = [n for n in tree.nodes() if tree.degree(n) > 1]
    sites = len(next(iter(alignment.values())))
    total = 0.0
    for m in range(sites):
        base = {leaf: index[sequence[m]] for leaf, sequence in alignment.items()}
        probability = 0.0
        for assignment in itertools.product(range(len(STATES)), repeat=len(inner)):
            base.update(zip(inner, assignment, strict=True))
            term = priors[STATES[base[root]]]
            for parent, child, power in branches:
                term *= power[base[parent], base[child]]
            probability += term
        total += math.log(probability)
    return total
