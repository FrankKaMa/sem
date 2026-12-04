import random

import pytest

import sem
from sem.demo import robinson_foulds
from sem.sem import create_bifurcating_tree
from tests.helpers import assert_bifurcating, random_labelled_tree


@pytest.mark.parametrize('nodes', [4, 6, 8, 12, 20])
def test_rand_tree_draws_an_unrooted_binary_tree(nodes):
    tree = sem.Graph()
    tree.rand_tree(nodes)
    assert_bifurcating(tree, nodes)


@pytest.mark.parametrize('nodes', [2, 3, 7, 9])
def test_rand_tree_rejects_node_counts_without_binary_tree(nodes):
    with pytest.raises(ValueError):
        sem.Graph().rand_tree(nodes)


def test_rand_forest_names_its_trees():
    forest = sem.Forest()
    forest.rand_forest(3, 8)
    assert forest.trees() == ['tree_1', 'tree_2', 'tree_3']
    for name in forest.trees():
        assert_bifurcating(forest.get_tree(name), 8)


@pytest.mark.parametrize('nodes', [6, 8, 10, 12, 14])
def test_create_bifurcating_tree_turns_any_tree_into_a_binary_tree(nodes):
    """M-step II: the maximum spanning tree can have any shape, the result must be binary."""
    rng = random.Random(nodes)
    for _ in range(100):
        tree = random_labelled_tree(nodes, rng)
        create_bifurcating_tree(1, tree, str(nodes - 1))
        assert_bifurcating(tree, nodes)


def tree_from_edges(edges):
    tree = sem.Graph()
    for a, b in edges:
        tree.add_edge(a, b, 1)
    return tree


def test_robinson_foulds_counts_splits_found_in_only_one_tree():
    # ((1,2),3,(4,5)) has the splits 12|345 and 45|123, ((1,3),2,(4,5)) has 13|245 and 45|123
    first = tree_from_edges([('1', '6'), ('2', '6'), ('6', '7'), ('3', '7'), ('7', '8'), ('4', '8'), ('5', '8')])
    second = tree_from_edges([('1', '6'), ('3', '6'), ('6', '7'), ('2', '7'), ('7', '8'), ('4', '8'), ('5', '8')])
    assert robinson_foulds(first, first) == 0
    assert robinson_foulds(first, second) == 2
