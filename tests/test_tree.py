import random

import pytest

import sem
from sem.tree import create_bifurcating_tree
from tests.helpers import assert_bifurcating, random_labelled_tree


@pytest.mark.parametrize("nodes", [4, 6, 8, 12, 20])
def test_random_tree_is_an_unrooted_binary_tree(nodes):
    assert_bifurcating(sem.random_tree(nodes), nodes)


@pytest.mark.parametrize("nodes", [2, 3, 7, 9])
def test_random_tree_rejects_node_counts_without_binary_tree(nodes):
    with pytest.raises(ValueError, match="even number of nodes"):
        sem.random_tree(nodes)


@pytest.mark.parametrize("nodes", [6, 8, 10, 12, 14])
def test_create_bifurcating_tree_turns_any_tree_into_a_binary_tree(nodes):
    """M-step II: the maximum spanning tree can have any shape, the result must be binary."""
    rng = random.Random(nodes)
    for _ in range(100):
        tree = random_labelled_tree(nodes, rng)
        create_bifurcating_tree(tree, str(nodes - 1))
        assert_bifurcating(tree, nodes)


def tree_from_edges(edges):
    tree = sem.Graph()
    for a, b in edges:
        tree.add_edge(a, b, 1)
    return tree


# ((1,2),3,(4,5)) has the splits 12|345 and 45|123, ((1,3),2,(4,5)) has 13|245 and 45|123
FIRST = [("1", "6"), ("2", "6"), ("6", "7"), ("3", "7"), ("7", "8"), ("4", "8"), ("5", "8")]
SECOND = [("1", "6"), ("3", "6"), ("6", "7"), ("2", "7"), ("7", "8"), ("4", "8"), ("5", "8")]


def test_splits_are_the_leaf_groups_without_leaf_1():
    assert tree_from_edges(FIRST).splits() == {frozenset({"3", "4", "5"}), frozenset({"4", "5"})}


def test_robinson_foulds_counts_splits_found_in_only_one_tree():
    first, second = tree_from_edges(FIRST), tree_from_edges(SECOND)
    assert sem.robinson_foulds(first, first) == 0
    assert sem.robinson_foulds(first, second) == 2


def test_newick_depends_only_on_the_topology():
    assert tree_from_edges(FIRST).newick() == "(1,2,(3,(4,5)));"
    assert tree_from_edges(reversed(FIRST)).newick() == "(1,2,(3,(4,5)));"
    assert tree_from_edges(SECOND).newick() == "(1,(2,(4,5)),3);"


def test_copy_is_independent():
    tree = tree_from_edges(FIRST)
    copy = tree.copy()
    copy.remove_edge("4", "8")
    assert tree.has_edge("4", "8")
    assert not copy.has_edge("4", "8")
