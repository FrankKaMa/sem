"""Unrooted trees: a small graph class, random trees and the repair into a binary tree."""

from __future__ import annotations

import random


class Graph:
    """Undirected graph with string nodes and integer branch lengths.

    The trees of this package are unrooted binary trees with 2n - 2 nodes: the leaves
    '1' ... 'n' are the species, the inner nodes 'n+1' ... '2n-2' their ancestors, and every
    inner node has three neighbors. Nodes and neighbors keep the order in which they were added.
    """

    def __init__(self) -> None:
        self._adjacent: dict[str, dict[str, int]] = {}

    def copy(self) -> Graph:
        graph = Graph()
        graph._adjacent = {node: dict(neighbors) for node, neighbors in self._adjacent.items()}
        return graph

    def add_node(self, node: str) -> None:
        self._adjacent.setdefault(node, {})

    def add_edge(self, a: str, b: str, length: int = 0) -> None:
        """Connect a and b, adding them if they are new; an existing edge gets the new length."""
        self.add_node(a)
        self.add_node(b)
        self._adjacent[a][b] = length
        self._adjacent[b][a] = length

    def remove_edge(self, a: str, b: str) -> None:
        del self._adjacent[a][b]
        del self._adjacent[b][a]

    def remove_node(self, node: str) -> None:
        for neighbor in self._adjacent.pop(node):
            del self._adjacent[neighbor][node]

    def nodes(self) -> list[str]:
        return list(self._adjacent)

    def edges(self) -> list[tuple[str, str]]:
        """Every edge once, as a pair (a, b) with a <= b, in sorted order."""
        return sorted({(min(a, b), max(a, b)) for a in self._adjacent for b in self._adjacent[a]})

    def neighbors(self, node: str) -> list[str]:
        return list(self._adjacent[node])

    def degree(self, node: str) -> int:
        return len(self._adjacent[node])

    def has_node(self, node: str) -> bool:
        return node in self._adjacent

    def has_edge(self, a: str, b: str) -> bool:
        return a in self._adjacent and b in self._adjacent[a]

    def branch_length(self, a: str, b: str) -> int:
        try:
            return self._adjacent[a][b]
        except KeyError:
            raise ValueError(f"there is no edge between node {a} and node {b}") from None

    def _depth_first(self, root: str) -> list[tuple[str | None, str]]:
        """(parent, node) for every node reached from root, in preorder; neighbors in descending order."""
        order: list[tuple[str | None, str]] = []
        visited: set[str] = set()

        def visit(node: str, parent: str | None) -> None:
            visited.add(node)
            order.append((parent, node))
            for neighbor in sorted(self._adjacent[node], reverse=True):
                if neighbor not in visited:
                    visit(neighbor, node)

        visit(root, None)
        return order

    def dfs_nodes(self, root: str) -> list[str]:
        """Nodes in depth-first preorder, starting at root."""
        return [node for _, node in self._depth_first(root)]

    def dfs_edges(self, root: str) -> list[tuple[str, str]]:
        """Edges (parent, child) directed away from root, in depth-first preorder of the child."""
        return [(parent, node) for parent, node in self._depth_first(root) if parent is not None]

    # --- comparing trees ---

    def leaves(self) -> list[str]:
        """Nodes with a single neighbor, by number."""
        return sorted((node for node in self._adjacent if self.degree(node) == 1), key=int)

    def leaves_below(self, node: str, parent: str) -> list[str]:
        """Leaves reached from node without passing parent."""
        if self.degree(node) == 1:
            return [node]
        found = []
        for child in self._adjacent[node]:
            if child != parent:
                found += self.leaves_below(child, node)
        return found

    def splits(self) -> set[frozenset[str]]:
        """The groups of leaves that the inner edges separate.

        Each inner edge divides the leaves into two groups; the set holds the group without
        the smallest leaf. Two trees with the same splits have the same topology.
        """
        leaves = self.leaves()
        everything = set(leaves)
        result = set()
        for a, b in self.edges():
            side = set(self.leaves_below(b, a))
            if 1 < len(side) < len(everything) - 1:
                result.add(frozenset(everything - side if leaves[0] in side else side))
        return result

    def newick(self) -> str:
        """Topology in Newick format, e.g. '(1,((2,5),3),4);'.

        Written from the inner node next to the smallest leaf, with the children of every node
        ordered by their smallest leaf: trees with the same topology give the same string.
        """

        def subtree(node: str, parent: str | None) -> str:
            if self.degree(node) == 1:
                return node
            children = [child for child in self._adjacent[node] if child != parent]
            children.sort(key=lambda child: min(int(leaf) for leaf in self.leaves_below(child, node)))
            return "(" + ",".join(subtree(child, node) for child in children) + ")"

        return subtree(self.neighbors(self.leaves()[0])[0], None) + ";"


def robinson_foulds(first: Graph, second: Graph) -> int:
    """Robinson-Foulds distance: the number of splits found in only one of the two trees."""
    return len(first.splits() ^ second.splits())


def random_tree(nodes: int) -> Graph:
    """Random unrooted binary tree with the given even number of nodes and branch lengths 1 to 5.

    The tree is a caterpillar: the inner nodes form a path, and the leaves hang on it in random
    order. For up to 5 leaves (8 nodes) every unrooted binary tree has this shape.
    Draws from Python's random module, so random.seed makes it reproducible.
    """
    # An unrooted binary tree with n leaves has n - 2 inner nodes: 2n - 2 nodes, an even number
    if nodes < 4 or nodes % 2 != 0:
        raise ValueError(f"a binary tree needs an even number of nodes, at least 4, not {nodes}")
    leaves = nodes // 2 + 1
    free = list(range(1, leaves + 1))
    tree = Graph()

    def attach_random_leaf(node: int) -> None:
        leaf = free.pop(random.randint(0, len(free) - 1))
        tree.add_edge(str(leaf), str(node), random.randint(1, 5))

    if nodes == 4:
        for _ in range(3):
            attach_random_leaf(4)
        return tree

    first, last = leaves + 1, nodes
    for node in range(first, last + 1):
        attach_random_leaf(node)
        if node == first:
            attach_random_leaf(node)
        if node == last:
            tree.add_edge(str(free.pop()), str(node), random.randint(1, 5))
        else:
            tree.add_edge(str(node), str(node + 1), random.randint(1, 5))
    return tree


def first_inner_neighbor(tree: Graph, node: str) -> str:
    """The first neighbor of node that has three or more neighbors."""
    for neighbor in tree.neighbors(node):
        if tree.degree(neighbor) >= 3:
            return neighbor
    raise ValueError(f"node {node} has no inner node as neighbor")


def find_parent(tree: Graph, root: str, node: str) -> str:
    """The neighbor of node on the path to root."""
    if node == root:
        raise ValueError(f"node {node} is the root and has no parent")
    neighbors = tree.neighbors(node)
    if len(neighbors) == 1:
        return neighbors[0]
    for candidate in tree.dfs_nodes(root):
        if candidate in neighbors:
            return candidate
    raise ValueError(f"node {node} is not connected to the root {root}")


def find_children(tree: Graph, root: str, node: str) -> list[str]:
    """The neighbors of node away from root."""
    if node == root:
        return tree.neighbors(node)
    parent = find_parent(tree, root, node)
    return [neighbor for neighbor in tree.neighbors(node) if neighbor != parent]


# --- making a tree binary (M-step II b) ---


def _prune(tree: Graph, leaves: int) -> str | None:
    """Remove the first inner node (by number) with one or two neighbors and return it.

    A node with one neighbor is dropped; a node with two neighbors is replaced by one edge
    as long as the two. Returns None if every inner node has three or more neighbors.
    """
    for node in sorted(tree.nodes(), key=int)[leaves:]:
        if tree.degree(node) == 1:
            tree.remove_node(node)
            return node
        if tree.degree(node) == 2:
            a, b = tree.neighbors(node)
            length = tree.branch_length(a, node) + tree.branch_length(node, b)
            tree.remove_node(node)
            tree.add_edge(a, b, length)
            return node
    return None


def _introduce_node(tree: Graph, node: str, root: str, new_node: str, length: int) -> None:
    """Take load off node: new_node gets its place toward root and the first of its children."""
    parent = find_parent(tree, root, node)
    parent_length = tree.branch_length(node, parent)
    tree.remove_edge(node, parent)
    tree.add_edge(new_node, node, length)
    tree.add_edge(new_node, parent, parent_length)

    child = find_children(tree, root, node)[0]
    child_length = tree.branch_length(node, child)
    tree.remove_edge(node, child)
    tree.add_edge(child, new_node, child_length)


def _split_off_leaves(tree: Graph, hub: str, new_node: str, leaves: list[str], length: int) -> None:
    """Connect new_node to hub and move the given leaves from hub to new_node."""
    tree.add_edge(hub, new_node, length)
    for leaf in leaves:
        leaf_length = tree.branch_length(hub, leaf)
        tree.remove_edge(hub, leaf)
        tree.add_edge(new_node, leaf, leaf_length)


def create_bifurcating_tree(tree: Graph, root: str, length: int = 1) -> None:
    """Rearrange a tree with any node degrees, in place, into an unrooted binary tree.

    The maximum spanning tree of M-step II can give inner nodes one, two or many neighbors.
    Repeatedly an inner node with fewer than three neighbors is removed and inserted again
    next to a node with too many, with a branch of the given length; leaves that ended up
    in the middle of the tree are moved back to the edge in the same way.
    """
    leaves = len(tree.nodes()) // 2 + 1
    if leaves == 4:
        (other,) = {str(leaves + 1), str(leaves + 2)} - {root}
        if tree.degree(root) < tree.degree(other):
            root = other

    while True:
        pruned = _prune(tree, leaves)
        if pruned is None:
            break

        if pruned == root or tree.degree(root) > 3:
            # find an inner node with at most three neighbors to orient the tree
            nodes = sorted(tree.nodes(), key=int)
            inner = nodes[leaves:]
            for count, node in enumerate(inner, start=1):
                if tree.degree(node) <= 3:
                    new_root = node
                    break
                if count == len(inner):
                    # every inner node has more than three neighbors
                    if pruned == root:
                        new_root = node
                        _split_off_leaves(tree, node, root, nodes[:2], length)
                    else:
                        new_root = root
                        _split_off_leaves(tree, root, pruned, nodes[:2], length)
                    break
        else:
            new_root = root

        for node in tree.nodes():
            if (int(node) <= leaves and tree.degree(node) > 1) or (int(node) > leaves and tree.degree(node) > 3):
                _introduce_node(tree, node, new_root, pruned, length)
                break
