"""Comparison of the tree construction with an independent reference, the insertion of one particle at a time."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from insertion_tree import build_tree_by_insertion

from cpax.mechanics import BarnesHutGravity
from cpax.mechanics._tree import TreeStatus, bounding_square, build_tree

# Compiled once per number of particles and dtype, not once per test.
LIMITS = ("max_nodes", "max_depth")
build = jax.jit(build_tree, static_argnames=LIMITS)
build_reference = jax.jit(build_tree_by_insertion, static_argnames=LIMITS)

KINDS = ["gaussian", "pairs", "grid", "line", "boundary"]


def sample(kind, count, seed):
    """Return float64 positions and masses for one kind of configuration."""
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(count, 2))
    if kind == "pairs":
        # The second half of the particles are close neighbours of the first.
        partners = positions[: count // 2]
        positions[count - count // 2 :] = partners + 1e-4 * rng.normal(size=partners.shape)
    elif kind == "grid":
        # Distinct multiples of 1/16: every one lies on splitting lines of the root [-1, 1]^2.
        columns, rows = np.unravel_index(rng.permutation(33 * 33)[:count], (33, 33))
        positions = np.stack([columns, rows], axis=1) / 16.0 - 1.0
    elif kind == "line":
        positions[:, 1] = 0.0
    elif kind == "boundary":
        # On the four edges of the root [-1, 1]^2, starting with its corners.
        positions = rng.uniform(-1.0, 1.0, size=(count, 2))
        positions[np.arange(count), rng.integers(0, 2, size=count)] = rng.choice([-1.0, 1.0], size=count)
        corners = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
        positions[:4] = corners[:count]
    return positions, rng.uniform(0.5, 2.0, size=count)


def root_of(kind, positions):
    """Return the root square: [-1, 1]^2 for the kinds that are defined by it, and the bounding square otherwise."""
    if kind in ("grid", "boundary"):
        return jnp.zeros(2, dtype=positions.dtype), jnp.ones((), dtype=positions.dtype)
    return bounding_square(positions)


def default_depth(dtype):
    """Return the default ``max_depth`` of ``BarnesHutGravity``."""
    return int(np.finfo(dtype).nmant) + 1


def assert_same_tree(tree, reference, positions):
    """Check that two successful trees have the same cells, leaves, node count and moments.

    The order of the nodes may differ, so both trees are walked together from
    their roots. Geometry and particles must be equal, and the moments may
    differ by round-off.
    """
    assert int(tree.status) == int(reference.status) == TreeStatus.SUCCESS
    assert int(tree.num_nodes) == int(reference.num_nodes)

    names = ("children", "particle_index", "center", "half_width", "mass", "center_of_mass")
    new, old = ({name: np.asarray(getattr(t, name)) for name in names} for t in (tree, reference))
    eps = np.finfo(new["mass"].dtype).eps
    scale = np.abs(np.asarray(positions)).max()

    visited = 0
    stack = [(0, 0)]
    while stack:
        i, j = stack.pop()
        visited += 1
        np.testing.assert_array_equal(new["center"][i], old["center"][j])
        assert new["half_width"][i] == old["half_width"][j]
        assert new["particle_index"][i] == old["particle_index"][j]
        np.testing.assert_allclose(new["mass"][i], old["mass"][j], rtol=16 * eps)
        np.testing.assert_allclose(new["center_of_mass"][i], old["center_of_mass"][j], rtol=0.0, atol=16 * eps * scale)

        assert (new["children"][i, 0] == -1) == (old["children"][j, 0] == -1)
        if new["children"][i, 0] != -1:
            stack.extend(zip(new["children"][i].tolist(), old["children"][j].tolist(), strict=True))
    assert visited == int(tree.num_nodes)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count", [1, 2, 17, 200])
@pytest.mark.parametrize("kind", KINDS)
def test_tree_is_the_same_as_by_insertion(kind, count, dtype):
    with jax.enable_x64(dtype == np.float64):
        max_depth = default_depth(dtype)
        limits = {
            "max_nodes": BarnesHutGravity.worst_case_max_nodes(count, max_depth=max_depth),
            "max_depth": max_depth,
        }
        for seed in range(3):
            positions, masses = (jnp.asarray(values, dtype=dtype) for values in sample(kind, count, seed))
            root = root_of(kind, positions)
            tree = build(positions, masses, *root, **limits)
            assert_same_tree(tree, build_reference(positions, masses, *root, **limits), positions)


@pytest.mark.parametrize("max_depth", [2, 15, 16, 30, 31, 46])
def test_particles_that_separate_at_the_last_level(max_depth):
    # The path of a particle is sorted in words of 15 levels, so these depths
    # fill a word exactly or start a new one. The pair shares the cell
    # [0, 2 * side]^2 at max_depth - 1. Its coordinates are powers of two (or
    # three times one), so they and all cells are exact in float32.
    side = 2.0 ** (1 - max_depth)
    positions = jnp.asarray(
        [[-0.5, 0.5], [1.5 * side, 0.5 * side], [0.5, -0.5], [0.5 * side, 0.5 * side], [-0.5, -0.5]], dtype=jnp.float32
    )
    masses = jnp.arange(1.0, 6.0, dtype=jnp.float32)
    root = jnp.zeros(2), jnp.ones(())
    limits = {"max_nodes": 256, "max_depth": max_depth}
    tree = build(positions, masses, *root, **limits)
    assert_same_tree(tree, build_reference(positions, masses, *root, **limits), positions)
    # Four children of the root, and four more at each of the next levels.
    assert int(tree.num_nodes) == 1 + 4 * max_depth

    too_shallow = build(positions, masses, *root, max_nodes=256, max_depth=max_depth - 1)
    assert int(too_shallow.status) == TreeStatus.MAX_DEPTH_EXCEEDED


@pytest.mark.parametrize("kind", KINDS)
def test_exactly_the_nodes_of_the_reference_are_enough(kind):
    positions, masses = (jnp.asarray(values, dtype=jnp.float32) for values in sample(kind, 17, 5))
    root = root_of(kind, positions)
    reference = build_reference(positions, masses, *root, max_nodes=1024, max_depth=24)
    num_nodes = int(reference.num_nodes)

    exact = build(positions, masses, *root, max_nodes=num_nodes, max_depth=24)
    assert_same_tree(exact, reference, positions)
    one_too_few = build(positions, masses, *root, max_nodes=num_nodes - 1, max_depth=24)
    assert int(one_too_few.status) == TreeStatus.NODE_CAPACITY_EXCEEDED


@pytest.mark.parametrize("count", [1024, 16384])
def test_masses_of_large_cells_are_accurate(count):
    # The rounding errors of a plain sum over N equal masses all have the same
    # sign for long stretches and grow like N: 4e-5 for this case at 16384.
    # Summing over the children of each cell keeps them near eps.
    rng = np.random.default_rng(9)
    positions = jnp.asarray(rng.uniform(-1.0, 1.0, size=(count, 2)), dtype=jnp.float32)
    masses = jnp.full(count, 0.1, dtype=jnp.float32)
    tree = build(positions, masses, jnp.zeros(2), jnp.ones(()), max_nodes=8 * count, max_depth=24)
    assert int(tree.status) == TreeStatus.SUCCESS

    # Number of particles in every cell, from the last node to the root.
    num_nodes = int(tree.num_nodes)
    children = np.asarray(tree.children[:num_nodes])
    particles = (np.asarray(tree.particle_index[:num_nodes]) != -1).astype(int)
    for node in reversed(range(num_nodes)):
        if children[node, 0] != -1:
            particles[node] = particles[children[node]].sum()
    assert particles[0] == count
    np.testing.assert_allclose(tree.mass[:num_nodes], particles * float(masses[0]), rtol=1e-6)
