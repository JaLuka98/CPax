"""Construction tests for the 2D spatial tree of the Barnes-Hut force calculation."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cpax.mechanics._tree import (
    SpatialTree,
    TreeStatus,
    _child_geometry,
    _child_slot,
    _empty_tree,
    _input_status,
    bounding_square,
    build_tree,
)

# Unless a test says otherwise, the root is the square [-1, 1]^2. Its centre and
# half-width are dyadic, so every child centre and half-width down to depth ~20
# is exact in float32, and the geometry checks below can demand exact equality.
ROOT_CENTER = (0.0, 0.0)
ROOT_HALF_WIDTH = 1.0

# Direction of each child centre from its parent centre, by child slot:
# upper-left (0), upper-right (1), lower-left (2), lower-right (3).
SLOT_DIRECTIONS = np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])

# One particle in each quadrant of the root, deliberately not in slot order.
QUADRANT_POSITIONS = [[0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5]]

# The smallest cell that contains both particles is [0, 0.25]^2 at depth 3,
# so they are separated by four subdivisions into leaves at depth 4.
CLOSE_PAIR = [[0.1, 0.1], [0.2, 0.2]]
CLOSE_PAIR_DEPTH = 4
CLOSE_PAIR_NODES = 1 + 4 * CLOSE_PAIR_DEPTH

COINCIDENT_PAIR = [[0.3, -0.2], [0.3, -0.2]]


def build(
    positions,
    masses=None,
    *,
    root_center=ROOT_CENTER,
    root_half_width=ROOT_HALF_WIDTH,
    max_nodes=256,
    max_depth=16,
):
    """Build a float32 tree with unit masses (unless given) and generous default limits."""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 2)
    if masses is None:
        masses = np.ones(len(positions))
    return build_tree(
        jnp.asarray(positions),
        jnp.asarray(masses, dtype=jnp.float32),
        jnp.asarray(root_center, dtype=jnp.float32),
        jnp.asarray(root_half_width, dtype=jnp.float32),
        max_nodes=max_nodes,
        max_depth=max_depth,
    )


def assert_valid_tree(tree, positions, *, atol=0.0):
    """Check the invariants of a successful build and return each particle's leaf.

    The walk starts at the root and checks that every allocated node is reached
    exactly once, that children partition their parent and have higher indices,
    and that every particle lies in exactly one leaf, inside its closed square.
    ``atol`` allows for rounding of the child centres when the root is not dyadic.
    """
    assert int(tree.status) == TreeStatus.SUCCESS
    assert not bool(tree.failed)

    children = np.asarray(tree.children)
    particle_index = np.asarray(tree.particle_index)
    # float64 copies make the geometry checks themselves free of rounding.
    center = np.asarray(tree.center, dtype=np.float64)
    half_width = np.asarray(tree.half_width, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    num_nodes = int(tree.num_nodes)
    assert 1 <= num_nodes <= children.shape[0]

    # Nodes beyond num_nodes are never written.
    np.testing.assert_array_equal(children[num_nodes:], -1)
    np.testing.assert_array_equal(particle_index[num_nodes:], -1)
    np.testing.assert_array_equal(tree.mass[num_nodes:], 0)
    np.testing.assert_array_equal(tree.center_of_mass[num_nodes:], 0)

    visits = np.zeros(num_nodes, dtype=int)
    leaf_of_particle = {}
    stack = [0]
    while stack:
        node = stack.pop()
        visits[node] += 1
        node_children = children[node]
        if np.all(node_children == -1):
            particle = int(particle_index[node])
            if particle != -1:
                assert particle not in leaf_of_particle, f"particle {particle} is stored twice"
                leaf_of_particle[particle] = node
                assert np.all(np.abs(positions[particle] - center[node]) <= half_width[node] + atol)
        else:
            assert np.all(node_children != -1), "a node has some but not all children"
            assert particle_index[node] == -1, "an internal node holds a particle"
            assert np.all((node_children > node) & (node_children < num_nodes))
            np.testing.assert_array_equal(half_width[node_children], half_width[node] / 2)
            np.testing.assert_allclose(
                center[node_children],
                center[node] + SLOT_DIRECTIONS * half_width[node] / 2,
                rtol=0.0,
                atol=atol,
            )
            stack.extend(node_children.tolist())
    np.testing.assert_array_equal(visits, 1)
    assert sorted(leaf_of_particle) == list(range(len(positions)))

    # A node is only subdivided to separate particles, so every internal node
    # contains at least two. Children have higher indices than their parent,
    # so a reverse sweep sees all children before their parent.
    count = (particle_index[:num_nodes] != -1).astype(int)
    for node in reversed(range(num_nodes)):
        if children[node, 0] != -1:
            count[node] = count[children[node]].sum()
            assert count[node] >= 2
    assert count[0] == len(positions)

    return leaf_of_particle


def assert_in_bounds(tree):
    """Check that a (possibly failed) tree is in bounds and return its particles.

    Every child index points to an allocated node, nothing beyond ``num_nodes``
    is written, and no particle is stored twice.
    """
    children = np.asarray(tree.children)
    particle_index = np.asarray(tree.particle_index)
    num_nodes = int(tree.num_nodes)
    assert 1 <= num_nodes <= children.shape[0]
    assert np.all((children == -1) | ((children > 0) & (children < num_nodes)))
    np.testing.assert_array_equal(children[num_nodes:], -1)
    np.testing.assert_array_equal(particle_index[num_nodes:], -1)
    np.testing.assert_array_equal(tree.mass[num_nodes:], 0)
    np.testing.assert_array_equal(tree.center_of_mass[num_nodes:], 0)
    stored = particle_index[particle_index != -1].tolist()
    assert len(stored) == len(set(stored)), "a particle is stored twice"
    return set(stored)


def assert_moments(tree, positions, masses, *, rtol=1e-5):
    """Check the mass and centre of mass of every node in use.

    An occupied leaf holds exactly its particle's mass and position, and an
    empty leaf has no mass and its geometric centre as its centre of mass.
    Every internal node sums over its children, up to round-off: ``rtol`` is
    relative to the masses and to the extent of the positions.
    """
    children = np.asarray(tree.children)
    particle_index = np.asarray(tree.particle_index)
    mass = np.asarray(tree.mass)
    center_of_mass = np.asarray(tree.center_of_mass)
    num_nodes = int(tree.num_nodes)
    masses = np.asarray(masses, dtype=mass.dtype)
    positions = np.asarray(positions, dtype=center_of_mass.dtype).reshape(-1, 2)
    scale = max(np.abs(positions).max(initial=0.0), 1.0)

    for node in range(num_nodes):
        particle = int(particle_index[node])
        if np.all(children[node] == -1) and particle != -1:
            assert mass[node] == masses[particle]
            np.testing.assert_array_equal(center_of_mass[node], positions[particle])
        elif np.all(children[node] == -1):
            assert mass[node] == 0
            np.testing.assert_array_equal(center_of_mass[node], tree.center[node])
        else:
            # float64 references, so that only the tree's own round-off counts.
            child_mass = mass[children[node]].astype(np.float64)
            child_center_of_mass = center_of_mass[children[node]].astype(np.float64)
            np.testing.assert_allclose(mass[node], child_mass.sum(), rtol=rtol)
            np.testing.assert_allclose(
                center_of_mass[node],
                child_mass @ child_center_of_mass / child_mass.sum(),
                rtol=0.0,
                atol=rtol * scale,
            )


# Child ordering and geometry (#99, decision 8)


@pytest.mark.parametrize(
    ("position", "slot"),
    [
        ((-0.5, 0.5), 0),
        ((0.5, 0.5), 1),
        ((-0.5, -0.5), 2),
        ((0.5, -0.5), 3),
        # A point on a vertical splitting line goes right, on a horizontal one up.
        ((0.0, 0.0), 1),
        ((0.0, 0.5), 1),
        ((0.0, -0.5), 3),
        ((0.5, 0.0), 1),
        ((-0.5, 0.0), 0),
    ],
)
def test_child_slot_ordering_and_splitting_lines(position, slot):
    assert int(_child_slot(jnp.asarray(position), jnp.zeros(2))) == slot


@pytest.mark.parametrize("slot", range(4))
def test_child_geometry_matches_child_slot(slot):
    center = jnp.asarray([1.0, -2.0])
    child_center, child_half_width = _child_geometry(center, jnp.asarray(0.5), jnp.asarray(slot))
    np.testing.assert_array_equal(child_center, [1.0, -2.0] + 0.25 * SLOT_DIRECTIONS[slot])
    assert float(child_half_width) == 0.25
    assert int(_child_slot(child_center, center)) == slot


# Representation (#99, decision 9)


def test_tree_is_a_frozen_module_and_not_a_tuple():
    tree = build(QUADRANT_POSITIONS)
    assert isinstance(tree, SpatialTree)
    assert isinstance(tree, eqx.Module)
    # As a tuple, indexing, unpacking and the field order would be part of the API.
    assert not isinstance(tree, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tree.status = jnp.array(int(TreeStatus.MAX_DEPTH_EXCEEDED), dtype=jnp.int32)


def test_tree_records_its_depth_limit_as_static_data():
    tree = build(QUADRANT_POSITIONS, max_depth=7)
    assert tree.max_depth == 7
    assert isinstance(tree.max_depth, int)
    # Static data is part of the tree structure rather than a leaf, so jit and
    # vmap keep it a Python int, which can size the traversal stack.
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(tree))


# Construction


def test_empty_input_has_only_the_root():
    tree = build(np.zeros((0, 2)))
    assert int(tree.status) == TreeStatus.SUCCESS
    assert int(tree.num_nodes) == 1
    np.testing.assert_array_equal(tree.children, -1)
    np.testing.assert_array_equal(tree.particle_index, -1)
    np.testing.assert_array_equal(tree.center[0], ROOT_CENTER)
    assert float(tree.half_width[0]) == ROOT_HALF_WIDTH


def test_one_particle_is_stored_in_the_root():
    tree = build([[0.25, -0.5]])
    assert assert_valid_tree(tree, [[0.25, -0.5]]) == {0: 0}
    assert int(tree.num_nodes) == 1


def test_one_particle_per_quadrant_needs_one_subdivision():
    tree = build(QUADRANT_POSITIONS)
    assert_valid_tree(tree, QUADRANT_POSITIONS)
    assert int(tree.num_nodes) == 5
    # Slots 0-3 of the root hold the upper-left, upper-right, lower-left and
    # lower-right particle.
    np.testing.assert_array_equal(tree.particle_index[tree.children[0]], [1, 2, 3, 0])


def test_close_pair_needs_several_subdivisions():
    tree = build(CLOSE_PAIR)
    leaves = assert_valid_tree(tree, CLOSE_PAIR)
    assert int(tree.num_nodes) == CLOSE_PAIR_NODES
    np.testing.assert_array_equal(np.asarray(tree.half_width)[[leaves[0], leaves[1]]], 2.0**-CLOSE_PAIR_DEPTH)


def test_points_on_splitting_lines_and_root_boundary():
    positions = [
        [0.0, 0.0],  # Root centre: upper-right.
        [0.0, -1.0],  # Vertical splitting line and lower root edge: lower-right.
        [-1.0, 0.0],  # Horizontal splitting line and left root edge: upper-left.
        [-1.0, -1.0],  # Lower-left corner of the root.
    ]
    tree = build(positions)
    assert_valid_tree(tree, positions)
    np.testing.assert_array_equal(tree.particle_index[tree.children[0]], [2, 0, 3, 1])


@pytest.mark.parametrize("corner", [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)])
def test_root_square_is_closed(corner):
    positions = [corner, (0.0, 0.0)]
    assert_valid_tree(build(positions), positions)


@pytest.mark.parametrize("distribution", ["uniform", "gaussian"])
@pytest.mark.parametrize("seed", range(3))
def test_random_configurations_satisfy_tree_invariants(distribution, seed):
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        positions = rng.uniform(-1.0, 1.0, size=(200, 2))
    else:
        positions = np.clip(rng.normal(0.0, 0.1, size=(200, 2)), -1.0, 1.0)
    positions = positions.astype(np.float32)
    assert_valid_tree(build(positions, max_nodes=2048, max_depth=20), positions)


def test_invariants_hold_for_a_non_dyadic_root():
    rng = np.random.default_rng(3)
    root_center = np.array([0.3, -0.7])
    root_half_width = 2.5
    positions = (root_center + rng.uniform(-root_half_width, root_half_width, size=(200, 2))).astype(np.float32)
    tree = build(positions, root_center=root_center, root_half_width=root_half_width, max_nodes=2048)

    # Each child centre is its parent's centre plus an offset, rounded once.
    # Along the path to a leaf, these roundings of at most half an ulp add up,
    # so a point next to a splitting line may lie outside its leaf by up to
    # depth / 2 ulp of the coordinates; allow twice that.
    num_nodes = int(tree.num_nodes)
    depth = np.log2(root_half_width / float(tree.half_width[:num_nodes].min()))
    max_abs_coordinate = np.abs(root_center).max() + root_half_width
    assert_valid_tree(tree, positions, atol=depth * np.finfo(np.float32).eps * max_abs_coordinate)


def test_tree_geometry_does_not_depend_on_insertion_order():
    rng = np.random.default_rng(4)
    positions = rng.uniform(-1.0, 1.0, size=(100, 2)).astype(np.float32)
    masses = rng.uniform(0.1, 10.0, size=len(positions)).astype(np.float32)
    permutation = rng.permutation(len(positions))
    tree = build(positions, masses, max_nodes=1024)
    permuted = build(positions[permutation], masses[permutation], max_nodes=1024)
    leaves = assert_valid_tree(tree, positions)
    permuted_leaves = assert_valid_tree(permuted, positions[permutation])

    def cells(tree):
        """Return the sorted geometry and moments (x, y, half-width, mass, x_cm, y_cm) of all allocated nodes."""
        n = int(tree.num_nodes)
        columns = [tree.center[:n], tree.half_width[:n], tree.mass[:n], tree.center_of_mass[:n]]
        return sorted(map(tuple, np.column_stack(columns).tolist()))

    # Each node sums over its children in slot order, so even the moments
    # do not depend on the insertion order, bit for bit.
    assert cells(tree) == cells(permuted)
    for new, old in enumerate(permutation):
        np.testing.assert_array_equal(permuted.center[permuted_leaves[new]], tree.center[leaves[old]])
        assert permuted.half_width[permuted_leaves[new]] == tree.half_width[leaves[old]]


# Moments (#99, stage 2)

# In float32, (0.1 * x) / 0.1 != x for both coordinates of this particle, so
# a centre of mass computed as m * x / m would not be its position exactly.
ROUNDING_MASS = 0.1
ROUNDING_POSITION = (0.1, 0.2)


def test_root_carries_the_total_mass_and_center_of_mass():
    rng = np.random.default_rng(7)
    positions = rng.uniform(-1.0, 1.0, size=(200, 2)).astype(np.float32)
    masses = rng.uniform(0.1, 10.0, size=200).astype(np.float32)
    tree = build(positions, masses, max_nodes=2048, max_depth=20)
    np.testing.assert_allclose(tree.mass[0], masses.astype(np.float64).sum(), rtol=1e-5)
    np.testing.assert_allclose(
        tree.center_of_mass[0], np.average(positions.astype(np.float64), axis=0, weights=masses), atol=1e-5
    )


@pytest.mark.parametrize("distribution", ["uniform", "gaussian"])
@pytest.mark.parametrize("seed", range(3))
def test_internal_moments_are_sums_over_children(distribution, seed):
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        positions = rng.uniform(-1.0, 1.0, size=(200, 2))
    else:
        positions = np.clip(rng.normal(0.0, 0.1, size=(200, 2)), -1.0, 1.0)
    positions = positions.astype(np.float32)
    masses = rng.uniform(0.1, 10.0, size=200).astype(np.float32)
    tree = build(positions, masses, max_nodes=2048, max_depth=20)
    assert_valid_tree(tree, positions)
    assert_moments(tree, positions, masses)


def test_leaf_center_of_mass_is_exactly_the_particle_position():
    tree = build([ROUNDING_POSITION], [ROUNDING_MASS])
    assert float(tree.mass[0]) == np.float32(ROUNDING_MASS)
    np.testing.assert_array_equal(tree.center_of_mass[0], np.asarray(ROUNDING_POSITION, dtype=np.float32))

    positions = [ROUNDING_POSITION, (-0.5, -0.5)]
    masses = [ROUNDING_MASS, 3.0]
    tree = build(positions, masses)
    assert_moments(tree, positions, masses)


def test_empty_leaves_have_no_mass():
    # The close pair leaves three empty siblings at every level. An index of
    # -1 that wrapped around would give them the last particle's mass.
    masses = [1.0, 2.0]
    tree = build(CLOSE_PAIR, masses)
    leaves = assert_valid_tree(tree, CLOSE_PAIR)
    assert_moments(tree, CLOSE_PAIR, masses)
    num_nodes = int(tree.num_nodes)
    is_leaf = np.all(np.asarray(tree.children[:num_nodes]) == -1, axis=1)
    empty = is_leaf & (np.asarray(tree.particle_index[:num_nodes]) == -1)
    # All nodes except the root, the three cells of the chain and the two occupied leaves.
    assert empty.sum() == num_nodes - CLOSE_PAIR_DEPTH - len(leaves)
    np.testing.assert_array_equal(tree.mass[:num_nodes][empty], 0)
    np.testing.assert_array_equal(tree.center_of_mass[:num_nodes][empty], tree.center[:num_nodes][empty])
    np.testing.assert_allclose(tree.mass[0], 3.0)


def test_empty_input_has_a_massless_root():
    tree = build(np.zeros((0, 2)))
    np.testing.assert_array_equal(tree.mass, 0)
    np.testing.assert_array_equal(tree.center_of_mass[0], ROOT_CENTER)


def test_moments_of_a_failed_tree_cover_the_inserted_particles():
    tree = build(COINCIDENT_PAIR, [2.0, 3.0], max_depth=5)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    assert float(tree.mass[0]) == 2.0
    np.testing.assert_array_equal(tree.center_of_mass[0], np.asarray(COINCIDENT_PAIR[0], dtype=np.float32))


# Root square from the positions (#99, decision 2)

# In float32, the centre and half-extent of this pair round so that the upper
# particle lies 3e-5 outside the unpadded square.
ROUNDING_PAIR = [[1000.21326, 0.0], [1007.50824, 0.0]]


def assert_bounding_square(positions, center, half_width):
    """Check that the root is accepted by the tree, centred on the bounding box, and tight."""
    assert center.dtype == positions.dtype
    assert half_width.dtype == positions.dtype
    assert center.shape == (2,)
    assert half_width.shape == ()
    # The tree's own check, in the same floating-point arithmetic.
    assert int(_input_status(positions, center, half_width)) == TreeStatus.SUCCESS

    finfo = np.finfo(positions.dtype)
    lower = np.asarray(positions, dtype=np.float64).min(axis=0)
    upper = np.asarray(positions, dtype=np.float64).max(axis=0)
    half_extent = ((upper - lower) / 2).max()
    scale = np.abs(lower).max() + np.abs(upper).max()
    np.testing.assert_allclose(center, (lower + upper) / 2, rtol=0.0, atol=finfo.eps * scale)
    # Padded by a few ulps of the coordinates, and never zero.
    assert float(half_width) >= half_extent
    assert float(half_width) <= max(half_extent + 8 * finfo.eps * scale, finfo.smallest_normal)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset", [0.0, 1.0, -1e3, 7e4])
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_bounding_square_contains_all_positions(dtype, offset, scale):
    rng = np.random.default_rng(8)
    with jax.enable_x64(dtype == np.float64):
        square = jax.jit(bounding_square)
        for _ in range(10):
            positions = jnp.asarray(offset + scale * rng.standard_normal((50, 2)), dtype=dtype)
            assert_bounding_square(positions, *square(positions))


def test_bounding_square_covers_the_rounding_of_its_centre():
    positions = jnp.asarray(ROUNDING_PAIR, dtype=jnp.float32)
    # Without padding, the tree would reject its own root.
    center = 0.5 * positions.min(axis=0) + 0.5 * positions.max(axis=0)
    half_extent = jnp.max(0.5 * positions.max(axis=0) - 0.5 * positions.min(axis=0))
    assert int(_input_status(positions, center, half_extent)) == TreeStatus.PARTICLE_OUTSIDE_ROOT
    assert_bounding_square(positions, *bounding_square(positions))


# (3e38, -3e38): upper + lower overflows in float32, so the centre is computed from halves.
@pytest.mark.parametrize("position", [(0.0, 0.0), (0.3, -0.2), (7e4, -1e3), (3e38, -3e38)])
@pytest.mark.parametrize("count", [1, 3])
def test_bounding_square_of_equal_positions_has_a_positive_half_width(position, count):
    positions = jnp.asarray([position] * count, dtype=jnp.float32)
    center, half_width = bounding_square(positions)
    np.testing.assert_array_equal(center, np.asarray(position, dtype=np.float32))
    assert_bounding_square(positions, center, half_width)


def test_one_particle_in_a_bounding_square_is_stored_in_the_root():
    positions = jnp.asarray([[0.3, -0.2]], dtype=jnp.float32)
    tree = build_tree(positions, jnp.ones(1), *bounding_square(positions), max_nodes=1, max_depth=16)
    assert_valid_tree(tree, positions)


@pytest.mark.parametrize("position", [(0.0, 0.0), (0.3, -0.2)])
def test_coincident_particles_in_a_bounding_square_report_the_depth_failure(position):
    # At the origin, the root has the smallest normal half-width, and the
    # children quickly become subnormal or zero. Construction still ends
    # at max_depth with the depth failure.
    positions = jnp.asarray([position, position], dtype=jnp.float32)
    tree = build_tree(positions, jnp.ones(2), *bounding_square(positions), max_nodes=256, max_depth=40)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    assert assert_in_bounds(tree) == {0}


@pytest.mark.parametrize("seed", range(3))
def test_tree_in_a_bounding_square_satisfies_the_invariants(seed):
    rng = np.random.default_rng(seed)
    positions = jnp.asarray([3.7, -1.3] + 0.2 * rng.standard_normal((200, 2)), dtype=jnp.float32)
    masses = jnp.asarray(rng.uniform(0.1, 10.0, size=200), dtype=jnp.float32)
    root_center, root_half_width = bounding_square(positions)
    tree = build_tree(positions, masses, root_center, root_half_width, max_nodes=2048, max_depth=20)

    # The root is not dyadic, so allow for the rounding of the child centres
    # (see test_invariants_hold_for_a_non_dyadic_root).
    num_nodes = int(tree.num_nodes)
    depth = np.log2(float(root_half_width) / float(tree.half_width[:num_nodes].min()))
    max_abs_coordinate = float(jnp.abs(root_center).max() + root_half_width)
    assert_valid_tree(tree, positions, atol=depth * np.finfo(np.float32).eps * max_abs_coordinate)
    assert_moments(tree, positions, masses)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_positions_in_a_bounding_square_give_their_own_status(value):
    # The bounding square of such positions is not finite either, but the
    # status names the positions as the cause.
    positions = jnp.asarray([[0.0, 0.0], [value, 0.5]], dtype=jnp.float32)
    tree = build_tree(positions, jnp.ones(2), *bounding_square(positions), max_nodes=16, max_depth=16)
    assert int(tree.status) == TreeStatus.NON_FINITE_POSITIONS


def test_positions_near_the_largest_float_give_an_invalid_root():
    # The padded half-width overflows. The tree reports this instead of
    # building from a non-finite root.
    largest = np.finfo(np.float32).max
    positions = jnp.asarray([[-largest, 0.0], [largest, 0.0]], dtype=jnp.float32)
    center, half_width = bounding_square(positions)
    assert np.all(np.isfinite(center))
    tree = build_tree(positions, jnp.ones(2), center, half_width, max_nodes=16, max_depth=16)
    assert int(tree.status) == TreeStatus.INVALID_ROOT


@pytest.mark.parametrize("shape", [(3,), (3, 3), (0, 2)])
def test_bounding_square_needs_at_least_one_position_of_shape_2(shape):
    with pytest.raises(ValueError, match="positions"):
        bounding_square(jnp.zeros(shape))


def test_bounding_square_needs_floating_point_positions():
    with pytest.raises(TypeError, match="positions"):
        bounding_square(jnp.zeros((3, 2), dtype=jnp.int32))


# Failures during construction (#99, decision 11)


def test_leaves_at_max_depth_are_allowed():
    # max_depth is the depth of the deepest node that may be created.
    assert_valid_tree(build(CLOSE_PAIR, max_depth=CLOSE_PAIR_DEPTH), CLOSE_PAIR)


def test_one_level_too_few_reports_the_depth_failure():
    tree = build(CLOSE_PAIR, max_depth=CLOSE_PAIR_DEPTH - 1)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    # The second particle could not be placed, and the status says so.
    assert assert_in_bounds(tree) == {0}


def test_depth_limit_counts_the_levels_above_an_existing_leaf():
    # The first two particles subdivide the root, so the third one starts at
    # an occupied leaf at depth 1 instead of at the root.
    positions = [[-0.5, -0.5], *CLOSE_PAIR]
    assert_valid_tree(build(positions, max_depth=CLOSE_PAIR_DEPTH), positions)
    tree = build(positions, max_depth=CLOSE_PAIR_DEPTH - 1)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    assert assert_in_bounds(tree) == {0, 1}


def test_exactly_enough_nodes_are_allowed():
    # max_nodes counts every node, including the root.
    assert_valid_tree(build(CLOSE_PAIR, max_nodes=CLOSE_PAIR_NODES), CLOSE_PAIR)


def test_one_node_too_few_reports_the_capacity_failure():
    tree = build(CLOSE_PAIR, max_nodes=CLOSE_PAIR_NODES - 1)
    assert int(tree.status) == TreeStatus.NODE_CAPACITY_EXCEEDED
    assert assert_in_bounds(tree) == {0}


def test_coincident_particles_report_the_depth_failure():
    max_depth = 5
    tree = build(COINCIDENT_PAIR, max_depth=max_depth, max_nodes=1 + 4 * max_depth)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    assert bool(tree.failed)
    # Every allowed level was subdivided before giving up, and the first
    # particle is still in the tree.
    assert int(tree.num_nodes) == 1 + 4 * max_depth
    assert assert_in_bounds(tree) == {0}


def test_depth_failure_takes_precedence_over_capacity():
    # The second subdivision would exceed both limits. More nodes would not
    # help, so the status names the depth.
    tree = build(COINCIDENT_PAIR, max_depth=1, max_nodes=5)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED


def test_too_few_nodes_reports_the_capacity_failure_without_writing_out_of_bounds():
    tree = build(QUADRANT_POSITIONS, max_nodes=4)
    assert int(tree.status) == TreeStatus.NODE_CAPACITY_EXCEEDED
    assert bool(tree.failed)
    assert int(tree.num_nodes) == 1
    assert assert_in_bounds(tree) == {0}


def test_construction_stops_at_the_first_failure():
    positions = [*COINCIDENT_PAIR, [-0.5, 0.5]]
    tree = build(positions, max_depth=3)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    # The third particle is not inserted after the failure.
    assert assert_in_bounds(tree) == {0}


@pytest.mark.parametrize("max_nodes", [13, 64])
def test_occupied_leaf_after_a_failure_changes_neither_tree_nor_status(max_nodes):
    # The coincident pair fails at max_depth with 13 nodes. The last particle
    # then reaches the leaf of the first one: it must not subdivide that leaf
    # (64 nodes) or report the capacity instead (13 nodes).
    positions = [[-0.5, 0.5], *COINCIDENT_PAIR, [-0.4, 0.6]]
    tree = build(positions, max_depth=3, max_nodes=max_nodes)
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED
    assert int(tree.num_nodes) == 13
    assert assert_in_bounds(tree) == {0, 1}


# Input validation (#99, decision 10)


@pytest.mark.parametrize("shape", [(3,), (3, 1), (3, 3), (3, 2, 1)])
def test_positions_must_have_shape_n_by_2(shape):
    with pytest.raises(ValueError, match="positions"):
        build_tree(jnp.zeros(shape), jnp.ones(3), jnp.zeros(2), 1.0, max_nodes=16, max_depth=16)


def test_positions_must_be_floating_point():
    with pytest.raises(TypeError, match="positions"):
        build_tree(jnp.zeros((3, 2), dtype=jnp.int32), jnp.ones(3), jnp.zeros(2), 1.0, max_nodes=16, max_depth=16)


@pytest.mark.parametrize("shape", [(), (2,), (4,), (3, 1)])
def test_masses_must_have_one_entry_per_particle(shape):
    with pytest.raises(ValueError, match="masses"):
        build_tree(jnp.zeros((3, 2)), jnp.ones(shape), jnp.zeros(2), 1.0, max_nodes=16, max_depth=16)


def test_masses_must_be_floating_point():
    with pytest.raises(TypeError, match="masses"):
        build_tree(jnp.zeros((3, 2)), jnp.ones(3, dtype=jnp.int32), jnp.zeros(2), 1.0, max_nodes=16, max_depth=16)


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 1)])
def test_root_center_must_be_two_dimensional(shape):
    with pytest.raises(ValueError, match="root_center"):
        build_tree(jnp.zeros((3, 2)), jnp.ones(3), jnp.zeros(shape), 1.0, max_nodes=16, max_depth=16)
    with pytest.raises(ValueError, match="root_center"):
        _empty_tree(jnp.zeros(shape), 1.0, max_nodes=16, max_depth=4)


def test_root_center_of_an_empty_tree_must_be_floating_point():
    # build_tree casts the root centre to the dtype of the positions, so only
    # a direct call of _empty_tree can pass an integer centre.
    with pytest.raises(TypeError, match="root_center"):
        _empty_tree(jnp.zeros(2, dtype=jnp.int32), 1.0, max_nodes=16, max_depth=4)


def test_root_half_width_must_be_scalar():
    with pytest.raises(ValueError, match="root_half_width"):
        build_tree(jnp.zeros((3, 2)), jnp.ones(3), jnp.zeros(2), jnp.ones(2), max_nodes=16, max_depth=16)


@pytest.mark.parametrize("name", ["max_nodes", "max_depth"])
@pytest.mark.parametrize("value", [0, -1, True, 2.0])
def test_limits_must_be_positive_integers(name, value):
    limits = {"max_nodes": 16, "max_depth": 4, name: value}
    with pytest.raises(ValueError, match=name):
        build_tree(jnp.zeros((3, 2)), jnp.ones(3), jnp.zeros(2), 1.0, **limits)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_positions_give_their_own_status(value):
    tree = build([[0.0, 0.0], [value, 0.5]])
    assert int(tree.status) == TreeStatus.NON_FINITE_POSITIONS
    # Construction does not start: no particle is inserted.
    assert int(tree.num_nodes) == 1
    assert assert_in_bounds(tree) == set()
    np.testing.assert_array_equal(tree.mass, 0)


@pytest.mark.parametrize(
    ("root_center", "root_half_width"),
    [
        ((0.0, 0.0), 0.0),
        ((0.0, 0.0), -1.0),
        ((0.0, 0.0), np.nan),
        ((0.0, 0.0), np.inf),
        ((np.nan, 0.0), 1.0),
        ((0.0, np.inf), 1.0),
    ],
)
def test_invalid_root_gives_its_own_status(root_center, root_half_width):
    tree = build([[0.0, 0.0]], root_center=root_center, root_half_width=root_half_width)
    assert int(tree.status) == TreeStatus.INVALID_ROOT
    assert assert_in_bounds(tree) == set()


@pytest.mark.parametrize(
    "position",
    [
        (np.nextafter(np.float32(1.0), np.float32(2.0)), 0.0),
        (0.0, -np.nextafter(np.float32(1.0), np.float32(2.0))),
        (5.0, 5.0),
    ],
)
def test_particle_outside_root_gives_its_own_status(position):
    tree = build([[0.0, 0.0], position])
    assert int(tree.status) == TreeStatus.PARTICLE_OUTSIDE_ROOT
    assert assert_in_bounds(tree) == set()


def test_input_status_priority():
    # Non-finite positions come first: a root derived from such positions
    # (stage 2) is not finite either, and the cause is the positions.
    tree = build([[np.nan, 0.0]], root_half_width=-1.0)
    assert int(tree.status) == TreeStatus.NON_FINITE_POSITIONS
    # Without a valid root, "outside" has no meaning.
    tree = build([[5.0, 0.0]], root_half_width=-1.0)
    assert int(tree.status) == TreeStatus.INVALID_ROOT


# JAX transformations and precision


def test_build_tree_under_jit_matches_eager_and_reports_status():
    build_jit = jax.jit(build_tree, static_argnames=("max_nodes", "max_depth"))
    rng = np.random.default_rng(5)
    positions = jnp.asarray(rng.uniform(-1.0, 1.0, size=(50, 2)), dtype=jnp.float32)
    masses = jnp.asarray(rng.uniform(0.1, 10.0, size=50), dtype=jnp.float32)
    root_center = jnp.zeros(2)
    eager = build_tree(positions, masses, root_center, 1.0, max_nodes=512, max_depth=16)
    jitted = build_jit(positions, masses, root_center, 1.0, max_nodes=512, max_depth=16)
    jax.tree.map(np.testing.assert_array_equal, jitted, eager)

    # Data-dependent failures are status codes, not exceptions, under jit.
    non_finite = build_jit(positions.at[3, 1].set(jnp.nan), masses, root_center, 1.0, max_nodes=512, max_depth=16)
    assert int(non_finite.status) == TreeStatus.NON_FINITE_POSITIONS
    too_deep = build_jit(
        jnp.asarray(CLOSE_PAIR), masses[:2], root_center, 1.0, max_nodes=512, max_depth=CLOSE_PAIR_DEPTH - 1
    )
    assert int(too_deep.status) == TreeStatus.MAX_DEPTH_EXCEEDED


def test_build_tree_under_vmap_matches_individual_builds():
    configurations = np.asarray([QUADRANT_POSITIONS[:2], CLOSE_PAIR, COINCIDENT_PAIR], dtype=np.float32)

    masses = np.asarray([[1.0, 2.0], [0.5, 4.0], [3.0, 0.25]], dtype=np.float32)

    def build_one(positions, masses):
        return build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=64, max_depth=6)

    trees = jax.vmap(build_one)(jnp.asarray(configurations), jnp.asarray(masses))
    np.testing.assert_array_equal(
        trees.status, [TreeStatus.SUCCESS, TreeStatus.SUCCESS, TreeStatus.MAX_DEPTH_EXCEEDED]
    )
    for k, positions in enumerate(configurations):
        single = build_one(jnp.asarray(positions), jnp.asarray(masses[k]))
        jax.tree.map(lambda batched, one, k=k: np.testing.assert_array_equal(batched[k], one), trees, single)


def equations(jaxpr):
    """Yield every equation of ``jaxpr``, including those inside loops and branches."""
    for equation in jaxpr.eqns:
        yield equation
        for parameter in equation.params.values():
            # lax.cond stores its branches as a tuple, the loops a single closed jaxpr.
            for value in parameter if isinstance(parameter, tuple) else (parameter,):
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    yield from equations(inner)


def test_search_for_a_leaf_does_not_carry_the_node_arrays():
    # An array that is only read must not be loop state or pass through a
    # lax.cond: XLA copied whole node arrays at each level of the search then.
    # This changes the speed but not the tree, so the test inspects the program.
    max_nodes = 97

    def build_one(positions, masses):
        return build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=max_nodes, max_depth=6)

    jaxpr = jax.make_jaxpr(build_one)(jnp.zeros((3, 2)), jnp.ones(3)).jaxpr
    returns_node_arrays = {"cond": [], "while": []}
    for equation in equations(jaxpr):
        if equation.primitive.name in returns_node_arrays:
            shapes = [variable.aval.shape for variable in equation.outvars]
            returns_node_arrays[equation.primitive.name].append(any(max_nodes in shape for shape in shapes))

    assert not any(returns_node_arrays["cond"])
    # The search is the only loop without node arrays; the subdivisions and
    # the moments write to them.
    assert returns_node_arrays["while"].count(False) == 1


def test_tree_geometry_has_the_dtype_of_the_positions():
    rng = np.random.default_rng(6)
    with jax.enable_x64(True):
        positions = jnp.asarray(rng.uniform(-1.0, 1.0, size=(50, 2)), dtype=jnp.float64)
        masses = jnp.asarray(rng.uniform(0.1, 10.0, size=50), dtype=jnp.float64)
        tree = build_tree(positions, masses, jnp.zeros(2, dtype=jnp.float64), 1.0, max_nodes=512, max_depth=16)
        assert tree.center.dtype == jnp.float64
        assert tree.half_width.dtype == jnp.float64
        assert tree.mass.dtype == jnp.float64
        assert tree.center_of_mass.dtype == jnp.float64
        assert tree.children.dtype == jnp.int32
        assert tree.particle_index.dtype == jnp.int32
        assert tree.status.dtype == jnp.int32
        assert_valid_tree(tree, positions)
        assert_moments(tree, positions, masses, rtol=1e-13)

        coincident = build_tree(
            jnp.asarray(COINCIDENT_PAIR, dtype=jnp.float64), masses[:2], jnp.zeros(2), 1.0, max_nodes=512, max_depth=16
        )
        assert int(coincident.status) == TreeStatus.MAX_DEPTH_EXCEEDED

        # A float64 root or float64 masses do not promote a float32 tree.
        single = build_tree(
            positions.astype(jnp.float32), masses, jnp.zeros(2, dtype=jnp.float64), 1.0, max_nodes=512, max_depth=16
        )
        assert single.center.dtype == jnp.float32
        assert single.mass.dtype == jnp.float32
        assert single.center_of_mass.dtype == jnp.float32
