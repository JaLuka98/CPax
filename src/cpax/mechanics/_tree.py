"""Flat-array quadtree for Barnes-Hut force calculations."""

import dataclasses
from enum import IntEnum
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Integer

from cpax._validation import positive_integer


class TreeStatus(IntEnum):
    """Outcome of building a :class:`SpatialTree`.

    The status names exactly one cause: first a problem with the input, then
    the depth limit, then the node capacity. Like
    :class:`cpax.results.SolutionStatus`, the code is stored as an integer
    array, so that it can be inspected under JAX transformations.

    ``SUCCESS``
        The tree contains every particle.
    ``NODE_CAPACITY_EXCEEDED``
        The tree needs more than ``max_nodes`` nodes.
    ``MAX_DEPTH_EXCEEDED``
        Two particles share a cell at ``max_depth``, for example coincident
        particles. More nodes would not separate them.
    ``NON_FINITE_POSITIONS``
        A particle coordinate is NaN or infinite.
    ``INVALID_ROOT``
        The positions are too large for their floating-point dtype: the root
        square that contains them overflows.
    ``PARTICLE_OUTSIDE_ROOT``
        Internal check: a particle lies outside the root square. This cannot
        happen in a tree from ``BarnesHutGravity``, which derives the root
        square from the positions.
    """

    SUCCESS = 0
    NODE_CAPACITY_EXCEEDED = 1
    MAX_DEPTH_EXCEEDED = 2
    NON_FINITE_POSITIONS = 3
    INVALID_ROOT = 4
    PARTICLE_OUTSIDE_ROOT = 5


class SpatialTree(eqx.Module):
    """Flat-array representation of a 2D spatial tree (quadtree).

    ``BarnesHutGravity.build_tree`` returns a tree for inspection and
    plotting. A tree is read-only: users never create or change one. It is an
    Equinox module and therefore a JAX PyTree.

    Every per-node array has the fixed length ``max_nodes`` along its first
    axis, and only the first ``num_nodes`` entries are in use. Node 0 is the
    root. The nodes are stored level by level, and the four children of a node
    follow each other, so every child has a higher index than its parent. A
    node has either all four children or none.

    ``children``
        Node indices of the upper-left, upper-right, lower-left and
        lower-right child, in this order. A row of -1 marks a leaf.
    ``particle_index``
        Index of the particle in an occupied leaf; -1 for all other nodes.
    ``center``, ``half_width``
        Centre and half-width of each node's closed square.
    ``mass``, ``center_of_mass``
        Total mass of the particles in each node and their centre of mass. A
        node without mass (an empty leaf or an unused node) has its geometric
        centre as its centre of mass.
    ``num_nodes``
        Number of nodes in use, including the root.
    ``max_depth``
        Depth of the deepest node that construction may create. The root has
        depth 0.
    ``status``
        Integer :class:`TreeStatus` code. Anything but ``SUCCESS`` means that
        the tree could not be built. It then consists of the root alone,
        without particles and without mass. :attr:`is_success` is the short
        form.
    """

    # The jaxtyping annotations document shapes; they are not checked at
    # runtime. "node" has length max_nodes.

    children: Integer[Array, "node 4"]
    particle_index: Integer[Array, " node"]
    center: Float[Array, "node 2"]
    half_width: Float[Array, " node"]
    # The monopole moments for the force calculation.
    mass: Float[Array, " node"]
    center_of_mass: Float[Array, "node 2"]
    num_nodes: Integer[Array, ""]
    # Static, like max_nodes, the length of the node axis: it fixes the stack
    # size of the traversal in tree_forces().
    max_depth: int = eqx.field(static=True)
    status: Integer[Array, ""]

    @property
    def is_success(self) -> Bool[Array, ""]:
        """JAX-compatible indicator that the tree was built and contains every particle."""
        return jnp.equal(self.status, int(TreeStatus.SUCCESS))


# The construction helpers below are module functions rather than methods, so
# that the public class holds only data. Trees are updated with
# dataclasses.replace, which creates a new module instead of mutating one.


def _empty_tree(
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""] | float,
    *,
    max_nodes: int,
    max_depth: int,
) -> SpatialTree:
    """Allocate a spatial tree containing only the root node.

    Only shapes, dtypes and the limits are checked here, because they are
    static. :func:`build_tree` checks the values of the root.
    """
    root_center = jnp.asarray(root_center)

    # Quadtrees only (#99, decision 7); an octree is a follow-up.
    if root_center.shape != (2,):
        raise ValueError("root_center must have shape (2,): only 2D trees are supported.")
    if root_center.dtype.kind != "f":
        raise TypeError("root_center must be floating-point.")
    root_half_width = jnp.asarray(root_half_width, dtype=root_center.dtype)
    if root_half_width.shape != ():
        raise ValueError("root_half_width must be a scalar.")
    max_nodes = positive_integer("max_nodes", max_nodes)
    max_depth = positive_integer("max_depth", max_depth)

    center = jnp.zeros((max_nodes, 2), dtype=root_center.dtype).at[0].set(root_center)
    return SpatialTree(
        children=jnp.full((max_nodes, 4), -1, dtype=jnp.int32),
        particle_index=jnp.full((max_nodes,), -1, dtype=jnp.int32),
        center=center,
        half_width=jnp.zeros((max_nodes,), dtype=root_center.dtype).at[0].set(root_half_width),
        # No node has mass yet.
        mass=jnp.zeros((max_nodes,), dtype=root_center.dtype),
        center_of_mass=center,
        num_nodes=jnp.array(1, dtype=jnp.int32),
        status=jnp.array(int(TreeStatus.SUCCESS), dtype=jnp.int32),
        max_depth=max_depth,
    )


# _child_slot() and _child_geometry() are the only code that encodes the child
# ordering (#99, decision 8); the construction below uses both.


def _child_slot(
    position: Float[Array, " 2"],
    center: Float[Array, " 2"],
) -> Integer[Array, ""]:
    """Return the child slot of the cell centred at ``center`` that contains ``position``.

    Slots are ordered upper-left (0), upper-right (1), lower-left (2) and
    lower-right (3). By convention, a point on the vertical splitting line
    goes right and a point on the horizontal splitting line goes up.
    """
    # Bit 0 of the slot means "right", bit 1 means "lower".
    is_right = position[0] >= center[0]
    is_lower = position[1] < center[1]

    return is_right.astype(jnp.int32) + 2 * is_lower.astype(jnp.int32)


def _child_geometry(
    center: Float[Array, " 2"],
    half_width: Float[Array, ""],
    slot: Integer[Array, ""] | int,
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    """Return the centre and half-width of the child in ``slot``.

    The two helpers agree: ``_child_slot(child_center, center) == slot``.
    """
    # Decode the bits of _child_slot(): right is +x, lower is -y.
    is_right = slot & 1
    is_lower = (slot >> 1) & 1
    direction = jnp.stack([2 * is_right - 1, 1 - 2 * is_lower])

    child_half_width = half_width / 2
    child_center = center + direction * child_half_width

    return child_center, child_half_width


# The tree does not depend on the order of the particles, so it is built for all
# of them at once (#126; sorted keys for tree codes go back to Warren & Salmon
# 1993): sort the particles by their paths through the tree, and then create
# all cells of one level in a single step. In the sorted order, the particles
# of every cell are neighbours.

# Each level of a path takes two bits, and an int32 has room for 15 of them next
# to its sign. JAX has no 64-bit integers unless x64 is enabled.
_LEVELS_PER_KEY = 15


def _particle_paths(
    positions: Float[Array, "particle 2"],
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""],
    max_depth: int,
) -> Integer[Array, "level particle"]:
    """Return the path of every particle: row ``k`` holds its child slots in the cells at depth ``k``.

    The paths go down to cells at ``max_depth``, whether or not the tree needs them.
    """

    def descend(
        cells: tuple[Float[Array, "particle 2"], Float[Array, " particle"]], _: None
    ) -> tuple[tuple[Float[Array, "particle 2"], Float[Array, " particle"]], Integer[Array, " particle"]]:
        center, half_width = cells
        slot = jax.vmap(_child_slot)(positions, center)
        return jax.vmap(_child_geometry)(center, half_width, slot), slot

    root = (jnp.broadcast_to(root_center, positions.shape), jnp.broadcast_to(root_half_width, positions.shape[:1]))
    _, paths = jax.lax.scan(descend, root, length=max_depth)
    return paths


def _path_order(paths: Integer[Array, "level particle"]) -> Integer[Array, " particle"]:
    """Return the indices that sort the particles by their paths, the slot at the root first (Morton order)."""
    keys = []
    for first in range(0, paths.shape[0], _LEVELS_PER_KEY):
        levels = paths[first : first + _LEVELS_PER_KEY]
        # The slots are the digits of a number in base 4.
        place_values = 4 ** jnp.arange(levels.shape[0] - 1, -1, -1, dtype=jnp.int32)
        keys.append(place_values @ levels)
    # jnp.lexsort takes the most significant key last.
    return jnp.lexsort(keys[::-1]).astype(jnp.int32)


def _deepest_shared_cells(
    sorted_paths: Integer[Array, "level particle"],
) -> tuple[Integer[Array, " particle"], Integer[Array, " particle"]]:
    """Return the depth of the deepest cell that each particle shares with its predecessor and with its successor.

    Two particles share the root (depth 0) and one more cell for every slot
    that their paths have in common from the start. The first particle has no
    predecessor and the last one no successor, which gives -1.
    """
    same_slot = sorted_paths[:, 1:] == sorted_paths[:, :-1]
    shared = jnp.sum(jnp.cumprod(same_slot, axis=0, dtype=jnp.int32), axis=0, dtype=jnp.int32)
    no_neighbour = jnp.full(1, -1, dtype=jnp.int32)
    return jnp.concatenate([no_neighbour, shared]), jnp.concatenate([shared, no_neighbour])


class _CreationState(NamedTuple):
    """Loop state of :func:`_create_nodes`.

    A NamedTuple is a JAX PyTree without extra registration, unlike a plain
    dataclass, so it can be the carry of ``lax.while_loop`` directly.
    """

    tree: SpatialTree
    # The cells at this depth are subdivided next.
    depth: Integer[Array, ""]
    # The deepest existing node that contains each sorted particle.
    node: Integer[Array, " particle"]
    # Row k lists the subdivided cells at depth k, each at its first particle;
    # all other entries are max_nodes.
    subdivided: Integer[Array, "level particle"]


def _create_nodes(
    tree: SpatialTree,
    sorted_paths: Integer[Array, "level particle"],
    shared_with_previous: Integer[Array, " particle"],
    shared_with_next: Integer[Array, " particle"],
) -> _CreationState:
    """Create all nodes below the root of ``tree``, one level per pass.

    Every cell with at least two particles gets four children. The caller
    checks both limits first; a failed tree keeps only its root.
    """
    max_nodes = tree.children.shape[0]
    num_particles = sorted_paths.shape[1]
    # A particle shares its cell at depth k with another one, which must be a
    # neighbour in the sorted order, if this depth is at least k.
    deepest_shared = jnp.maximum(shared_with_previous, shared_with_next)
    last_depth = jnp.max(deepest_shared)
    all_slots = jnp.arange(4, dtype=jnp.int32)
    # _child_geometry() for every particle's cell and all four slots.
    geometry_of_children = jax.vmap(jax.vmap(_child_geometry, in_axes=(None, None, 0)), in_axes=(0, 0, None))

    def has_cells_to_subdivide(state: _CreationState) -> Bool[Array, ""]:
        return state.tree.is_success & (state.depth <= last_depth)

    def subdivide_level(state: _CreationState) -> _CreationState:
        tree, depth, node = state.tree, state.depth, state.node

        is_subdivided = deepest_shared >= depth
        # The first particle of each subdivided cell represents the cell. An
        # index of max_nodes is out of bounds, and mode="drop" discards it.
        is_first = (shared_with_next >= depth) & (shared_with_previous < depth)
        cell = jnp.where(is_first, node, max_nodes)

        # The children follow the existing nodes, cell by cell and in slot
        # order. All indices are int32, also with x64 enabled, because the
        # dtypes of a loop state must not change.
        num_cells = jnp.cumsum(is_first, dtype=jnp.int32)
        first_child = tree.num_nodes + 4 * (num_cells - 1)
        children = first_child[:, None] + all_slots
        child_centers, child_half_widths = geometry_of_children(tree.center[node], tree.half_width[node], all_slots)
        new_nodes = jnp.where(is_first[:, None], children, max_nodes)

        tree = dataclasses.replace(
            tree,
            children=tree.children.at[cell].set(children, mode="drop"),
            center=tree.center.at[new_nodes].set(child_centers, mode="drop"),
            half_width=tree.half_width.at[new_nodes].set(child_half_widths, mode="drop"),
            num_nodes=tree.num_nodes + 4 * num_cells[-1],
        )
        return _CreationState(
            tree=tree,
            depth=depth + 1,
            node=jnp.where(is_subdivided, first_child + sorted_paths[depth], node),
            subdivided=state.subdivided.at[depth].set(cell),
        )

    initial_state = _CreationState(
        tree=tree,
        depth=jnp.array(0, dtype=jnp.int32),
        node=jnp.zeros(num_particles, dtype=jnp.int32),
        subdivided=jnp.full(sorted_paths.shape, max_nodes, dtype=jnp.int32),
    )
    return jax.lax.while_loop(has_cells_to_subdivide, subdivide_level, initial_state)


def _fill_leaves(
    tree: SpatialTree,
    leaf: Integer[Array, " particle"],
    particle: Integer[Array, " particle"],
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
) -> SpatialTree:
    """Store every particle in its leaf, unless ``tree`` failed.

    The leaf takes the particle's mass and position, so its centre of mass is
    exact rather than ``m * x / m``. All other nodes get their geometric
    centre, which is final for empty leaves.
    """
    # Without nodes below the root, all particles of a failed tree would end
    # up in the root.
    leaf = jnp.where(tree.is_success, leaf, tree.children.shape[0])
    return dataclasses.replace(
        tree,
        particle_index=tree.particle_index.at[leaf].set(particle, mode="drop"),
        mass=tree.mass.at[leaf].set(masses[particle], mode="drop"),
        center_of_mass=tree.center.at[leaf].set(positions[particle], mode="drop"),
    )


def _sum_moments(
    tree: SpatialTree, subdivided: Integer[Array, "level particle"], num_levels: Integer[Array, ""]
) -> SpatialTree:
    """Return ``tree`` with the mass and centre of mass of every subdivided cell.

    ``subdivided`` lists these cells for each of the first ``num_levels``
    depths. Every cell sums over its children, from the deepest level to the
    root. Summing over the particles of each cell instead would save this pass,
    but its rounding error grows with the number of particles: to 1e-4 of the
    mass for 65536 equal masses in float32.
    """

    def sum_over_children(
        i: Integer[Array, ""], moments: tuple[Float[Array, " node"], Float[Array, "node 2"]]
    ) -> tuple[Float[Array, " node"], Float[Array, "node 2"]]:
        mass, center_of_mass = moments
        cell = subdivided[num_levels - 1 - i]
        # Entries without a cell read the last node here, and mode="drop"
        # discards the result below.
        children = tree.children.at[cell].get(mode="clip")

        child_mass = mass[children]
        total_mass = jnp.sum(child_mass, axis=1)
        first_moment = jnp.sum(child_mass[..., None] * center_of_mass[children], axis=1)
        # With positive masses, every subdivided cell has mass. The where()
        # keeps 0 / 0 out of the discarded entries, and of their derivatives.
        divisor = jnp.where(total_mass > 0, total_mass, 1)
        mass = mass.at[cell].set(total_mass, mode="drop")
        center_of_mass = center_of_mass.at[cell].set(first_moment / divisor[:, None], mode="drop")
        return mass, center_of_mass

    # num_levels is traced, so the fori_loop becomes a while_loop: forward-mode
    # derivatives only, like the creation of the nodes.
    mass, center_of_mass = jax.lax.fori_loop(0, num_levels, sum_over_children, (tree.mass, tree.center_of_mass))
    return dataclasses.replace(tree, mass=mass, center_of_mass=center_of_mass)


def build_tree(
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""] | float,
    *,
    max_nodes: int,
    max_depth: int,
) -> SpatialTree:
    """Construct a spatial tree and its moments from particle positions and masses.

    The root is the closed square of half-width ``root_half_width`` around
    ``root_center``: a particle on its boundary is inside. The geometry and the
    moments of the tree have the floating dtype of ``positions``. ``masses``
    are assumed positive; ``BarnesHutGravity`` validates them.

    ``max_nodes`` is the node capacity, including the root. The root has
    depth 0, and ``max_depth`` is the depth of the deepest node that may be
    created. If particles still share a cell at ``max_depth``, the status is
    ``MAX_DEPTH_EXCEEDED``, whatever ``max_nodes`` is. Otherwise, if the tree
    needs more than ``max_nodes`` nodes, it is ``NODE_CAPACITY_EXCEEDED``.

    Wrong shapes or dtypes and invalid limits raise at trace time. Invalid
    values cannot raise under ``jit``, so they set the status instead, in this
    order of priority: ``NON_FINITE_POSITIONS``, ``INVALID_ROOT``,
    ``PARTICLE_OUTSIDE_ROOT``. They take precedence over both limits.

    A failed tree contains only the root, without particles and without mass.
    It must not be used for forces.
    """
    # Static checks: shapes, dtypes and the limits are known at trace time.
    positions = _checked_positions(positions)
    masses = jnp.asarray(masses)
    if masses.shape != (positions.shape[0],):
        raise ValueError("masses must have shape (N,), matching positions.")
    if masses.dtype.kind != "f":
        raise TypeError("masses must be floating-point.")
    masses = masses.astype(positions.dtype)

    tree = _empty_tree(
        jnp.asarray(root_center, dtype=positions.dtype),
        root_half_width,
        max_nodes=max_nodes,
        max_depth=max_depth,
    )

    input_status = _input_status(positions, tree.center[0], tree.half_width[0])

    # Without particles, the massless root of _empty_tree() is already
    # complete, and there is nothing to sort.
    if positions.shape[0] == 0:
        return dataclasses.replace(tree, status=input_status)

    paths = _particle_paths(positions, tree.center[0], tree.half_width[0], max_depth)
    order = _path_order(paths)
    paths = paths[:, order]
    shared_with_previous, shared_with_next = _deepest_shared_cells(paths)

    # Both limits are checked before any node is written. Every subdivided
    # cell is counted once, at its first particle: that particle shares the
    # cell with its successor, but not with its predecessor.
    num_subdivided = jnp.sum(jnp.maximum(shared_with_next - shared_with_previous, 0), dtype=jnp.int32)
    # jnp.select takes the first true condition. Paths of invalid input are
    # meaningless, so the input comes first. At max_depth, more nodes would
    # not help, so the depth comes before the capacity.
    status = jnp.select(
        [
            input_status != int(TreeStatus.SUCCESS),
            jnp.any(shared_with_next == max_depth),
            1 + 4 * num_subdivided > max_nodes,
        ],
        [input_status, int(TreeStatus.MAX_DEPTH_EXCEEDED), int(TreeStatus.NODE_CAPACITY_EXCEEDED)],
        default=int(TreeStatus.SUCCESS),
    ).astype(jnp.int32)
    tree = dataclasses.replace(tree, status=status)

    tree, num_levels, leaf, subdivided = _create_nodes(tree, paths, shared_with_previous, shared_with_next)
    tree = _fill_leaves(tree, leaf, order, positions, masses)
    return _sum_moments(tree, subdivided, num_levels)


def bounding_square(positions: Float[Array, "particle 2"]) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    """Return the centre and half-width of a root square that contains all ``positions``.

    The centre is the centre of the bounding box, and the half-width is half
    its largest side plus a padding of a few ulps of the coordinates. The
    padding covers the rounding of the centre and of the half-width, so the
    tree accepts every position, including the extreme ones. The smallest
    normal number is a lower bound, so the half-width stays positive when all
    positions are equal. Both have the floating dtype of ``positions``.

    Non-finite positions give a non-finite square; :func:`build_tree` reports
    them as ``NON_FINITE_POSITIONS``. Positions so close to the largest float
    that the padded half-width overflows give ``INVALID_ROOT``.
    """
    positions = _checked_positions(positions)
    if positions.shape[0] == 0:
        raise ValueError("positions must contain at least one particle to define a bounding square.")

    lower = jnp.min(positions, axis=0)
    upper = jnp.max(positions, axis=0)
    # Halving first: upper + lower and upper - lower could overflow.
    center = 0.5 * lower + 0.5 * upper
    half_extent = jnp.max(0.5 * upper - 0.5 * lower)

    # Rounding the centre moves an extreme position by up to half an ulp of the
    # centre, and the half-extent and the tree's check |x - c| each round by
    # half an ulp of the coordinates. Four eps of the coordinate scale cover
    # all three with room to spare.
    finfo = jnp.finfo(positions.dtype)
    padding = 4 * finfo.eps * (half_extent + jnp.max(jnp.abs(center)))
    half_width = jnp.maximum(half_extent + padding, finfo.smallest_normal)

    return center, half_width


class _TraversalState(NamedTuple):
    """Loop state of the traversal for one target in :func:`tree_forces`."""

    # Nodes still to be opened in entries 0 to size - 1; the last is opened next.
    stack: Integer[Array, " stack"]
    size: Integer[Array, ""]
    # Field of the cells used so far, divided by G.
    field: Float[Array, " 2"]


def tree_forces(
    tree: SpatialTree,
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
    *,
    opening_angle: Float[Array, ""] | float,
    gravitational_constant: Float[Array, ""] | float,
    softening: Float[Array, ""] | float = 0.0,
) -> Float[Array, "particle 2"]:
    """Return the Barnes-Hut approximation of the gravitational force on every particle.

    ``tree`` must be a successful tree built from ``positions`` and ``masses``;
    the force on a particle is its mass times the field of the tree at its
    position. The traversal starts at the root and opens one cell per pass.
    Each of the cell's four children is

    - skipped if it is an empty leaf or the target's own leaf;
    - used directly if it is a leaf with another particle, which is exact,
      or a cell that passes the opening criterion, as a monopole at its
      centre of mass;
    - pushed onto the stack otherwise, to be opened later.

    A cell of side ``s`` whose centre of mass lies at distance ``d`` from the
    target and at distance ``δ`` from the cell's centre passes if
    ``θ d > s + θ δ``, that is ``d > s / θ + δ`` without a division. At
    ``θ = 0`` no cell passes, so the forces are the exact pairwise sum. For
    ``θ < √2``, no cell that contains the target passes, so no particle
    attracts itself. ``BarnesHutGravity`` checks the masses, ``θ`` and the
    softening length.

    Particles and accepted cells attract with the Plummer-softened force of
    :func:`gravitational_potential`. Softening changes only the strength of
    the force: the opening criterion uses the true distance.

    The forces have the shape and floating dtype of ``positions``. The
    traversal is a while loop, so only forward-mode derivatives work.
    """
    positions = _checked_positions(positions)
    dtype = positions.dtype
    if positions.shape[0] == 0:
        return jnp.zeros_like(positions)
    masses = jnp.asarray(masses, dtype=dtype)
    opening_angle = jnp.asarray(opening_angle, dtype=dtype)
    gravitational_constant = jnp.asarray(gravitational_constant, dtype=dtype)
    squared_softening = jnp.asarray(softening, dtype=dtype) ** 2

    # The stack holds the cells still to be opened. Opening a cell at depth k
    # leaves at most three of its siblings on the stack at each depth from 1
    # to k, and pushes at most four children. Only cells with children are
    # pushed, and they lie above max_depth, so 3 * max_depth - 2 entries
    # suffice (1 for max_depth = 1, where only the root is ever pushed); a
    # full tree reaches that bound. In a failed tree, no cell has children.
    # 1 + 3 * max_depth is the simpler expression (#99), three entries larger.
    stack_size = 1 + 3 * tree.max_depth
    # A root without children (N = 1) holds the target itself.
    root_is_internal = tree.children[0, 0] != -1

    def field_at(target: Integer[Array, ""]) -> Float[Array, " 2"]:
        """Return the field of the tree at particle ``target``, divided by G."""
        position = positions[target]
        initial_state = _TraversalState(
            # The root is the first entry, so its index 0 is already in place.
            stack=jnp.zeros(stack_size, dtype=jnp.int32),
            size=root_is_internal.astype(jnp.int32),
            field=jnp.zeros(2, dtype=dtype),
        )

        def condition(state: _TraversalState) -> Bool[Array, ""]:
            return state.size > 0

        def body(state: _TraversalState) -> _TraversalState:
            size = state.size - 1
            # Only cells with children are on the stack, so all four children exist.
            children = tree.children[state.stack[size]]

            particle = tree.particle_index[children]
            is_leaf = tree.children[children, 0] == -1
            mass = tree.mass[children]
            center_of_mass = tree.center_of_mass[children]

            # The opening criterion for each child (see the docstring).
            separation = center_of_mass - position
            squared_distance = jnp.sum(separation**2, axis=-1)
            distance = jnp.sqrt(squared_distance)
            offset = jnp.linalg.norm(center_of_mass - tree.center[children], axis=-1)
            side = 2 * tree.half_width[children]
            passes = opening_angle * distance > side + opening_angle * offset

            skip = is_leaf & ((particle == -1) | (particle == target))
            interact = ~skip & (is_leaf | passes)
            push = ~skip & ~interact

            # The target's own leaf is at distance 0. The inner where() keeps
            # it out of the division, and its derivatives finite.
            softened = jnp.where(interact, squared_distance + squared_softening, 1)
            weight = jnp.where(interact, mass / (softened * jnp.sqrt(softened)), 0)
            field = state.field + jnp.sum(weight[:, None] * separation, axis=0)

            # The pushed children go to consecutive entries in slot order;
            # the others get an index past the end, and mode="drop" discards them.
            entry = jnp.where(push, size + jnp.cumsum(push) - 1, stack_size)
            stack = state.stack.at[entry].set(children, mode="drop")

            return _TraversalState(stack=stack, size=size + jnp.sum(push, dtype=jnp.int32), field=field)

        return jax.lax.while_loop(condition, body, initial_state).field

    targets = jnp.arange(positions.shape[0], dtype=jnp.int32)
    field = jax.vmap(field_at)(targets)
    return gravitational_constant * masses[:, None] * field


def _checked_positions(positions: Float[Array, "particle 2"]) -> Float[Array, "particle 2"]:
    """Return ``positions`` as an array, checking the static shape ``(N, 2)`` and the floating dtype."""
    positions = jnp.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (N, 2): only 2D trees are supported.")
    if positions.dtype.kind != "f":
        raise TypeError("positions must be floating-point.")
    return positions


def _input_status(
    positions: Float[Array, "particle 2"], root_center: Float[Array, " 2"], root_half_width: Float[Array, ""]
) -> Integer[Array, ""]:
    """Return the status code of the highest-priority problem with the input values, or ``SUCCESS``."""
    non_finite_positions = ~jnp.all(jnp.isfinite(positions))
    invalid_root = ~(jnp.all(jnp.isfinite(root_center)) & jnp.isfinite(root_half_width) & (root_half_width > 0))
    # The root square is closed: |x - c| == h is still inside.
    outside_root = jnp.any(jnp.abs(positions - root_center) > root_half_width)

    # jnp.select takes the first true condition, so the order sets the
    # priority. Non-finite positions come first: a root derived from them
    # (as in BarnesHutGravity) is not finite either, but the positions are
    # the cause. "Outside" has no meaning without a valid root.
    status = jnp.select(
        [non_finite_positions, invalid_root, outside_root],
        [
            int(TreeStatus.NON_FINITE_POSITIONS),
            int(TreeStatus.INVALID_ROOT),
            int(TreeStatus.PARTICLE_OUTSIDE_ROOT),
        ],
        default=int(TreeStatus.SUCCESS),
    )
    return status.astype(jnp.int32)
