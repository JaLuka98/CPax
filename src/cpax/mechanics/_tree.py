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

    Construction stops at the first failure, so the status names exactly one
    cause. Like :class:`cpax.results.SolutionStatus`, the code is stored as an
    integer array, so that it can be inspected under JAX transformations.
    """

    SUCCESS = 0
    # Subdividing a leaf needs four more nodes than ``max_nodes`` allows.
    NODE_CAPACITY_EXCEEDED = 1
    # Two particles share a leaf at ``max_depth``, for example coincident particles.
    MAX_DEPTH_EXCEEDED = 2
    # A particle coordinate is NaN or infinite.
    NON_FINITE_POSITIONS = 3
    # The root centre is not finite, or its half-width is not positive and finite.
    INVALID_ROOT = 4
    # A particle lies outside the closed root square.
    PARTICLE_OUTSIDE_ROOT = 5


class SpatialTree(eqx.Module):
    """Flat-array representation of a 2D spatial tree (quadtree).

    Every per-node array has the fixed length ``max_nodes`` along its ``node``
    axis, and only the first ``num_nodes`` entries are in use. Node 0 is the
    root. Subdividing a leaf appends its four children after the nodes in use,
    so every child has a higher index than its parent. A node has either all
    four children or none: a row of -1 in ``children`` marks a leaf, and -1 in
    ``particle_index`` an empty leaf.

    A tree is read-only: :func:`build_tree` creates it, and users only inspect
    it. Like every public CPax type, it is an Equinox module (#99, decision 9):
    frozen, with attribute access only, and still a JAX PyTree. A NamedTuple
    would also be a tuple, so indexing, unpacking and the field order would
    become part of the API.
    """

    # The jaxtyping annotations document shapes; they are not checked at
    # runtime. "node" has length max_nodes.

    # Node indices of the children in slot order (see _child_slot); -1 for leaves.
    children: Integer[Array, "node 4"]

    # Particle index for occupied leaves; -1 otherwise.
    particle_index: Integer[Array, " node"]

    # Geometry of each node: the centre and half-width of its closed square.
    center: Float[Array, "node 2"]
    half_width: Float[Array, " node"]

    # Monopole moments for the force calculation: the total mass of the
    # particles in each node and their centre of mass. A node without mass
    # (an empty leaf or an unused node) has its geometric centre as its
    # centre of mass.
    mass: Float[Array, " node"]
    center_of_mass: Float[Array, "node 2"]

    # Number of allocated nodes, including the root.
    num_nodes: Integer[Array, ""]

    # Integer TreeStatus code; anything but SUCCESS means that construction
    # could not be completed. It replaces the Boolean ``failed`` field, so
    # that a failure also names its cause.
    status: Integer[Array, ""]

    @property
    def failed(self) -> Bool[Array, ""]:
        """Whether construction failed (``status != SUCCESS``), so that particles may be missing."""
        return jnp.not_equal(self.status, int(TreeStatus.SUCCESS))


# The construction helpers below are module functions rather than methods, so
# that the public class holds only data. Trees are updated with
# dataclasses.replace, which creates a new module instead of mutating one.


def _empty_tree(
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""] | float,
    *,
    max_nodes: int,
) -> SpatialTree:
    """Allocate a spatial tree containing only the root node.

    Only shapes, dtypes and ``max_nodes`` are checked here, because they are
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
    )


# _child_slot() and _child_geometry() are the only code that encodes the child
# ordering (#99, decision 8); _insert_particle() uses both.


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


def _insert_particle(
    tree: SpatialTree,
    positions: Float[Array, "particle 2"],
    particle: Integer[Array, ""] | int,
    *,
    max_depth: int,
) -> SpatialTree:
    """Insert one particle into ``tree``, subdividing occupied leaves.

    The root has depth 0, and ``max_depth`` is the depth of the deepest node
    that may be created. If the particle cannot be placed within ``max_depth``
    or the node capacity, the status records the cause: the failing
    subdivision writes nothing, earlier subdivisions are kept, and the
    particle is not stored. A tree that has already failed is returned
    unchanged.
    """
    # Coincident particles are not handled specially: they share every cell,
    # so they fail with MAX_DEPTH_EXCEEDED (or with NODE_CAPACITY_EXCEEDED if
    # the nodes run out first).

    # All node and particle indices are int32, like the index arrays of the
    # tree; with x64 enabled, the fori_loop counter would be int64.
    particle = jnp.asarray(particle, dtype=jnp.int32)
    # The particle and its position do not change during the loop, so they
    # are closed over instead of being carried in the loop state.
    position = positions[particle]

    initial_state = InsertionState(
        tree=tree,
        node=jnp.array(0, dtype=jnp.int32),
        depth=jnp.array(0, dtype=jnp.int32),
        done=jnp.array(False),
    )

    def condition(state: InsertionState) -> Bool[Array, ""]:
        # Run until the particle is placed or construction has failed. The
        # depth limit is checked before each subdivision (see handle_leaf):
        # ending the loop at max_depth would drop the particle silently.
        return ~state.done & ~state.tree.failed

    def body(state: InsertionState) -> InsertionState:
        is_internal = jnp.any(state.tree.children[state.node] != -1)

        def descend(state: InsertionState) -> InsertionState:
            tree = state.tree
            slot = _child_slot(position, tree.center[state.node])

            return state._replace(node=tree.children[state.node, slot], depth=state.depth + 1)

        def handle_leaf(state: InsertionState) -> InsertionState:
            is_empty = state.tree.particle_index[state.node] == -1

            def insert_here(state: InsertionState) -> InsertionState:
                tree = state.tree
                new_particle_index = tree.particle_index.at[state.node].set(particle)

                return state._replace(
                    tree=dataclasses.replace(tree, particle_index=new_particle_index), done=jnp.array(True)
                )

            def subdivide(state: InsertionState) -> InsertionState:
                tree, node = state.tree, state.node

                # The four children are appended in slot order: the child in
                # slot s is node first_child + s. An explicit int32 dtype,
                # because with x64 enabled jnp.arange gives int64, and
                # lax.cond rejects branches whose outputs differ in dtype.
                first_child = tree.num_nodes
                new_child_indices = first_child + jnp.arange(4, dtype=jnp.int32)

                parent_center = tree.center[node]
                existing_particle = tree.particle_index[node]
                existing_slot = _child_slot(positions[existing_particle], parent_center)
                particle_slot = _child_slot(position, parent_center)

                # _child_geometry() for each of the four slots. The slots are
                # static, so a Python loop is enough.
                geometries = [_child_geometry(parent_center, tree.half_width[node], slot) for slot in range(4)]
                child_centers = jnp.stack([center for center, _ in geometries])
                child_half_widths = jnp.stack([half_width for _, half_width in geometries])

                new_tree = dataclasses.replace(
                    tree,
                    # The parent now points to its four children.
                    children=tree.children.at[node].set(new_child_indices),
                    # The existing particle moves from the parent into its child.
                    particle_index=(
                        tree.particle_index.at[node]
                        .set(-1)
                        .at[new_child_indices[existing_slot]]
                        .set(existing_particle)
                    ),
                    center=tree.center.at[new_child_indices].set(child_centers),
                    half_width=tree.half_width.at[new_child_indices].set(child_half_widths),
                    num_nodes=tree.num_nodes + 4,
                )

                # Continue with the particle in its child. The next iteration
                # stores it there, or subdivides again if the existing
                # particle went into the same slot.
                return state._replace(tree=new_tree, node=new_child_indices[particle_slot], depth=state.depth + 1)

            def fail(state: InsertionState) -> InsertionState:
                # At max_depth, more nodes would not help, so the depth
                # failure takes precedence when both limits are reached.
                status = jnp.where(
                    state.depth >= max_depth,
                    int(TreeStatus.MAX_DEPTH_EXCEEDED),
                    int(TreeStatus.NODE_CAPACITY_EXCEEDED),
                ).astype(jnp.int32)

                return state._replace(tree=dataclasses.replace(state.tree, status=status))

            # A subdivision creates four children one level deeper, so check
            # both limits before writing anything. JAX does not raise on
            # out-of-bounds indices: an unchecked subdivision beyond max_nodes
            # would drop its writes and lose particles without an error.
            max_nodes = state.tree.children.shape[0]
            can_subdivide = (state.depth < max_depth) & (state.tree.num_nodes + 4 <= max_nodes)

            def subdivide_or_fail(state: InsertionState) -> InsertionState:
                return jax.lax.cond(can_subdivide, subdivide, fail, state)

            return jax.lax.cond(is_empty, insert_here, subdivide_or_fail, state)

        return jax.lax.cond(is_internal, descend, handle_leaf, state)

    return jax.lax.while_loop(condition, body, initial_state).tree


class InsertionState(NamedTuple):
    """Loop state of :func:`_insert_particle`.

    A NamedTuple is a JAX PyTree without extra registration, unlike a plain
    dataclass, so it can be the carry of ``lax.while_loop`` directly. It is
    private, so its tuple behaviour is not part of any API.
    """

    tree: SpatialTree
    # The node the particle has reached and its depth (the root has depth 0).
    node: Integer[Array, ""]
    depth: Integer[Array, ""]
    # Whether the particle has been stored in a leaf.
    done: Bool[Array, ""]


def _compute_moments(
    tree: SpatialTree,
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
) -> SpatialTree:
    """Return ``tree`` with the mass and centre of mass of every node.

    An occupied leaf takes its particle's mass and position, so its centre of
    mass is exact rather than ``m * x / m``. Every internal node sums over its
    children. Children have higher indices than their parent, so a sweep from
    the last node in use back to the root reaches every node after its
    children.
    """
    occupied = tree.particle_index != -1
    # An index of -1 would wrap around to the last particle, so unoccupied
    # nodes read particle 0 instead, and the where() discards it.
    particle = jnp.where(occupied, tree.particle_index, 0)
    mass = jnp.where(occupied, masses[particle], 0)
    center_of_mass = jnp.where(occupied[:, None], positions[particle], tree.center)

    def body(
        i: Integer[Array, ""], moments: tuple[Float[Array, " node"], Float[Array, "node 2"]]
    ) -> tuple[Float[Array, " node"], Float[Array, "node 2"]]:
        mass, center_of_mass = moments
        node = tree.num_nodes - 1 - i
        children = tree.children[node]
        is_internal = jnp.any(children != -1)

        # For a leaf, the row of -1 would read the last node; the result is
        # discarded below, and the leaf keeps its values from above.
        child_mass = mass[children]
        total_mass = jnp.sum(child_mass)
        first_moment = jnp.sum(child_mass[:, None] * center_of_mass[children], axis=0)
        # With positive masses, every internal node has mass. The inner
        # where() keeps 0 / 0 out of the computation, and its derivatives.
        has_mass = total_mass > 0
        node_center_of_mass = jnp.where(has_mass, first_moment / jnp.where(has_mass, total_mass, 1), tree.center[node])

        mass = mass.at[node].set(jnp.where(is_internal, total_mass, mass[node]))
        center_of_mass = center_of_mass.at[node].set(jnp.where(is_internal, node_center_of_mass, center_of_mass[node]))
        return mass, center_of_mass

    # Only the nodes in use are swept. num_nodes is traced, so the fori_loop
    # becomes a while_loop: forward-mode derivatives only, like the insertion.
    mass, center_of_mass = jax.lax.fori_loop(0, tree.num_nodes, body, (mass, center_of_mass))
    return dataclasses.replace(tree, mass=mass, center_of_mass=center_of_mass)


def build_tree(
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""] | float,
    *,
    max_nodes: int,
    max_depth: int = 16,
) -> SpatialTree:
    """Construct a spatial tree and its moments from particle positions and masses.

    The root is the closed square of half-width ``root_half_width`` around
    ``root_center``: a particle on its boundary is inside. The geometry and the
    moments of the tree have the floating dtype of ``positions``. ``masses``
    are assumed positive; ``BarnesHutGravity`` validates them.

    ``max_nodes`` is the node capacity, including the root. The root has
    depth 0, and ``max_depth`` is the depth of the deepest node that may be
    created. If a limit is reached, the status is ``NODE_CAPACITY_EXCEEDED``
    or ``MAX_DEPTH_EXCEEDED``, and construction stops at that particle.

    Wrong shapes or dtypes and invalid limits raise at trace time. Invalid
    values cannot raise under ``jit``, so they set the status instead, in this
    order of priority: ``NON_FINITE_POSITIONS``, ``INVALID_ROOT``,
    ``PARTICLE_OUTSIDE_ROOT``. Construction then inserts no particle.

    The moments of a failed tree cover only the particles inserted before the
    failure. A failed tree must not be used for forces.
    """
    # Static checks: shapes, dtypes and the limits are known at trace time.
    positions = _checked_positions(positions)
    masses = jnp.asarray(masses)
    if masses.shape != (positions.shape[0],):
        raise ValueError("masses must have shape (N,), matching positions.")
    if masses.dtype.kind != "f":
        raise TypeError("masses must be floating-point.")
    masses = masses.astype(positions.dtype)
    max_depth = positive_integer("max_depth", max_depth)

    tree = _empty_tree(
        jnp.asarray(root_center, dtype=positions.dtype),
        root_half_width,
        max_nodes=max_nodes,
    )

    # Value checks become the initial status. A tree whose status is not
    # SUCCESS inserts nothing, because the insertion loop stops at failure.
    tree = dataclasses.replace(tree, status=_input_status(positions, tree.center[0], tree.half_width[0]))

    # Without particles, there is nothing to insert, and the massless root of
    # _empty_tree() is already complete. Neither loop can even be traced then:
    # both index into the empty particle arrays.
    if positions.shape[0] == 0:
        return tree

    def body(i: Integer[Array, ""], current: SpatialTree) -> SpatialTree:
        return _insert_particle(current, positions, i, max_depth=max_depth)

    tree = jax.lax.fori_loop(0, positions.shape[0], body, tree)
    return _compute_moments(tree, positions, masses)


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
