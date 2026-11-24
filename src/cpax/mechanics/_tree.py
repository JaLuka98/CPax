"""Flat-array quadtree for Barnes-Hut force calculations."""

from enum import IntEnum
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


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


class SpatialTree(NamedTuple):
    """Flat-array representation of a 2^D spatial tree."""

    # Shape: (max_nodes, 2**D)
    # -1 means that a child does not exist.
    children: jax.Array

    # Shape: (max_nodes,)
    # Particle index for occupied leaves; -1 otherwise.
    particle_index: jax.Array

    # Geometrical properties of each node.
    center: jax.Array  # (max_nodes, D)
    half_width: jax.Array  # (max_nodes,)

    # Number of allocated nodes, including the root.
    num_nodes: jax.Array

    # Integer TreeStatus code; anything but SUCCESS means that construction
    # could not be completed. It replaces the Boolean ``failed`` field, so
    # that a failure also names its cause.
    status: jax.Array

    # Note: Think about whether jax.typing or jaxtyping is appropriate?

    @property
    def failed(self) -> jax.Array:
        """Whether construction stopped before every particle was inserted."""
        return jnp.not_equal(self.status, int(TreeStatus.SUCCESS))

    @classmethod
    def empty(
        cls,
        root_center: Float[Array, "dim"],
        root_half_width: Float[Array, ""],
        max_nodes: int,
    ) -> Self:
        """Allocate a spatial tree containing only the root node."""

        root_center = jnp.asarray(root_center)
        root_half_width = jnp.asarray(root_half_width, dtype=root_center.dtype)

        # Quadtrees only (decision 7). An octree is a follow-up that only
        # needs to touch child_index(), child_geometry() and this check.
        if root_center.shape != (2,):
            raise ValueError("root_center must have shape (2,): only 2D trees are supported.")
        dim = root_center.shape[0]
        if max_nodes < 1:
            raise ValueError("max_nodes must be positive.")

        n_children = 2**dim

        return cls(
            children=jnp.full((max_nodes, n_children), -1, dtype=jnp.int32),
            particle_index=jnp.full((max_nodes,), -1, dtype=jnp.int32),
            center=jnp.zeros((max_nodes, dim), dtype=root_center.dtype).at[0].set(root_center),
            half_width=jnp.zeros((max_nodes,), dtype=root_center.dtype).at[0].set(root_half_width),
            num_nodes=jnp.array(1, dtype=jnp.int32),
            status=jnp.array(TreeStatus.SUCCESS, dtype=jnp.int32),
        )

    # child_index() and child_geometry() are the only code that encodes the
    # child ordering (decision 8); insert_particle() uses both. They are
    # static because they depend only on their arguments, not on a tree.

    @staticmethod
    def child_index(
        position: jax.Array,
        center: jax.Array,
    ) -> jax.Array:
        """Return the child slot of the cell centred at ``center`` that contains ``position``.

        Slots are ordered upper-left (0), upper-right (1), lower-left (2) and
        lower-right (3). A point on the vertical splitting line goes right and
        a point on the horizontal splitting line goes up, so each point of the
        closed parent square lies in the closed square of its child.
        """

        # Bit 0 of the slot means "right", bit 1 means "lower".
        is_right = position[0] >= center[0]
        is_lower = position[1] < center[1]

        return is_right.astype(jnp.int32) + 2 * is_lower.astype(jnp.int32)

    @staticmethod
    def child_geometry(
        center: jax.Array,
        half_width: jax.Array,
        slot: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the centre and half-width of the child in ``slot``.

        This is the inverse of :meth:`child_index`: the centre of the child
        lies in ``slot``.
        """

        # Decode the bits of child_index(): right is +x, lower is -y.
        is_right = slot & 1
        is_lower = (slot >> 1) & 1
        direction = jnp.stack([2 * is_right - 1, 1 - 2 * is_lower])

        child_half_width = half_width / 2
        child_center = center + direction * child_half_width

        return child_center, child_half_width

    def insert_particle(
        self,
        positions: jax.Array,
        particle_index: jax.Array,
        *,
        max_depth: int,
    ) -> Self:
        """Insert one particle, subdividing occupied leaves.

        The root has depth 0, and ``max_depth`` is the depth of the deepest
        node that may be created. If the particle cannot be placed within
        ``max_depth`` or the node capacity, the status records the cause and
        the tree is otherwise left unchanged.
        """

        # Coincident particles are not handled specially: they share every
        # cell, so they fail with MAX_DEPTH_EXCEEDED (or with
        # NODE_CAPACITY_EXCEEDED if the nodes run out first).

        initial_state = (
            self,
            jnp.array(0, dtype=jnp.int32),
            jnp.array(0, dtype=jnp.int32),
            particle_index,
            jnp.array(False),
        )

        def condition(state):
            tree, node_index, depth, particle_to_insert, done = state

            # Run until the particle is placed or construction has failed. The
            # depth limit is checked before each subdivision (see handle_leaf):
            # ending the loop at max_depth would drop the particle silently.
            return (~done) & (~tree.failed)

        def body(state):
            tree, node_index, depth, particle_to_insert, done = state

            is_internal = jnp.any(tree.children[node_index] != -1)

            def descend(state):
                tree, node_index, depth, particle_to_insert, done = state

                quadrant = SpatialTree.child_index(positions[particle_index], tree.center[node_index])
                child_index = tree.children[node_index, quadrant]

                return tree, child_index, depth + 1, particle_to_insert, done

            def handle_leaf(state):
                tree, node_index, depth, particle_to_insert, done = state

                is_empty = tree.particle_index[node_index] == -1

                def insert_here(state):
                    tree, node_index, depth, particle_to_insert, done = state

                    new_particle_index = tree.particle_index.at[node_index].set(particle_to_insert)
                    tree = tree._replace(particle_index=new_particle_index)

                    return tree, node_index, depth, particle_to_insert, jnp.array(True)

                def subdivide(state):
                    tree, node_index, depth, particle_to_insert, done = state

                    # The four children are appended in slot order: the child in
                    # slot s is node first_child + s.
                    first_child = tree.num_nodes
                    new_child_indices = first_child + jnp.arange(4)
                    existing_particle_index = tree.particle_index[node_index]
                    existing_position = positions[existing_particle_index]
                    parent_center = tree.center[node_index]
                    quadrant_existing = SpatialTree.child_index(existing_position, parent_center)
                    quadrant_new = SpatialTree.child_index(positions[particle_to_insert], parent_center)
                    # The parent now points to its four children.
                    new_children = tree.children.at[node_index].set(new_child_indices)

                    # The parent no longer contains A.
                    new_particle_indices = tree.particle_index.at[node_index].set(-1)

                    # A moves into its appropriate child.
                    child_existing = new_child_indices[quadrant_existing]
                    new_particle_indices = new_particle_indices.at[child_existing].set(existing_particle_index)

                    tree = tree._replace(
                        children=new_children,
                        particle_index=new_particle_indices,
                        num_nodes=tree.num_nodes + 4,
                    )
                    # We have inserted both the existing particle and the new particle at their correct places
                    # With places here we mean indices
                    # Waht is left to do: Update node centres and the half widths.

                    # child_geometry() for each slot. A Python loop over the four
                    # slots, not vmap over jnp.arange(4): the vmap version makes
                    # XLA's CPU compiler fail inside this loop ("Failed to
                    # translate module to LLVM IR", jax 0.12.0.1).
                    geometries = [
                        SpatialTree.child_geometry(parent_center, tree.half_width[node_index], slot)
                        for slot in range(4)
                    ]
                    child_centers = jnp.stack([center for center, _ in geometries])
                    child_half_widths = jnp.stack([half_width for _, half_width in geometries])

                    updated_centers = tree.center.at[new_child_indices].set(child_centers)
                    updated_half_widths = tree.half_width.at[new_child_indices].set(child_half_widths)

                    tree = tree._replace(center=updated_centers, half_width=updated_half_widths)

                    child_new = new_child_indices[quadrant_new]

                    return tree, child_new, depth + 1, particle_to_insert, done

                def fail(state):
                    tree, node_index, depth, particle_to_insert, done = state

                    # At max_depth, more nodes would not help, so the depth
                    # failure takes precedence when both limits are reached.
                    status = jnp.where(
                        depth >= max_depth,
                        int(TreeStatus.MAX_DEPTH_EXCEEDED),
                        int(TreeStatus.NODE_CAPACITY_EXCEEDED),
                    ).astype(tree.status.dtype)

                    return tree._replace(status=status), node_index, depth, particle_to_insert, done

                # A subdivision creates four children one level deeper, so check
                # both limits before writing anything. JAX does not raise on
                # out-of-bounds indices: an unchecked subdivision beyond max_nodes
                # would drop its writes and lose particles without an error.
                max_nodes = tree.children.shape[0]
                can_subdivide = (depth < max_depth) & (tree.num_nodes + 4 <= max_nodes)

                def subdivide_or_fail(state):
                    return jax.lax.cond(can_subdivide, subdivide, fail, state)

                return jax.lax.cond(
                    is_empty,
                    insert_here,
                    subdivide_or_fail,
                    state,
                )

            return jax.lax.cond(
                is_internal,
                descend,
                handle_leaf,
                state,
            )

        tree, node, depth, particle_to_insert, done = jax.lax.while_loop(
            condition,
            body,
            initial_state,
        )

        return tree


def build_tree(
    positions: jax.Array,
    root_center: jax.Array,
    root_half_width: jax.Array,
    *,
    max_nodes: int,
    max_depth: int = 16,
) -> SpatialTree:
    """Construct a spatial tree from particle positions."""

    # A module-level function instead of a method: the method never used
    # ``self``, and a tree cannot exist before ``build_tree`` creates it.
    tree = SpatialTree.empty(
        root_center,
        root_half_width,
        max_nodes=max_nodes,
    )

    # TODO: Validate that every particle is inside
    # the root box and that the configuration is valid.

    def body(i: int, current: SpatialTree) -> SpatialTree:
        return current.insert_particle(
            positions,
            i,
            max_depth=max_depth,
        )

    return jax.lax.fori_loop(0, positions.shape[0], body, tree)
