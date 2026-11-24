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

        dim = root_center.shape[0]
        if dim not in (2, 3):
            raise ValueError("Only 2D and 3D are supported.")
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

    def child_index(
        self,
        position: jax.Array,
        center: jax.Array,
    ) -> jax.Array:
        """Return the child slot containing position."""

        # Each coordinate contributes one binary bit.
        # A coordinate exactly on a splitting plane goes
        # to the positive side.
        bits = (position >= center).astype(jnp.int32)
        weights = 1 << jnp.arange(position.shape[0])

        return jnp.sum(bits * weights)

    def child_geometry(
        center: jax.Array,
        half_width: jax.Array,
        slot: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the centre and half-width of a child."""

        dim = center.shape[0]
        bits = (slot >> jnp.arange(dim)) & 1

        signs = jnp.where(bits == 1, 1.0, -1.0)
        child_half_width = half_width / 2
        child_center = center + signs * child_half_width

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

        def determine_quadrant(position, center):
            is_right = position[0] >= center[0]
            is_lower = position[1] < center[1]

            return is_right.astype(jnp.int32) + 2 * is_lower.astype(jnp.int32)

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

                quadrant = determine_quadrant(positions[particle_index], tree.center[node_index])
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

                    first_child = tree.num_nodes
                    new_child_indices = first_child + jnp.arange(4)
                    existing_particle_index = tree.particle_index[node_index]
                    existing_position = positions[existing_particle_index]
                    quadrant_existing = determine_quadrant(existing_position, tree.center[node_index])
                    quadrant_new = determine_quadrant(positions[particle_to_insert], tree.center[node_index])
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

                    # This array is needed to translate the centers and half widths appropriately (four directions)
                    offsets = jnp.array(
                        [
                            [-1, 1],
                            [1, 1],
                            [-1, -1],
                            [1, -1],
                        ]
                    )

                    parent_center = tree.center[node_index]
                    parent_half_width = tree.half_width[node_index]
                    child_half_width = parent_half_width / 2

                    updated_centers = tree.center.at[new_child_indices].set(parent_center + child_half_width * offsets)
                    updated_half_widths = tree.half_width.at[new_child_indices].set(child_half_width)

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
