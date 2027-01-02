"""Reference construction of the Barnes-Hut tree: the particles are inserted one by one.

CPax built its trees like this until #126. It is slow, but it follows the
definition of the tree directly and shares only the child geometry and the
input checks with :func:`cpax.mechanics._tree.build_tree`, so it is an
independent check of that function. The code is unchanged and not maintained
for speed.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Integer

from cpax.mechanics._tree import SpatialTree, TreeStatus, _child_geometry, _child_slot, _empty_tree, _input_status


class _SubdivisionState(NamedTuple):
    """Loop state of the subdivisions in :func:`_insert_particle`.

    A NamedTuple is a JAX PyTree without extra registration, unlike a plain
    dataclass, so it can be the carry of ``lax.while_loop`` directly.
    """

    tree: SpatialTree
    # The leaf the particle has reached and its depth (the root has depth 0).
    leaf: Integer[Array, ""]
    depth: Integer[Array, ""]


def _find_leaf(
    tree: SpatialTree,
    position: Float[Array, " 2"],
) -> tuple[Integer[Array, ""], Integer[Array, ""]]:
    """Return the leaf of ``tree`` whose cell contains ``position``, and its depth.

    The tree is only read, so it is closed over and not part of the loop
    state. XLA would otherwise copy whole node arrays at every level.
    """

    def is_internal(state: tuple[Integer[Array, ""], Integer[Array, ""]]) -> Bool[Array, ""]:
        node, _ = state
        return jnp.any(tree.children[node] != -1)

    def descend(
        state: tuple[Integer[Array, ""], Integer[Array, ""]],
    ) -> tuple[Integer[Array, ""], Integer[Array, ""]]:
        node, depth = state
        slot = _child_slot(position, tree.center[node])
        return tree.children[node, slot], depth + 1

    root = jnp.array(0, dtype=jnp.int32)
    return jax.lax.while_loop(is_internal, descend, (root, jnp.array(0, dtype=jnp.int32)))


def _insert_particle(
    tree: SpatialTree,
    positions: Float[Array, "particle 2"],
    particle: Integer[Array, ""] | int,
) -> SpatialTree:
    """Insert one particle into ``tree``, subdividing occupied leaves.

    The search for the particle's leaf only reads the tree. An occupied leaf
    is then subdivided until the two particles lie in different leaves.

    The root has depth 0, and ``tree.max_depth`` is the depth of the deepest
    node that may be created. If the particle cannot be placed within that
    depth or the node capacity, the status records the cause: the failing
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
    # The particle and its position do not change during the loops, so they
    # are closed over instead of being carried in the loop state.
    position = positions[particle]
    max_nodes = tree.children.shape[0]
    max_depth = tree.max_depth

    def must_and_can_subdivide(state: _SubdivisionState) -> Bool[Array, ""]:
        # A subdivision creates four children one level deeper, so check both
        # limits before writing anything. JAX does not raise on out-of-bounds
        # indices: an unchecked subdivision beyond max_nodes would drop its
        # writes and lose particles without an error.
        tree = state.tree
        is_occupied = tree.particle_index[state.leaf] != -1
        can_subdivide = (state.depth < max_depth) & (tree.num_nodes + 4 <= max_nodes)
        return tree.is_success & is_occupied & can_subdivide

    def subdivide(state: _SubdivisionState) -> _SubdivisionState:
        tree, leaf = state.tree, state.leaf

        # The four children are appended in slot order: the child in slot s is
        # node first_child + s. An explicit int32 dtype, because with x64
        # enabled jnp.arange gives int64, and the dtypes of a loop state must
        # not change.
        first_child = tree.num_nodes
        new_child_indices = first_child + jnp.arange(4, dtype=jnp.int32)

        parent_center = tree.center[leaf]
        existing_particle = tree.particle_index[leaf]
        existing_slot = _child_slot(positions[existing_particle], parent_center)
        particle_slot = _child_slot(position, parent_center)

        # _child_geometry() for each of the four slots. The slots are static,
        # so a Python loop is enough.
        geometries = [_child_geometry(parent_center, tree.half_width[leaf], slot) for slot in range(4)]
        child_centers = jnp.stack([center for center, _ in geometries])
        child_half_widths = jnp.stack([half_width for _, half_width in geometries])

        new_tree = dataclasses.replace(
            tree,
            # The parent now points to its four children.
            children=tree.children.at[leaf].set(new_child_indices),
            # The existing particle moves from the parent into its child.
            particle_index=(
                tree.particle_index.at[leaf].set(-1).at[new_child_indices[existing_slot]].set(existing_particle)
            ),
            center=tree.center.at[new_child_indices].set(child_centers),
            half_width=tree.half_width.at[new_child_indices].set(child_half_widths),
            num_nodes=tree.num_nodes + 4,
        )

        # Continue with the particle in its child. That leaf is empty, or
        # occupied again if the existing particle went into the same slot.
        return _SubdivisionState(tree=new_tree, leaf=new_child_indices[particle_slot], depth=state.depth + 1)

    leaf, depth = _find_leaf(tree, position)
    tree, leaf, depth = jax.lax.while_loop(
        must_and_can_subdivide, subdivide, _SubdivisionState(tree=tree, leaf=leaf, depth=depth)
    )

    # The loop ends at an empty leaf, at a limit, or at once if the tree had
    # already failed. Only an empty leaf of an intact tree takes the particle;
    # otherwise the leaf keeps its entry.
    leaf_particle = tree.particle_index[leaf]
    is_empty = leaf_particle == -1
    particle_index = tree.particle_index.at[leaf].set(jnp.where(is_empty & tree.is_success, particle, leaf_particle))

    # A leaf that is still occupied means that a limit was reached. At
    # max_depth, more nodes would not help, so the depth failure takes
    # precedence when both limits are reached.
    limit_status = jnp.where(
        depth >= max_depth,
        int(TreeStatus.MAX_DEPTH_EXCEEDED),
        int(TreeStatus.NODE_CAPACITY_EXCEEDED),
    ).astype(jnp.int32)
    status = jnp.where(is_empty | ~tree.is_success, tree.status, limit_status)

    return dataclasses.replace(tree, particle_index=particle_index, status=status)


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


def build_tree_by_insertion(
    positions: Float[Array, "particle 2"],
    masses: Float[Array, " particle"],
    root_center: Float[Array, " 2"],
    root_half_width: Float[Array, ""] | float,
    *,
    max_nodes: int,
    max_depth: int,
) -> SpatialTree:
    """Build the same tree as ``build_tree()``, but with the nodes in the order of insertion.

    A failed tree keeps the particles inserted before the failure. At least
    one particle is required, and shapes and dtypes are not checked.
    """
    root_center = jnp.asarray(root_center, dtype=positions.dtype)
    tree = _empty_tree(root_center, root_half_width, max_nodes=max_nodes, max_depth=max_depth)
    tree = dataclasses.replace(tree, status=_input_status(positions, tree.center[0], tree.half_width[0]))

    def body(i: Integer[Array, ""], current: SpatialTree) -> SpatialTree:
        return _insert_particle(current, positions, i)

    tree = jax.lax.fori_loop(0, positions.shape[0], body, tree)
    return _compute_moments(tree, positions, masses)
