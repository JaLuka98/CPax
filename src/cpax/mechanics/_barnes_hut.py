"""Barnes-Hut approximation of the pairwise gravitational force."""

from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from cpax._validation import as_array, nonnegative_real, positive_integer

from . import _tree
from ._force import ApproximateGradientForce, BoundPotential
from ._gravity import _checked_gravity_parameters, gravitational_potential
from ._mass import _validate_mass
from ._tree import SpatialTree, TreeStatus


class BarnesHutGravity(ApproximateGradientForce):
    """Barnes-Hut tree approximation of :func:`gravitational_potential` forces in 2D.

    Every evaluation builds a quadtree of the particles and replaces distant
    groups of particles by their total mass at their centre of mass, which
    costs O(N log N) instead of O(N^2) (Barnes & Hut 1986). The positions have
    shape ``(N, 2)``, and the forces their shape and dtype. Like the reference
    potential, the force is unsoftened.

    ``masses``
        Particle masses of shape ``(N,)`` with ``N >= 2``, finite and
        strictly positive.
    ``opening_angle``
        Accuracy parameter ``θ`` in ``[0, 1]``. A cell of side ``s`` acts as
        one mass on a particle at distance ``d`` from its centre of mass if
        ``d > s / θ + δ``, where ``δ`` is the distance between the cell's
        centre of mass and its geometric centre. Smaller values are more
        accurate and slower, and ``θ = 0`` gives the exact pairwise sum. At
        the default of 0.5, the median relative force error is below 1 % for
        512 uniform, Gaussian or clustered particles; single particles can
        have errors of several percent. ``θ`` may be traced, for example to
        ``vmap`` over several values.
    ``gravitational_constant``
        The same default as in :func:`gravitational_potential`.
    ``max_nodes``, ``max_depth``
        Static limits of the tree. By default, ``max_nodes`` follows from the
        number of particles, and ``max_depth`` from the dtype of the positions:
        the smallest cells are as small as the resolution of the coordinates.

    Values are checked when they are concrete; traced masses and opening
    angles are not checked.

    A tree that cannot be built raises an error that names the cause, also
    under ``jit``: too few nodes, or particles that coincide or are too close
    to be separated. The error is raised even with
    ``cpax.solve(..., throw=False)``, and under ``vmap`` one failing
    configuration stops the whole batch. The environment variable
    ``EQX_ON_ERROR=nan`` replaces the error by NaN forces. Non-finite
    positions are not an error: they give NaN forces, as direct summation
    would, so that an adaptive solver can reject the step.

    The forces violate Newton's third law for ``θ > 0``, so the total momentum
    is not conserved exactly. Derivatives of the forces are those of the
    approximation and need forward mode (``jax.jvp``, ``jax.jacfwd``): the tree
    is built and traversed in while loops.
    """

    # The jaxtyping annotations document shapes; they are not checked at runtime.
    masses: Float[Array, " particle"]
    gravitational_constant: Float[Array, ""]
    opening_angle: Float[Array, ""]
    # None selects the default, which depends on the positions (see build_tree).
    max_nodes: int | None = eqx.field(static=True)
    max_depth: int | None = eqx.field(static=True)

    momentum_conserving: ClassVar[bool] = False

    def __init__(
        self,
        masses: Float[Array, " particle"],
        *,
        opening_angle: float | Float[Array, ""] = 0.5,
        gravitational_constant: float | Float[Array, ""] = 4.0 * jnp.pi**2,
        max_nodes: int | None = None,
        max_depth: int | None = None,
    ) -> None:
        masses, constant = _checked_gravity_parameters(masses, gravitational_constant)
        # Stricter than gravitational_potential(): a cell needs a positive
        # mass to have a centre of mass.
        _validate_mass(masses)

        nonnegative_real("opening_angle", opening_angle)
        # The opening criterion keeps a particle out of its own cells only for
        # θ < √2 (see tree_forces), and the approximation is poor well before.
        if not isinstance(opening_angle, Tracer) and float(opening_angle) > 1:
            raise ValueError("opening_angle must not exceed 1.")
        angle = as_array(opening_angle, "opening_angle must be a real scalar.", float_scalars=True)
        # The shape is static, so it is checked for traced values as well.
        if angle.shape != ():
            raise ValueError("opening_angle must be scalar.")

        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "gravitational_constant", constant)
        object.__setattr__(self, "opening_angle", angle)
        object.__setattr__(self, "max_nodes", None if max_nodes is None else positive_integer("max_nodes", max_nodes))
        object.__setattr__(self, "max_depth", None if max_depth is None else positive_integer("max_depth", max_depth))

    def reference_potential(self) -> Callable[[jax.Array], jax.Array]:
        """Return the exact model that this calculation approximates.

        It is :func:`gravitational_potential` with the same masses and
        gravitational constant, for the ``potential`` of a `NewtonianSystem`.
        """
        return gravitational_potential(self.masses, gravitational_constant=self.gravitational_constant)

    def build_tree(self, q: Float[Array, "particle 2"]) -> SpatialTree:
        """Return the tree that a force evaluation at ``q`` uses, for inspection and plotting.

        The tree is read-only and cannot be passed back to the calculation. A
        tree that could not be built is returned as well instead of raising an
        error: ``tree.status`` names the cause.
        """
        q = jnp.asarray(q)
        expected_shape = (self.masses.shape[0], 2)
        if q.shape != expected_shape:
            raise ValueError(f"positions must have shape {expected_shape}, one 2D position per mass, not {q.shape}.")

        # Computed first: it also checks the dtype, which the default depth needs.
        root_center, root_half_width = _tree.bounding_square(q)
        max_depth = _default_max_depth(q.dtype) if self.max_depth is None else self.max_depth
        max_nodes = _default_max_nodes(q.shape[0], max_depth) if self.max_nodes is None else self.max_nodes
        return _tree.build_tree(q, self.masses, root_center, root_half_width, max_nodes=max_nodes, max_depth=max_depth)

    def __call__(self, q: jax.Array, potential: BoundPotential, params: Any) -> jax.Array:
        """Return the approximate gravitational force on every particle at ``q``.

        ``potential`` and ``params`` are not used: the force follows from the
        masses and the gravitational constant of this calculation.
        """
        del potential, params
        q = jnp.asarray(q)
        tree = self.build_tree(q)
        forces = _tree.tree_forces(
            tree,
            q,
            self.masses,
            opening_angle=self.opening_angle,
            gravitational_constant=self.gravitational_constant,
        )
        return _report_failure(tree, forces)


def _default_max_depth(dtype: jnp.dtype) -> int:
    """Return the depth at which cells reach the resolution of coordinates with ``dtype``.

    A cell at depth ``k`` of a root with half-width ``h`` has the side
    ``2 h / 2**k``. At ``nmant + 1``, that is ``eps * h``, the largest spacing
    of floating-point numbers in a root around the origin. Deeper cells would
    only separate positions that differ by round-off.
    """
    return int(jnp.finfo(dtype).nmant) + 1


def _default_max_nodes(num_particles: int, max_depth: int) -> int:
    """Return a node capacity with headroom for typical configurations.

    Uniform and clustered configurations need about 3 nodes per particle, and
    particles along a line or a circle up to 7. A close pair adds a chain of
    four nodes per level, at most ``4 * max_depth``. The second term covers one
    such chain, so that two particles always reach the depth limit first.
    """
    # Provisional until the calibration of #99 (decision 6). Many tight pairs
    # need more: 20 to 30 nodes per particle if all particles form pairs with a
    # separation of 1e-5 of the system size.
    return 1 + 4 * max_depth + 8 * num_particles


def _report_failure(tree: SpatialTree, forces: Float[Array, "particle 2"]) -> Float[Array, "particle 2"]:
    """Return ``forces``, but raise an error if ``tree`` failed, and return NaN if the positions are not finite."""
    non_finite = tree.status == int(TreeStatus.NON_FINITE_POSITIONS)
    forces = jnp.where(non_finite, jnp.nan, forces)

    failed = tree.failed & ~non_finite
    # Under vmap, Equinox shows the message with the largest index in the
    # batch, whether or not that configuration failed. Index 0 for all others
    # keeps non-finite positions elsewhere in the batch from hiding the cause.
    index = jnp.where(failed, tree.status, 0)
    # The check acts on the forces and not on the tree: with EQX_ON_ERROR=nan,
    # Equinox overwrites what it checks, and the traversal of an overwritten
    # tree might not end. The traversal of a failed tree is safe.
    max_nodes = tree.children.shape[0]
    return eqx.branched_error_if(forces, failed, index, _failure_messages(max_nodes, tree.max_depth))


def _failure_messages(max_nodes: int, max_depth: int) -> list[str]:
    """Return the error message for every :class:`TreeStatus`, indexed by its code."""
    messages = {
        TreeStatus.NODE_CAPACITY_EXCEEDED: (
            f"node capacity exceeded: the tree needs more than max_nodes={max_nodes} nodes. Increase max_nodes. "
            "If that does not help, look for particles that coincide or nearly coincide: "
            "each such pair uses four nodes per level of the tree."
        ),
        TreeStatus.MAX_DEPTH_EXCEEDED: (
            f"maximum depth exceeded: two particles still share a cell at max_depth={max_depth}. "
            "They coincide or are too close to be separated. Unsoftened gravity is singular for coincident "
            "particles; if they are distinct, increase max_depth or use float64 positions."
        ),
        TreeStatus.INVALID_ROOT: (
            "the positions are too large for their floating-point dtype: the root square that contains them overflows."
        ),
        # bounding_square() contains every finite position by construction.
        TreeStatus.PARTICLE_OUTSIDE_ROOT: (
            "a particle lies outside the root square computed from the positions. This is a bug in CPax."
        ),
    }
    # SUCCESS and NON_FINITE_POSITIONS are not errors and are never selected.
    return [f"BarnesHutGravity: {messages.get(status, 'no error')}" for status in TreeStatus]
