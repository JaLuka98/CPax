"""Newtonian pairwise gravitational interaction helpers."""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from cpax._validation import as_array, finite_real, nonnegative_real


def _nonnegative_scalar(name: str, value: float | jax.Array) -> jax.Array:
    """Return a nonnegative parameter that may be traced as a scalar array.

    The value is checked when it is concrete.
    """
    nonnegative_real(name, value)
    return _scalar_array(name, as_array(value, f"{name} must be a real scalar.", float_scalars=True))


def _scalar_array(name: str, array: jax.Array) -> jax.Array:
    """Return ``array`` after checking its shape, which is static and therefore known for traced values as well."""
    if array.shape != ():
        raise ValueError(f"{name} must be scalar.")
    return array


def _checked_gravity_parameters(
    masses: jax.Array, gravitational_constant: float | jax.Array, softening: float | jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the masses, G and softening as arrays, after the checks that all gravity calculations share.

    The potential and its approximations use this one definition, so that
    their validations cannot drift apart (#99, decision 1).
    """
    masses = jnp.asarray(masses)

    if masses.ndim != 1 or masses.shape[0] < 2:
        raise ValueError("masses must have shape (N,) for N >= 2.")
    if masses.dtype.kind != "f":
        raise TypeError("masses must be floating-point.")

    # Negative values are allowed: they describe a repulsive 1/r interaction.
    finite_real("gravitational_constant", gravitational_constant)
    constant = as_array(gravitational_constant, "gravitational_constant must be a real scalar.")
    if constant.dtype.kind in "iu":
        # An integer field could not be differentiated. The product is weakly
        # typed, so G = 1 promotes the dtype of the positions no more than
        # G = 1.0 does.
        constant = 1.0 * constant
    constant = _scalar_array("gravitational_constant", constant)
    return masses, constant, _nonnegative_scalar("softening", softening)


def gravitational_potential(
    masses: jax.Array,
    *,
    gravitational_constant: float | jax.Array = 4.0 * jnp.pi**2,
    softening: float | jax.Array = 0.0,
) -> Callable[[jax.Array], jax.Array]:
    """Construct a pairwise Newtonian gravitational potential with optional Plummer softening.

    Coordinates have shape (N, D) and masses shape (N,). Default units
    are AU, solar masses, and years.

    The ``softening`` length ``ε`` replaces the distance ``r`` of each pair by
    ``sqrt(r**2 + ε**2)``. The force between two particles is then bounded and
    vanishes at ``r = 0``. This suits particles that sample a smooth mass
    distribution, such as a galaxy, but not real point masses. The default of
    0 is unsoftened gravity, where coincident distinct particles cause a
    physical singularity.
    """
    masses, constant, softening = _checked_gravity_parameters(masses, gravitational_constant, softening)

    def potential(q: jax.Array) -> jax.Array:
        if q.ndim != 2 or q.shape[0] != masses.shape[0]:
            raise ValueError("positions must have shape (N, D), matching masses.")
        displacement = q[:, None, :] - q[None, :, :]
        identity = jnp.eye(q.shape[0], dtype=q.dtype)
        # Exclude diagonal *before* differentiating norms at zero.
        squared_distance = jnp.sum((displacement + identity[:, :, None]) ** 2, axis=-1)
        # The cast keeps float32 positions in float32 when x64 is enabled.
        distance = jnp.sqrt(squared_distance + softening.astype(q.dtype) ** 2)
        interactions = (1.0 - identity) * (masses[:, None] * masses[None, :]) / distance
        return -0.5 * constant * jnp.sum(interactions)

    return potential
