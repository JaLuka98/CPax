"""Workloads and reference forces for the benchmarks of issues #72 and #99 (not public API)."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ForceCase:
    name: str
    q: jax.Array
    mass: jax.Array
    potential: Callable[[jax.Array], jax.Array]
    analytical_force: Callable[[jax.Array], jax.Array]


def harmonic(*, dtype: jnp.dtype = jnp.float32) -> ForceCase:
    k = jnp.asarray(3.25, dtype=dtype)
    q = jnp.asarray([0.4, -0.7, 1.2], dtype=dtype)

    def potential(x):
        return 0.5 * k * jnp.sum(x**2)

    def force(x):
        return -k * x

    return ForceCase("harmonic", q, jnp.ones_like(q), potential, force)


def coupled_quartic(*, size: int = 32, dtype: jnp.dtype = jnp.float32) -> ForceCase:
    """Periodic nearest-neighbour coupling and local quartic interaction."""
    q = jnp.linspace(-0.8, 0.9, size, dtype=dtype)
    a, b, coupling = [jnp.asarray(v, dtype=dtype) for v in (1.7, 0.35, 0.8)]

    def potential(x):
        delta = x - jnp.roll(x, 1)
        return 0.5 * a * jnp.sum(x**2) + 0.25 * b * jnp.sum(x**4) + 0.5 * coupling * jnp.sum(delta**2)

    def force(x):
        return -a * x - b * x**3 - coupling * (2 * x - jnp.roll(x, 1) - jnp.roll(x, -1))

    return ForceCase("quartic", q, jnp.ones_like(q), potential, force)


def gravity(*, size: int = 32, dimensions: int = 3, dtype: jnp.dtype = jnp.float32) -> ForceCase:
    """Unsoftened Newtonian gravity; self-distances are shifted before norms."""
    if size < 2 or dimensions not in (2, 3):
        raise ValueError("Gravity needs at least two particles in 2D or 3D.")
    i = jnp.arange(size, dtype=dtype)
    coords = [0.4 * i, jnp.sin(0.7 * i)]
    if dimensions == 3:
        coords.append(jnp.cos(0.4 * i))
    q = jnp.stack(coords, axis=-1)
    masses = jnp.asarray(0.5, dtype=dtype) + (i % 7) / jnp.asarray(7, dtype=dtype)
    constant = jnp.asarray(1.4, dtype=dtype)
    identity = jnp.eye(size, dtype=dtype)

    def distances(x):
        displacement = x[:, None, :] - x[None, :, :]
        distance = jnp.linalg.norm(displacement + identity[:, :, None], axis=-1)
        return displacement, distance

    def potential(x):
        _, distance = distances(x)
        interactions = (1.0 - identity) * (masses[:, None] * masses[None, :]) / distance
        return -0.5 * constant * jnp.sum(interactions)

    def force(x):
        delta, distance = distances(x)
        prefactor = (1.0 - identity) * (masses[:, None] * masses[None, :]) / distance**3
        return -constant * jnp.sum(prefactor[:, :, None] * delta, axis=1)

    return ForceCase("gravity", q, masses, potential, force)


def ad_force(case: ForceCase) -> Callable[[jax.Array], jax.Array]:
    return jax.grad(lambda q: -case.potential(q))


def planar_particles(
    distribution: str, size: int, *, dtype: jnp.dtype = jnp.float32, seed: int = 0
) -> tuple[jax.Array, jax.Array]:
    """Return reproducible random positions in a plane and masses, which sum to about 1.

    ``uniform`` fills the square [-1, 1]^2. ``plummer`` is dense in the centre:
    its surface density falls off like ``(1 + r**2)**-2`` up to ``r = 3``.
    """
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        q = rng.uniform(-1.0, 1.0, size=(size, 2))
    elif distribution == "plummer":
        fraction = rng.uniform(0.0, 0.9, size)  # Mass fraction r**2 / (1 + r**2) inside r.
        radius, angle = np.sqrt(fraction / (1.0 - fraction)), rng.uniform(0.0, 2.0 * np.pi, size)
        q = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    else:
        raise ValueError("distribution must be one of 'uniform' and 'plummer'.")
    masses = rng.uniform(0.5, 1.5, size) / size
    return jnp.asarray(q, dtype=dtype), jnp.asarray(masses, dtype=dtype)


def blocked_gravity_force(
    masses: jax.Array, *, constant: float, block_size: int = 64
) -> Callable[[jax.Array], jax.Array]:
    """Exact unsoftened pairwise force that stores only ``block_size`` rows of pairs at a time."""

    def force(q):
        def force_on(target):
            separation = q - q[target]
            itself = jnp.arange(q.shape[0]) == target
            squared_distance = jnp.sum(separation**2, axis=1) + itself
            weight = jnp.where(itself, 0, masses / (squared_distance * jnp.sqrt(squared_distance)))
            return masses[target] * jnp.sum(weight[:, None] * separation, axis=0)

        return constant * jax.lax.map(force_on, jnp.arange(q.shape[0]), batch_size=block_size)

    return force
