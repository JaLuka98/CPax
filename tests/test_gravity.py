"""Pairwise gravitational potential and force regression tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cpax.mechanics import NewtonianSystem, PhaseSpaceState, gravitational_potential


def test_two_body_gravity_and_zero_net_force():
    masses = jnp.array([1.0, 2.0])
    potential = gravitational_potential(masses)
    q = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    expected = 8.0 * jnp.pi**2
    np.testing.assert_allclose(potential(q), -expected, rtol=1e-6)
    forces = -jax.grad(potential)(q)
    np.testing.assert_allclose(forces, [[expected, 0.0], [-expected, 0.0]], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(jnp.sum(forces, axis=0), [0, 0], atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(forces)))


def test_gravity_mechanics_integration():
    masses = jnp.array([1.0, 1e-3])
    potential = gravitational_potential(masses)
    system = NewtonianSystem(potential=potential, mass=masses)
    state = PhaseSpaceState(jnp.array([[0.0, 0.0], [1.0, 0.0]]), jnp.zeros((2, 2)))
    result = system.vector_field(0.0, state)
    np.testing.assert_allclose(result.q, 0.0)
    assert bool(jnp.all(jnp.isfinite(result.p)))


@pytest.mark.parametrize(
    ("masses", "gravitational_constant", "exception", "message"),
    [
        (jnp.ones((2, 1)), 1.0, ValueError, "masses must have shape"),
        (jnp.ones(1), 1.0, ValueError, "masses must have shape"),
        (jnp.ones(2, dtype=jnp.int32), 1.0, TypeError, "masses must be floating-point"),
        (jnp.ones(2), jnp.ones(2), ValueError, "gravitational_constant must be scalar"),
    ],
)
def test_gravitational_potential_rejects_invalid_parameters(masses, gravitational_constant, exception, message):
    with pytest.raises(exception, match=message):
        gravitational_potential(masses, gravitational_constant=gravitational_constant)
