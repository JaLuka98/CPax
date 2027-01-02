"""Pairwise gravitational potential and force regression tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cpax
from cpax.mechanics import NewtonianSystem, PhaseSpaceState, gravitational_potential
from cpax.solvers import VelocityVerlet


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
        (jnp.ones(2), jnp.ones(2), ValueError, "gravitational_constant must be a finite real scalar"),
        (jnp.ones(2), float("nan"), ValueError, "gravitational_constant must be a finite real scalar"),
        (jnp.ones(2), True, ValueError, "gravitational_constant must be a finite real scalar"),
    ],
)
def test_gravitational_potential_rejects_invalid_parameters(masses, gravitational_constant, exception, message):
    with pytest.raises(exception, match=message):
        gravitational_potential(masses, gravitational_constant=gravitational_constant)


def test_traced_gravitational_constant_must_be_scalar():
    with pytest.raises(ValueError, match="gravitational_constant must be scalar"):
        jax.jit(lambda constant: gravitational_potential(jnp.ones(2), gravitational_constant=constant)(jnp.eye(2)))(
            jnp.ones(2)
        )


def test_a_negative_gravitational_constant_gives_repulsion():
    q = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    attraction, repulsion = (
        -jax.grad(gravitational_potential(jnp.ones(2), gravitational_constant=constant))(q) for constant in (1.0, -1.0)
    )
    assert float(attraction[0, 0]) > 0
    np.testing.assert_array_equal(repulsion, -attraction)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("constant", [2, np.int32(2), jnp.asarray(2, dtype=jnp.int32)])
def test_an_integer_gravitational_constant_acts_like_a_float(constant, x64):
    with jax.enable_x64(x64):
        q = jnp.array([[0.0, 0.0], [1.0, 0.5]], dtype=jnp.float32)
        masses = jnp.ones(2, dtype=jnp.float32)
        actual = gravitational_potential(masses, gravitational_constant=constant)(q)
        expected = gravitational_potential(masses, gravitational_constant=2.0)(q)
        # In particular, it does not promote single precision with x64 enabled.
        assert actual.dtype == expected.dtype == jnp.float32
        np.testing.assert_array_equal(actual, expected)


# Plummer softening (#100)


@pytest.mark.parametrize(("dtype", "rtol"), [(np.float32, 1e-6), (np.float64, 1e-14)])
def test_softened_two_body_potential_and_force_match_the_analytical_formulas(dtype, rtol):
    constant, softening, (m0, m1) = 2.5, 0.7, (1.5, 4.0)
    q = np.asarray([[0.1, -0.2, 0.4], [0.5, 0.3, -0.1]], dtype=dtype)
    with jax.enable_x64(dtype is np.float64):
        masses = jnp.asarray([m0, m1], dtype=dtype)
        potential = gravitational_potential(masses, gravitational_constant=constant, softening=softening)
        value, gradient = jax.value_and_grad(potential)(jnp.asarray(q))
    separation = q[0].astype(np.float64) - q[1].astype(np.float64)
    softened_distance = np.sqrt(separation @ separation + softening**2)
    force = -constant * m0 * m1 * separation / softened_distance**3
    assert gradient.dtype == dtype
    np.testing.assert_allclose(value, -constant * m0 * m1 / softened_distance, rtol=rtol)
    np.testing.assert_allclose(-gradient, [force, -force], rtol=10 * rtol)


def test_gravity_is_unsoftened_by_default():
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((8, 3)), dtype=jnp.float32)
    masses = jnp.asarray(rng.uniform(0.1, 10.0, size=8), dtype=jnp.float32)
    default = jax.value_and_grad(gravitational_potential(masses))(q)
    unsoftened = jax.value_and_grad(gravitational_potential(masses, softening=0.0))(q)
    softened = gravitational_potential(masses, softening=0.1)(q)
    jax.tree.map(np.testing.assert_array_equal, default, unsoftened)
    # Softening weakens the binding.
    assert float(default[0]) < float(softened) < 0


def test_softening_makes_coincident_particles_regular():
    constant, softening, masses = 2.5, 0.2, jnp.asarray([1.5, 4.0])
    potential = gravitational_potential(masses, gravitational_constant=constant, softening=softening)
    q = jnp.asarray([[0.3, -0.2], [0.3, -0.2]])
    strength = constant * 1.5 * 4.0
    np.testing.assert_allclose(potential(q), -strength / softening, rtol=1e-6)
    np.testing.assert_array_equal(jax.grad(potential)(q), 0.0)
    # At small separations, the softened force is a spring of stiffness
    # G m1 m2 / softening^3. Both modes differentiate the force at contact.
    spring = strength / softening**3 * np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    expected = np.einsum("ij,kl->ikjl", spring, np.eye(2))
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(derivative(jax.grad(potential))(q), expected, rtol=1e-5)


def test_softened_binary_has_a_bounded_energy_error_with_velocity_verlet():
    # An eccentric orbit that passes well inside the softening length. The run
    # covers about 90 periods.
    with jax.enable_x64(True):
        masses = jnp.asarray([1.0, 0.5])
        potential = gravitational_potential(masses, gravitational_constant=1.0, softening=0.3)
        system = NewtonianSystem(potential=potential, mass=masses)
        q = jnp.asarray([[-1.0 / 3.0, 0.0], [2.0 / 3.0, 0.0]])
        p = jnp.asarray([[0.0, -0.1], [0.0, 0.1]])
        # No opt-in: the force is the exact gradient of a smooth potential.
        solution = cpax.solve(
            cpax.IVP(system, PhaseSpaceState(q=q, p=p), (0.0, 200.0)),
            solver=VelocityVerlet(),
            dt0=0.01,
            saveat=cpax.SaveAt.linspace(20001),
            max_steps=20001,
        )
        energy = np.asarray(jax.vmap(system.energy)(solution.ys))
        separation = np.linalg.norm(np.asarray(solution.ys.q[:, 0] - solution.ys.q[:, 1]), axis=1)
    assert separation.min() < 0.3 < separation.max()
    error = np.abs(energy / energy[0] - 1.0)
    first, last = error[:2000].max(), error[-2000:].max()
    # Measured: 1.7e-3, and a quarter of it for half the step size.
    assert first < 2e-3
    # Bounded: the error at the end is no larger than at the beginning.
    assert last < 1.01 * first


@pytest.mark.parametrize("softening", [-0.1, float("nan"), float("inf"), True, "0.1", jnp.asarray([0.1]), jnp.ones(2)])
def test_invalid_softening_is_rejected(softening):
    with pytest.raises(ValueError, match="softening must be a nonnegative finite real scalar"):
        gravitational_potential(jnp.ones(2), softening=softening)


def test_traced_softening_must_be_scalar():
    q = jnp.asarray([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="softening must be scalar"):
        jax.jit(lambda softening: gravitational_potential(jnp.ones(2), softening=softening)(q))(jnp.ones(2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vmap_over_the_softening_length(dtype):
    with jax.enable_x64(dtype is np.float64):
        masses = jnp.asarray([1.0, 2.0, 3.0], dtype=dtype)
        q = jnp.asarray([[0.0, 0.0], [1.0, 0.1], [0.2, 1.0]], dtype=dtype)

        def force(softening):
            return -jax.grad(gravitational_potential(masses, softening=softening))(q)

        softenings = jnp.asarray([0.0, 0.1, 1.0], dtype=dtype)
        batched = jax.jit(jax.vmap(force))(softenings)
        assert batched.dtype == dtype
        for forces, softening in zip(batched, softenings, strict=True):
            np.testing.assert_allclose(forces, force(float(softening)), rtol=1e-5 if dtype is np.float32 else 1e-13)


def test_softening_does_not_promote_single_precision_positions():
    with jax.enable_x64(True):
        masses = jnp.ones(2, dtype=jnp.float32)
        q = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
        # JAX promotes a float64 array, but not a Python number.
        softening = jnp.asarray(0.1, dtype=jnp.float64)
        potential = gravitational_potential(masses, gravitational_constant=jnp.float32(1.0), softening=softening)
        assert potential(q).dtype == jnp.float32
