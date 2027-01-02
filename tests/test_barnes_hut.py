"""Tests for BarnesHutGravity: validation, defaults, and how it reports a tree that cannot be built."""

import os
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cpax
from cpax import mechanics
from cpax.mechanics import (
    ApproximateGradientForce,
    AutodiffForce,
    BarnesHutGravity,
    NewtonianSystem,
    PhaseSpaceState,
    SpatialTree,
    TreeStatus,
    gravitational_potential,
)
from cpax.mechanics._tree import build_tree, tree_forces
from cpax.solvers import VelocityVerlet


def clustered(count, seed, dtype=np.float32):
    """Return positions in four Gaussian clusters, and random masses."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1.0, 1.0, size=(4, 2))
    positions = centers[rng.integers(4, size=count)] + 0.05 * rng.standard_normal((count, 2))
    masses = rng.uniform(0.1, 10.0, size=count)
    return jnp.asarray(positions, dtype=dtype), jnp.asarray(masses, dtype=dtype)


@eqx.filter_jit
def evaluate(gravity, q):
    """Evaluate the force without a potential, which BarnesHutGravity ignores."""
    return gravity(q, None, None)


def exact_forces(gravity, q):
    return AutodiffForce()(q, gravity.reference_potential(), None)


# Four particles, two of them coincident, and four that are easy to separate.
SEPARATE = jnp.asarray([[0.0, 0.0], [1.0, 0.1], [0.2, 1.0], [0.7, 0.6]], dtype=jnp.float32)
COINCIDENT = SEPARATE.at[3].set(SEPARATE[0])


# Public names


def test_the_tree_can_be_inspected_but_not_constructed_through_the_public_api():
    assert {"BarnesHutGravity", "SpatialTree", "TreeStatus"} <= set(mechanics.__all__)
    assert isinstance(BarnesHutGravity(jnp.ones(4)).build_tree(SEPARATE), SpatialTree)
    # The functions that build and traverse a tree stay private (#99, decision 2).
    assert not any(hasattr(mechanics, name) for name in ("build_tree", "bounding_square", "tree_forces"))


# Construction and validation


def test_masses_are_the_only_required_argument():
    masses = jnp.asarray([1.0, 2.0, 3.0])
    gravity = BarnesHutGravity(masses)
    np.testing.assert_array_equal(gravity.masses, masses)
    assert float(gravity.opening_angle) == 0.5
    assert float(gravity.softening) == 0.0
    assert gravity.max_nodes is None
    assert gravity.max_depth is None


def test_it_declares_an_approximate_force_that_does_not_conserve_momentum():
    assert issubclass(BarnesHutGravity, ApproximateGradientForce)
    assert BarnesHutGravity.exact_gradient is False
    assert BarnesHutGravity.momentum_conserving is False


@pytest.mark.parametrize(
    "options", [{}, {"gravitational_constant": 2.5}, {"gravitational_constant": 1}, {"softening": 0.1}]
)
def test_reference_potential_is_gravitational_potential_with_the_same_parameters(options):
    # Without options, both use their own default G, so the defaults must agree.
    q, masses = clustered(8, 0)
    reference = BarnesHutGravity(masses, **options).reference_potential()
    np.testing.assert_array_equal(reference(q), gravitational_potential(masses, **options)(q))


@pytest.mark.parametrize(
    ("masses", "options", "exception", "message"),
    [
        # Shared with gravitational_potential.
        (jnp.ones((2, 1)), {}, ValueError, "masses must have shape"),
        (jnp.ones(1), {}, ValueError, "masses must have shape"),
        (jnp.ones(2, dtype=jnp.int32), {}, TypeError, "masses must be floating-point"),
        (jnp.ones(2), {"gravitational_constant": jnp.ones(2)}, ValueError, "must be a finite real scalar"),
        (jnp.ones(2), {"gravitational_constant": float("nan")}, ValueError, "must be a finite real scalar"),
        (jnp.ones(2), {"gravitational_constant": True}, ValueError, "must be a finite real scalar"),
        (jnp.ones(2), {"softening": -0.1}, ValueError, "softening must be a nonnegative"),
        (jnp.ones(2), {"softening": float("inf")}, ValueError, "softening must be a nonnegative"),
        (jnp.ones(2), {"softening": jnp.ones(2)}, ValueError, "softening must be a nonnegative"),
        # Stricter than gravitational_potential.
        (jnp.asarray([1.0, 0.0]), {}, ValueError, "masses must be finite and strictly positive"),
        (jnp.asarray([1.0, -1.0]), {}, ValueError, "strictly positive"),
        (jnp.asarray([1.0, jnp.nan]), {}, ValueError, "masses must be finite"),
        (jnp.ones(2), {"opening_angle": -0.1}, ValueError, "opening_angle must be a nonnegative"),
        (jnp.ones(2), {"opening_angle": float("nan")}, ValueError, "opening_angle must be a nonnegative"),
        (jnp.ones(2), {"opening_angle": True}, ValueError, "opening_angle must be a nonnegative"),
        (jnp.ones(2), {"opening_angle": jnp.asarray([0.5])}, ValueError, "opening_angle must be a nonnegative"),
        (jnp.ones(2), {"opening_angle": 1.01}, ValueError, "opening_angle must not exceed 1"),
        (jnp.ones(2), {"max_nodes": 0}, ValueError, "max_nodes must be a positive integer"),
        (jnp.ones(2), {"max_depth": 8.0}, ValueError, "max_depth must be a positive integer"),
    ],
)
def test_invalid_arguments_are_rejected(masses, options, exception, message):
    with pytest.raises(exception, match=message):
        BarnesHutGravity(masses, **options)


@pytest.mark.parametrize("opening_angle", [0, 0.0, 1, 1.0, np.float32(0.3), jnp.asarray(0.7)])
def test_the_opening_angle_range_includes_both_limits(opening_angle):
    gravity = BarnesHutGravity(jnp.ones(2), opening_angle=opening_angle)
    assert gravity.opening_angle.dtype.kind == "f"
    np.testing.assert_allclose(gravity.opening_angle, opening_angle)


def test_traced_values_are_not_checked_but_shapes_are():
    def construct(masses, opening_angle):
        return BarnesHutGravity(masses, opening_angle=opening_angle).opening_angle

    assert float(jax.jit(construct)(-jnp.ones(2), 2.0)) == 2.0
    with pytest.raises(ValueError, match="opening_angle must be scalar"):
        jax.jit(construct)(jnp.ones(2), jnp.ones(3))


@pytest.mark.parametrize(
    ("q", "exception", "message"),
    [
        (jnp.zeros((3, 2)), ValueError, r"shape \(4, 2\), one 2D position per mass, not \(3, 2\)"),
        (jnp.zeros((4, 3)), ValueError, r"not \(4, 3\)"),
        (jnp.zeros(4), ValueError, r"not \(4,\)"),
        (jnp.zeros((0, 2)), ValueError, r"not \(0, 2\)"),
        (jnp.zeros((4, 2), dtype=jnp.int32), TypeError, "positions must be floating-point"),
    ],
)
def test_positions_that_do_not_match_the_masses_raise_at_trace_time(q, exception, message):
    # eval_shape only traces, so the error cannot come from the values.
    gravity = BarnesHutGravity(jnp.ones(4))
    with pytest.raises(exception, match=message):
        jax.eval_shape(lambda q: gravity(q, None, None), q)
    with pytest.raises(exception, match=message):
        jax.eval_shape(gravity.build_tree, q)


# Forces


@pytest.mark.parametrize(("dtype", "rtol"), [(np.float32, 1e-5), (np.float64, 1e-13)])
def test_zero_opening_angle_reproduces_the_reference_force(dtype, rtol):
    with jax.enable_x64(dtype == np.float64):
        q, masses = clustered(64, 1, dtype)
        gravity = BarnesHutGravity(masses, opening_angle=0)
        forces = evaluate(gravity, q)
        reference = exact_forces(gravity, q)
    assert forces.shape == q.shape
    assert forces.dtype == q.dtype
    np.testing.assert_allclose(forces, reference, rtol=0, atol=rtol * np.max(np.abs(np.asarray(reference))))


@pytest.mark.parametrize(("dtype", "rtol"), [(np.float32, 1e-5), (np.float64, 1e-13)])
@pytest.mark.parametrize("softening", [1e-3, 0.05, 2.0])
def test_zero_opening_angle_reproduces_the_softened_reference_force(softening, dtype, rtol):
    # The clusters have a width of 0.05: the softening lengths are smaller
    # than most separations, comparable to them, and larger than all of them.
    with jax.enable_x64(dtype is np.float64):
        q, masses = clustered(64, 1, dtype)
        gravity = BarnesHutGravity(masses, opening_angle=0.0, softening=softening)
        forces, reference = np.asarray(evaluate(gravity, q)), np.asarray(exact_forces(gravity, q))
        unsoftened = np.asarray(exact_forces(BarnesHutGravity(masses), q))
    assert forces.dtype == dtype
    np.testing.assert_allclose(forces, reference, rtol=0, atol=rtol * np.max(np.abs(reference)))
    assert np.max(np.abs(reference - unsoftened)) > 100 * rtol * np.max(np.abs(reference))


def test_a_distant_cell_attracts_like_a_softened_point_mass():
    # At θ = 1, the first particle sees the tight pair as one cell. The
    # softening is as large as the distance, so it dominates the force.
    masses = jnp.asarray([2.0, 1.0, 3.0])
    q = jnp.asarray([[-1.0, -1.0], [0.85, 0.85], [0.95, 0.95]])
    gravity = BarnesHutGravity(masses, opening_angle=1.0, gravitational_constant=2.5, softening=2.0)
    separation = np.asarray([-1.0, -1.0]) - (1.0 * np.asarray([0.85, 0.85]) + 3.0 * np.asarray([0.95, 0.95])) / 4.0
    expected = -2.5 * 2.0 * 4.0 * separation / (separation @ separation + 2.0**2) ** 1.5
    np.testing.assert_allclose(evaluate(gravity, q)[0], expected, rtol=1e-6)
    # The cell is indeed not opened: the pairwise sum is slightly different.
    assert not np.allclose(exact_forces(gravity, q)[0], expected, rtol=1e-5, atol=0)


def test_forces_keep_the_dtype_of_the_positions_with_x64_enabled():
    with jax.enable_x64(True):
        q, _ = clustered(8, 1)
        gravity = BarnesHutGravity(jnp.ones(8, dtype=jnp.float64), gravitational_constant=1)
        assert q.dtype == jnp.float32
        assert evaluate(gravity, q).dtype == jnp.float32


def test_default_opening_angle_has_the_documented_accuracy():
    q, masses = clustered(512, 3)
    gravity = BarnesHutGravity(masses)
    reference = np.asarray(exact_forces(gravity, q))
    error = np.linalg.norm(evaluate(gravity, q) - reference, axis=1) / np.linalg.norm(reference, axis=1)
    # The lower bound checks that the approximation is in effect at all.
    assert 1e-4 < np.median(error) < 1e-2


def test_build_tree_returns_the_tree_of_the_force_evaluation():
    q, masses = clustered(64, 5)
    gravity = BarnesHutGravity(masses, opening_angle=0.7, gravitational_constant=2.5)
    tree = eqx.filter_jit(gravity.build_tree)(q)
    assert int(tree.status) == TreeStatus.SUCCESS
    forces = eqx.filter_jit(tree_forces)(tree, q, masses, opening_angle=0.7, gravitational_constant=2.5)
    np.testing.assert_allclose(evaluate(gravity, q), forces, rtol=0, atol=1e-6 * np.max(np.abs(np.asarray(forces))))


def test_vmap_over_the_opening_angle():
    q, masses = clustered(32, 7)
    opening_angles = jnp.asarray([0.0, 0.5, 1.0])
    batched = jax.vmap(lambda angle: BarnesHutGravity(masses, opening_angle=angle)(q, None, None))(opening_angles)
    for forces, angle in zip(batched, opening_angles, strict=True):
        expected = evaluate(BarnesHutGravity(masses, opening_angle=angle), q)
        np.testing.assert_allclose(forces, expected, rtol=1e-5, atol=1e-5 * np.max(np.abs(np.asarray(expected))))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vmap_over_the_softening_length(dtype):
    with jax.enable_x64(dtype is np.float64):
        q, masses = clustered(32, 7, dtype)
        softenings = jnp.asarray([0.0, 0.05, 1.0], dtype=dtype)
        batched = jax.vmap(lambda softening: BarnesHutGravity(masses, softening=softening)(q, None, None))(softenings)
        for forces, softening in zip(batched, softenings, strict=True):
            expected = np.asarray(evaluate(BarnesHutGravity(masses, softening=softening), q))
            np.testing.assert_allclose(forces, expected, rtol=0, atol=1e-5 * np.max(np.abs(expected)))


def test_forward_derivatives_pass_through_the_failure_check():
    with jax.enable_x64(True):
        q, masses = clustered(16, 9, np.float64)
        gravity = BarnesHutGravity(masses, opening_angle=0.0)
        tangent = jnp.asarray(np.random.default_rng(9).standard_normal(q.shape))
        _, derivative = jax.jvp(lambda q: gravity(q, None, None), (q,), (tangent,))
        _, reference = jax.jvp(lambda q: exact_forces(gravity, q), (q,), (tangent,))
    np.testing.assert_allclose(derivative, reference, rtol=0, atol=1e-10 * np.max(np.abs(np.asarray(reference))))


def test_forward_derivatives_with_respect_to_an_integer_gravitational_constant():
    gravity = BarnesHutGravity(jnp.ones(4), gravitational_constant=3)
    tangent = eqx.tree_at(lambda g: g.gravitational_constant, jax.tree.map(jnp.zeros_like, gravity), jnp.ones(()))
    forces, derivative = eqx.filter_jvp(lambda g: g(SEPARATE, None, None), (gravity,), (tangent,))
    # The force is proportional to the gravitational constant.
    np.testing.assert_allclose(3 * derivative, forces, rtol=1e-6)


def test_reverse_mode_derivatives_raise_an_error():
    # JAX cannot differentiate lax.while_loop in reverse mode (#99, decision 13).
    gravity = BarnesHutGravity(jnp.ones(4))
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        jax.grad(lambda q: jnp.sum(gravity(q, None, None) ** 2))(SEPARATE)


# Default limits of the tree


@pytest.mark.parametrize(("dtype", "max_depth"), [(np.float32, 24), (np.float64, 53)])
def test_default_depth_resolves_the_coordinates(dtype, max_depth):
    # The first two particles are two spacings of floating-point numbers
    # apart, just below the edge of the root.
    with jax.enable_x64(dtype == np.float64):
        near_edge = 1 - 2 * np.finfo(dtype).eps
        q = jnp.asarray([[1.0, 0.0], [near_edge, 0.0], [-1.0, 0.0]], dtype=dtype)
        tree = BarnesHutGravity(jnp.ones(3, dtype=dtype)).build_tree(q)
    assert tree.max_depth == max_depth
    assert int(tree.status) == TreeStatus.SUCCESS


@pytest.mark.parametrize("kind", ["clustered", "line", "circle"])
def test_default_capacity_fits_typical_configurations(kind):
    q, masses = clustered(256, 11)
    parameter = np.random.default_rng(11).uniform(0.0, 1.0, size=256)
    if kind == "line":
        q = jnp.asarray(np.stack([parameter, np.zeros(256)], axis=1), dtype=jnp.float32)
    elif kind == "circle":
        angle = 2 * np.pi * parameter
        q = jnp.asarray(np.stack([np.cos(angle), np.sin(angle)], axis=1), dtype=jnp.float32)
    tree = eqx.filter_jit(BarnesHutGravity(masses).build_tree)(q)
    assert int(tree.status) == TreeStatus.SUCCESS


@pytest.mark.parametrize("count", [2, 64])
def test_a_coincident_pair_is_a_depth_failure_at_the_default_capacity(count):
    # The depth failure names the actual problem; more nodes would not help.
    q, masses = clustered(count, 13)
    tree = eqx.filter_jit(BarnesHutGravity(masses).build_tree)(q.at[1].set(q[0]))
    assert int(tree.status) == TreeStatus.MAX_DEPTH_EXCEEDED


def test_explicit_limits_are_used():
    tree = BarnesHutGravity(jnp.ones(4), max_nodes=21, max_depth=7).build_tree(SEPARATE)
    assert tree.children.shape == (21, 4)
    assert tree.max_depth == 7


def test_worst_case_capacity_is_reached_but_never_exceeded():
    # One pair in each of the 16 cells at depth 2, so that no cell of the
    # upper levels is wasted. Each pair shares a cell down to max_depth - 1.
    max_depth = 8
    spacing = 2.0 / 2**max_depth
    corners = -1.0 + 0.5 * np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(-1, 2)
    pairs = np.concatenate([corners + 0.5 * spacing, corners + 1.5 * spacing])
    positions, masses = jnp.asarray(pairs, dtype=jnp.float32), jnp.ones(32, dtype=jnp.float32)

    bound = BarnesHutGravity.worst_case_max_nodes(32, max_depth=max_depth)
    tree = build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=bound, max_depth=max_depth)
    assert int(tree.status) == TreeStatus.SUCCESS
    assert int(tree.num_nodes) == bound


@pytest.mark.parametrize(("x64", "max_depth"), [(False, 24), (True, 53)])
def test_worst_case_capacity_uses_the_default_depth(x64, max_depth):
    with jax.enable_x64(x64):
        assert BarnesHutGravity.worst_case_max_nodes(2) == 1 + 4 * max_depth
        explicit = BarnesHutGravity.worst_case_max_nodes(100, max_depth=max_depth)
        assert BarnesHutGravity.worst_case_max_nodes(100) == explicit


def test_worst_case_capacity_fits_pairs_that_exceed_the_default():
    q, _ = clustered(64, 15)
    q = jnp.concatenate([q, q + 1e-6])
    masses = jnp.ones(128)
    assert int(BarnesHutGravity(masses).build_tree(q).status) == TreeStatus.NODE_CAPACITY_EXCEEDED
    max_nodes = BarnesHutGravity.worst_case_max_nodes(128)
    assert int(BarnesHutGravity(masses, max_nodes=max_nodes).build_tree(q).status) == TreeStatus.SUCCESS


@pytest.mark.parametrize(("num_particles", "options"), [(0, {}), (2.0, {}), (4, {"max_depth": 0})])
def test_worst_case_capacity_rejects_invalid_arguments(num_particles, options):
    with pytest.raises(ValueError, match="must be a positive integer"):
        BarnesHutGravity.worst_case_max_nodes(num_particles, **options)


def test_worst_case_capacity_takes_the_depth_by_keyword_only():
    # A second positional number could be mistaken for the dimension (#131).
    with pytest.raises(TypeError, match="positional argument"):
        BarnesHutGravity.worst_case_max_nodes(1000, 3)


# Reporting a tree that cannot be built

FAILURES = [
    pytest.param({"max_nodes": 4}, SEPARATE, r"node capacity exceeded.*max_nodes=4 .*; 189 is enough", id="nodes"),
    pytest.param({"max_depth": 9}, COINCIDENT, r"maximum depth exceeded.*max_depth=9\..*coincide", id="depth"),
    # More nodes would not help, so the message must not ask for them.
    pytest.param({"max_nodes": 4}, COINCIDENT, r"maximum depth exceeded.*coincide", id="depth-with-few-nodes"),
    pytest.param(
        # The extreme particles lie at plus and minus the largest float32.
        {},
        jnp.finfo(jnp.float32).max * (2 * SEPARATE - 1).at[0].set(-1).at[1].set(1),
        "too large for their floating-point dtype",
        id="overflow",
    ),
]


@pytest.mark.parametrize(("options", "q", "message"), FAILURES)
def test_a_failed_tree_raises_an_error_that_names_the_cause(options, q, message):
    gravity = BarnesHutGravity(jnp.ones(4), **options)
    with pytest.raises(RuntimeError, match=message):
        gravity(q, None, None)
    # Unlike Equinox, jax.jit does not always pass the error on as a RuntimeError.
    with pytest.raises((RuntimeError, ValueError), match=message):
        jax.jit(lambda q: gravity(q, None, None))(q)


def test_softening_does_not_separate_coincident_particles():
    # The force between them would be zero, but the tree cannot be built (#100).
    gravity = BarnesHutGravity(jnp.ones(4), softening=0.1)
    assert np.all(np.isfinite(exact_forces(gravity, COINCIDENT)))
    with pytest.raises(RuntimeError, match="maximum depth exceeded"):
        gravity(COINCIDENT, None, None)


def test_build_tree_returns_a_failed_tree_for_inspection():
    tree = BarnesHutGravity(jnp.ones(4), max_nodes=4).build_tree(SEPARATE)
    assert int(tree.status) == TreeStatus.NODE_CAPACITY_EXCEEDED


def test_one_failing_configuration_stops_the_whole_batch():
    gravity = BarnesHutGravity(jnp.ones(4))
    forces = eqx.filter_jit(jax.vmap(lambda q: gravity(q, None, None)))
    assert np.all(np.isfinite(forces(jnp.stack([SEPARATE, 2 * SEPARATE]))))
    with pytest.raises(RuntimeError, match="maximum depth exceeded"):
        forces(jnp.stack([SEPARATE, COINCIDENT]))


@pytest.mark.parametrize("value", [jnp.nan, jnp.inf])
def test_non_finite_positions_give_nan_forces_like_the_reference(value):
    gravity = BarnesHutGravity(jnp.ones(4))
    q = SEPARATE.at[2, 0].set(value)
    # One bad particle is enough: it takes part in the force on every other one.
    assert np.all(np.isnan(evaluate(gravity, q)))
    assert np.all(np.isnan(exact_forces(gravity, q)).any(axis=1))


def test_non_finite_positions_do_not_affect_the_rest_of_a_batch():
    gravity = BarnesHutGravity(jnp.ones(4))
    batch = jnp.stack([SEPARATE.at[0, 0].set(jnp.nan), SEPARATE])
    forces = jax.vmap(lambda q: gravity(q, None, None))(batch)
    assert np.all(np.isnan(forces[0]))
    np.testing.assert_allclose(forces[1], evaluate(gravity, SEPARATE), rtol=1e-6)


def test_non_finite_positions_do_not_hide_a_failure_in_the_same_batch():
    # NON_FINITE_POSITIONS has a larger code than NODE_CAPACITY_EXCEEDED, and
    # Equinox shows the message with the largest index in the batch.
    gravity = BarnesHutGravity(jnp.ones(4), max_nodes=4)
    batch = jnp.stack([SEPARATE.at[0, 0].set(jnp.nan), SEPARATE])
    with pytest.raises(RuntimeError, match="node capacity exceeded"):
        jax.vmap(lambda q: gravity(q, None, None))(batch)


def test_equinox_can_replace_the_error_by_nan_forces():
    # Equinox reads EQX_ON_ERROR at import, hence the new process. The timeout
    # catches a traversal that does not end because the tree was overwritten.
    script = """
import jax.numpy as jnp
from cpax.mechanics import BarnesHutGravity
# The first and last particle coincide, so the tree fails with and without a
# subdivided root.
q = jnp.asarray([[0.0, 0.0], [1.0, 0.1], [0.2, 1.0], [0.0, 0.0]])
for max_nodes in (1, 5):
    forces = BarnesHutGravity(jnp.ones(4), max_nodes=max_nodes)(q, None, None)
    assert jnp.all(jnp.isnan(forces)), forces
"""
    environment = {**os.environ, "EQX_ON_ERROR": "nan"}
    subprocess.run([sys.executable, "-c", script], env=environment, check=True, timeout=120)


# Use in a NewtonianSystem


def two_body_problem(q, **options):
    masses = jnp.asarray([1.0, 0.5], dtype=jnp.float32)
    gravity = BarnesHutGravity(masses, gravitational_constant=1.0, **options)
    system = NewtonianSystem(potential=gravity.reference_potential(), mass=masses, force_calculation=gravity)
    p = jnp.asarray([[0.0, -0.4], [0.0, 0.4]], dtype=jnp.float32)
    return cpax.IVP(system, PhaseSpaceState(q=jnp.asarray(q, dtype=jnp.float32), p=p), (0.0, 0.5))


def test_solve_requires_the_opt_in_and_records_the_force_calculation():
    problem = two_body_problem([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="BarnesHutGravity only approximates"):
        cpax.solve(problem, solver=VelocityVerlet(), dt0=0.01)

    solution = cpax.solve(problem, solver=VelocityVerlet(allow_approximate_force=True), dt0=0.01)
    assert solution.metadata["force_calculation"] == "BarnesHutGravity"
    assert solution.metadata["exact_gradient_force"] is False


def test_solve_raises_a_failed_tree_even_without_throw():
    problem = two_body_problem([[0.0, 0.0], [1.0, 0.0]], max_nodes=1)
    with pytest.raises(RuntimeError, match="node capacity exceeded"):
        cpax.solve(problem, solver=VelocityVerlet(allow_approximate_force=True), dt0=0.01, throw=False)


# Terms of the potential besides gravity


def external_potential(q):
    return 2.5 * jnp.sum(q**2)


class GravityInExternalField(ApproximateGradientForce):
    """The recipe for an external field in docs/source/physics/mechanics.rst."""

    gravity: BarnesHutGravity
    momentum_conserving = False

    def __call__(self, q, potential, params):
        return self.gravity(q, potential, params) - jax.grad(external_potential)(q)


def test_further_terms_of_the_potential_do_not_change_the_force():
    # A documented limitation. Only the energy contains the further term.
    gravity = BarnesHutGravity(jnp.ones(4))
    reference = gravity.reference_potential()
    alone = NewtonianSystem(potential=reference, mass=1.0, force_calculation=gravity)
    in_field = NewtonianSystem(
        potential=lambda q: reference(q) + external_potential(q), mass=1.0, force_calculation=gravity
    )
    np.testing.assert_array_equal(in_field.force(SEPARATE), alone.force(SEPARATE))
    state = PhaseSpaceState(q=SEPARATE, p=jnp.zeros_like(SEPARATE))
    assert float(in_field.energy(state)) > float(alone.energy(state))


def test_an_external_field_can_be_added_in_a_custom_calculation():
    q, masses = clustered(32, 5)
    gravity = BarnesHutGravity(masses, opening_angle=0.0)
    reference = gravity.reference_potential()
    system = NewtonianSystem(
        potential=lambda q: reference(q) + external_potential(q),
        mass=masses,
        force_calculation=GravityInExternalField(gravity),
    )
    expected = -jax.grad(lambda q: reference(q) + external_potential(q))(q)
    np.testing.assert_allclose(system.force(q), expected, atol=1e-5 * np.max(np.abs(expected)))
