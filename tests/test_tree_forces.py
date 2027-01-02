"""Force tests for the traversal of the 2D spatial tree (Barnes-Hut)."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cpax.mechanics import AutodiffForce, gravitational_potential
from cpax.mechanics._tree import TreeStatus, bounding_square, build_tree, tree_forces

# Not 1, so that a missing factor G makes the comparison with the exact forces fail.
GRAVITATIONAL_CONSTANT = 2.5


def sample(kind, count, seed, dtype=np.float32):
    """Return random positions and masses: uniform in [-1, 1]^2, or four Gaussian clusters."""
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        positions = rng.uniform(-1.0, 1.0, size=(count, 2))
    else:
        centers = rng.uniform(-1.0, 1.0, size=(4, 2))
        positions = centers[rng.integers(4, size=count)] + 0.05 * rng.standard_normal((count, 2))
    masses = rng.uniform(0.1, 10.0, size=count)
    return jnp.asarray(positions, dtype=dtype), jnp.asarray(masses, dtype=dtype)


def barnes_hut(positions, masses, opening_angle, *, max_depth=24):
    """Return the tree forces in the bounding square of ``positions``, and the tree.

    This is the force calculation without its validation and error reporting.
    """
    center, half_width = bounding_square(positions)
    tree = build_tree(
        positions, masses, center, half_width, max_nodes=16 * positions.shape[0] + 64, max_depth=max_depth
    )
    forces = tree_forces(
        tree, positions, masses, opening_angle=opening_angle, gravitational_constant=GRAVITATIONAL_CONSTANT
    )
    return forces, tree


def exact_forces(positions, masses):
    """Return the reference forces: AutodiffForce on gravitational_potential."""
    potential = gravitational_potential(masses, gravitational_constant=GRAVITATIONAL_CONSTANT)
    return AutodiffForce()(positions, potential, None)


def pairwise_force_scale(positions, masses):
    """Return the sum of the magnitudes of the pairwise forces on each particle.

    Any summation order of the pairwise forces has a round-off error of a few
    eps of this scale. It does not shrink when the forces on a particle
    cancel, unlike the magnitude of the total force.
    """
    positions = np.asarray(positions, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    squared_distance = np.sum((positions[:, None, :] - positions[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(squared_distance, np.inf)
    return GRAVITATIONAL_CONSTANT * masses * np.sum(masses[None, :] / squared_distance, axis=1)


def force_error(forces, reference):
    """Return the magnitude of the error of each particle's force, in float64."""
    return np.linalg.norm(np.asarray(forces, dtype=np.float64) - np.asarray(reference, dtype=np.float64), axis=1)


def assert_exact(forces, positions, masses, *, rtol):
    """Check that ``forces`` agree with the exact forces up to ``rtol`` of the pairwise force scale."""
    error = force_error(forces, exact_forces(positions, masses))
    np.testing.assert_array_less(error, rtol * pairwise_force_scale(positions, masses))


def assert_same_forces(forces, expected, positions, masses):
    """Check that two float32 evaluations of the same tree forces agree up to round-off.

    Programs that are compiled differently, for example with ``vmap``, may
    round differently, and how much depends on the processor. A tolerance
    relative to the force itself is too strict where the pairwise forces on a
    particle nearly cancel.

    Above θ = 0, the rounding of an accepted cell's centre of mass adds to the
    round-off of the sum. It is about eps |x|, which changes the force of a
    cell at distance d by a fraction eps |x| / d. In the clustered samples
    |x| / d is above 10, so a few eps of the pairwise force scale is too strict.
    """
    tolerance = ROUNDOFF[np.float32] * pairwise_force_scale(positions, masses)
    np.testing.assert_array_less(force_error(forces, expected), tolerance)


# The exact limit and its round-off

# Round-off of the force relative to the pairwise force scale: about 80 eps in
# float32 and 500 eps in float64, which leaves room for the different
# summation orders of the tree and of the autodiff reference.
ROUNDOFF = {np.float32: 1e-5, np.float64: 1e-13}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["uniform", "clustered"])
@pytest.mark.parametrize("seed", range(2))
def test_zero_opening_angle_gives_the_exact_forces(kind, seed, dtype):
    with jax.enable_x64(dtype == np.float64):
        positions, masses = sample(kind, 128, seed, dtype)
        forces, tree = barnes_hut(positions, masses, 0.0)
        assert int(tree.status) == TreeStatus.SUCCESS
        assert forces.shape == positions.shape
        assert forces.dtype == positions.dtype
        assert_exact(forces, positions, masses, rtol=ROUNDOFF[dtype])


@pytest.mark.parametrize("opening_angle", [0.0, 0.5, 1.0])
def test_a_pair_interacts_exactly_at_every_opening_angle(opening_angle):
    # Each particle is the other's leaf, and a leaf is always exact.
    positions = jnp.asarray([[0.3, -0.2], [-0.4, 0.7]], dtype=jnp.float32)
    masses = jnp.asarray([2.0, 0.5], dtype=jnp.float32)
    forces, _ = barnes_hut(positions, masses, opening_angle)
    assert_exact(forces, positions, masses, rtol=ROUNDOFF[np.float32])


def test_a_single_particle_feels_no_force():
    # The root is a leaf that holds the target itself.
    positions = jnp.asarray([[0.3, -0.2]], dtype=jnp.float32)
    forces, _ = barnes_hut(positions, jnp.ones(1), 0.5)
    np.testing.assert_array_equal(forces, np.zeros((1, 2)))
    assert forces.dtype == jnp.float32


def test_no_particles_give_an_empty_force_array():
    # bounding_square() needs a particle, so this tree has an explicit root.
    positions = jnp.zeros((0, 2), dtype=jnp.float32)
    masses = jnp.zeros(0, dtype=jnp.float32)
    tree = build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=1, max_depth=16)
    forces = tree_forces(tree, positions, masses, opening_angle=0.5, gravitational_constant=GRAVITATIONAL_CONSTANT)
    assert forces.shape == (0, 2)
    assert forces.dtype == jnp.float32


# The approximation for opening angles above zero


def test_force_error_decreases_with_the_opening_angle():
    # float64, so that round-off does not blur the approximation error.
    with jax.enable_x64(True):
        positions, masses = sample("clustered", 256, 7, np.float64)
        reference = exact_forces(positions, masses)
        magnitude = np.linalg.norm(np.asarray(reference), axis=1)

        def rms_relative_error(opening_angle):
            forces, _ = barnes_hut(positions, masses, opening_angle)
            return np.sqrt(np.mean((force_error(forces, reference) / magnitude) ** 2))

        errors = [rms_relative_error(opening_angle) for opening_angle in [1.0, 0.75, 0.5, 0.25, 0.0]]

    # The approximation is in effect at θ = 1, and it vanishes at θ = 0.
    assert errors[0] > 1e-3
    assert errors[-1] < 1e-12
    assert all(larger > smaller for larger, smaller in itertools.pairwise(errors))


def test_total_force_vanishes_only_in_the_exact_limit():
    # Barnes-Hut breaks Newton's third law: the force of an accepted cell on a
    # particle differs from the reaction that the particle exerts on each of
    # the cell's particles. Only the exact pairwise sum conserves momentum.
    positions, masses = sample("clustered", 128, 3)

    def total_force(opening_angle):
        forces, _ = barnes_hut(positions, masses, opening_angle)
        return np.linalg.norm(np.sum(np.asarray(forces, dtype=np.float64), axis=0))

    # About 10 eps of the summed pairwise force scale. The exact total is
    # typically 1e-8 of that scale, and the total at θ = 0.75 above 1e-4.
    roundoff = 1e-6 * np.sum(pairwise_force_scale(positions, masses))
    assert total_force(0.0) < roundoff
    assert total_force(0.75) > 10 * roundoff


def test_offset_term_opens_a_cell_whose_centre_of_mass_is_near_its_far_corner():
    # The root is [-1, 1]^2. Its upper-right quadrant [0, 1]^2 holds a light
    # particle near its lower-left corner and a heavy one near its upper-right
    # corner, so the quadrant's centre of mass lies far from the light
    # particle. The target sits just across the corner, in the lower-left
    # quadrant, only 0.14 from the light particle.
    target, light = 0, 1
    positions = jnp.asarray([[-0.05, -0.05], [0.05, 0.05], [0.9, 0.9]], dtype=jnp.float32)
    masses = jnp.asarray([1.0, 1.0, 10.0], dtype=jnp.float32)
    tree = build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=64, max_depth=8)

    quadrant = int(tree.children[0, 1])
    side = 2 * float(tree.half_width[quadrant])
    center_of_mass = np.asarray(tree.center_of_mass[quadrant])
    offset = np.linalg.norm(center_of_mass - np.asarray(tree.center[quadrant]))
    distance = np.linalg.norm(center_of_mass - np.asarray(positions[target]))

    # At θ = 1 the plain test d > s / θ accepts the quadrant for the target,
    # whose force would then be about 87 % too small: the monopole at the
    # centre of mass, 1.23 away, replaces the light particle 0.14 away. The
    # plain test even accepts the quadrant for the light particle inside it,
    # which would then attract itself.
    assert distance > side
    assert np.linalg.norm(center_of_mass - np.asarray(positions[light])) > side
    # With the offset term, d > s / θ + δ fails, so the quadrant is opened.
    # Its particles then lie in leaves of their own, and every force is exact.
    assert not distance > side + offset

    forces = tree_forces(tree, positions, masses, opening_angle=1.0, gravitational_constant=GRAVITATIONAL_CONSTANT)
    assert_exact(forces, positions, masses, rtol=ROUNDOFF[np.float32])


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_a_full_tree_fits_the_traversal_stack(depth):
    # One particle at the centre of every cell at depth `depth`, so every
    # internal node has four internal children, and max_depth is just enough.
    # This is the worst case for the stack: opening a node at depth k leaves
    # up to three siblings at each depth from 1 to k and pushes four children,
    # 3 * depth - 2 entries in all. At θ = 0 the traversal opens every node.
    spacing = 2.0 / 2**depth
    coordinates = -1.0 + spacing * (np.arange(2**depth) + 0.5)
    positions = jnp.asarray(np.stack(np.meshgrid(coordinates, coordinates), axis=-1).reshape(-1, 2), dtype=jnp.float32)
    masses = jnp.asarray(np.random.default_rng(depth).uniform(0.1, 10.0, size=len(positions)), dtype=jnp.float32)
    tree = build_tree(positions, masses, jnp.zeros(2), 1.0, max_nodes=(4 ** (depth + 1) - 1) // 3, max_depth=depth)
    assert int(tree.status) == TreeStatus.SUCCESS

    forces = tree_forces(tree, positions, masses, opening_angle=0.0, gravitational_constant=GRAVITATIONAL_CONSTANT)
    assert_exact(forces, positions, masses, rtol=ROUNDOFF[np.float32])


# Symmetries


def test_permuting_the_particles_permutes_the_forces():
    positions, masses = sample("clustered", 128, 11)
    permutation = np.random.default_rng(11).permutation(128)

    forces, _ = barnes_hut(positions, masses, 0.5)
    permuted_forces, _ = barnes_hut(positions[permutation], masses[permutation], 0.5)
    # The tree geometry does not depend on the insertion order, so the
    # traversal accepts the same cells and sums them in the same order.
    np.testing.assert_array_equal(permuted_forces, forces[permutation])


def test_translating_the_particles_leaves_the_forces_unchanged():
    # Coordinates on a grid of 2^-10, so that the translation itself is exact
    # in float32 and only the tree's own round-off remains.
    rng = np.random.default_rng(13)
    positions = jnp.asarray(rng.integers(-1024, 1025, size=(128, 2)) / 1024, dtype=jnp.float32)
    masses = jnp.asarray(rng.uniform(0.1, 10.0, size=128), dtype=jnp.float32)

    forces, _ = barnes_hut(positions, masses, 0.5)
    translated_forces, _ = barnes_hut(positions + jnp.asarray([3.0, -5.0]), masses, 0.5)
    error = force_error(translated_forces, forces)
    np.testing.assert_array_less(error, ROUNDOFF[np.float32] * pairwise_force_scale(positions, masses))


# JAX transformations


def test_tree_forces_under_jit_match_eager():
    positions, masses = sample("uniform", 64, 17)
    _, tree = barnes_hut(positions, masses, 0.5)

    def forces(tree, positions, masses, opening_angle):
        return tree_forces(
            tree, positions, masses, opening_angle=opening_angle, gravitational_constant=GRAVITATIONAL_CONSTANT
        )

    jitted = jax.jit(forces)(tree, positions, masses, 0.5)
    assert_same_forces(jitted, forces(tree, positions, masses, 0.5), positions, masses)


def test_vmap_over_the_opening_angle_matches_individual_evaluations():
    # The opening angle is traced, so a θ study needs a single compilation.
    positions, masses = sample("clustered", 64, 19)
    opening_angles = jnp.asarray([0.0, 0.3, 0.6, 1.0], dtype=jnp.float32)

    batched = jax.vmap(lambda opening_angle: barnes_hut(positions, masses, opening_angle)[0])(opening_angles)
    for k, opening_angle in enumerate(opening_angles):
        assert_same_forces(batched[k], barnes_hut(positions, masses, opening_angle)[0], positions, masses)


def test_vmap_over_configurations_matches_individual_evaluations():
    configurations = [sample(kind, 64, seed) for kind, seed in [("uniform", 23), ("clustered", 29), ("clustered", 31)]]
    positions = jnp.stack([positions for positions, _ in configurations])
    masses = jnp.stack([masses for _, masses in configurations])

    batched = jax.vmap(lambda positions, masses: barnes_hut(positions, masses, 0.5)[0])(positions, masses)
    for k in range(len(configurations)):
        assert_same_forces(batched[k], barnes_hut(positions[k], masses[k], 0.5)[0], positions[k], masses[k])


def test_forward_derivative_in_the_exact_limit_matches_the_exact_force():
    # Tree construction and traversal are while loops: forward mode only.
    with jax.enable_x64(True):
        positions, masses = sample("clustered", 64, 37, np.float64)
        tangent = jnp.asarray(np.random.default_rng(37).standard_normal((64, 2)))

        _, derivative = jax.jvp(lambda q: barnes_hut(q, masses, 0.0)[0], (positions,), (tangent,))
        _, reference = jax.jvp(lambda q: exact_forces(q, masses), (positions,), (tangent,))
    np.testing.assert_allclose(derivative, reference, rtol=1e-9, atol=1e-9 * np.max(np.abs(np.asarray(reference))))


def test_forward_derivative_above_the_exact_limit_matches_finite_differences():
    # The accepted cells do not change under a small enough displacement, so
    # the approximate force is differentiable there.
    with jax.enable_x64(True):
        positions, masses = sample("clustered", 64, 41, np.float64)
        tangent = jnp.asarray(np.random.default_rng(41).standard_normal((64, 2)))

        def forces(q):
            return barnes_hut(q, masses, 0.5)[0]

        _, derivative = jax.jvp(forces, (positions,), (tangent,))
        step = 1e-7
        finite_difference = (forces(positions + step * tangent) - forces(positions - step * tangent)) / (2 * step)
    np.testing.assert_allclose(
        derivative, finite_difference, rtol=1e-5, atol=1e-5 * np.max(np.abs(np.asarray(derivative)))
    )
