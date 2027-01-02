"""Star cluster in a plane, simulated with the Barnes--Hut approximation.

Equal masses attract each other with softened gravity. The simulation runs for
several opening angles of the tree and compares their energy errors with the
exact pairwise sum (opening angle 0). Units: the gravitational constant, the
total mass and the scale length of the cluster are 1.

The stars sample a smooth mass distribution, so their gravity is softened.
Without softening, a few close encounters would dominate the energy error at
every opening angle.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

import cpax
from cpax.mechanics import BarnesHutGravity, NewtonianSystem, PhaseSpaceState
from cpax.results import SolutionStatus
from cpax.solvers import VelocityVerlet

GRAVITATIONAL_CONSTANT = 1.0
SOFTENING = 0.05
OPENING_ANGLES = (0.0, 0.25, 0.5, 0.75, 1.0)


def make_gravity(masses, opening_angle) -> BarnesHutGravity:
    return BarnesHutGravity(
        masses,
        opening_angle=opening_angle,
        gravitational_constant=GRAVITATIONAL_CONSTANT,
        softening=SOFTENING,
    )


def make_system(masses, opening_angle) -> NewtonianSystem:
    gravity = make_gravity(masses, opening_angle)
    return NewtonianSystem(potential=gravity.reference_potential(), mass=masses, force_calculation=gravity)


def initial_cluster(num_stars: int = 256, seed: int = 0) -> tuple[jax.Array, PhaseSpaceState]:
    """Return the masses and a cluster that roughly keeps its size.

    The surface density falls off like ``(1 + r**2)**-2``, a Plummer profile
    seen in projection, and is cut off at ``r = 3``. Every star starts with the
    speed of a circular orbit at its position, but in a random direction. The
    cluster then nearly satisfies the virial theorem, ``2 K = -sum(q * F)``,
    without being in exact equilibrium.
    """
    rng = np.random.default_rng(seed)
    masses = jnp.full(num_stars, 1.0 / num_stars)

    # Invert the mass fraction r**2 / (1 + r**2) inside radius r.
    fraction = rng.uniform(0.0, 0.9, num_stars)
    radius = np.sqrt(fraction / (1.0 - fraction))
    angle = rng.uniform(0.0, 2.0 * np.pi, num_stars)
    positions = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    positions = jnp.asarray(positions - positions.mean(axis=0), dtype=masses.dtype)

    # A circular orbit has v**2 / r equal to the inward acceleration.
    acceleration = make_system(masses, 0.0).force(positions) / masses[:, None]
    speed = jnp.sqrt(jnp.maximum(-jnp.sum(positions * acceleration, axis=1), 0.0))
    direction = rng.uniform(0.0, 2.0 * np.pi, num_stars)
    velocities = speed[:, None] * jnp.stack([jnp.cos(direction), jnp.sin(direction)], axis=1)
    velocities = velocities - velocities.mean(axis=0)
    return masses, PhaseSpaceState(q=positions, p=masses[:, None] * velocities)


@eqx.filter_jit
def simulate(masses, initial, opening_angle, *, end_time=4.0, num_steps=1000, samples=41):
    """Return the saved states, their energies and the solver status.

    The opening angle may be traced, so all angles share one compilation.
    """
    system = make_system(masses, opening_angle)
    solution = cpax.solve(
        cpax.IVP(system, initial, (0.0, end_time)),
        solver=VelocityVerlet(allow_approximate_force=True),
        dt0=end_time / num_steps,
        saveat=cpax.SaveAt.linspace(samples),
        max_steps=num_steps + 1,
    )
    # The energy uses the exact pairwise sum. One state after the other keeps
    # the memory at O(N**2).
    return solution.ys, jax.lax.map(system.energy, solution.ys), solution.status


def largest_energy_error(energies) -> float:
    """Return the largest relative deviation from the initial energy."""
    energies = np.asarray(energies, dtype=np.float64)
    return float(np.max(np.abs(energies / energies[0] - 1.0)))


def plot(masses, states, errors: dict[float, float], output: str | Path = "barnes_hut_cluster.png") -> None:
    """Plot the first and last state, the tree of the first, and the energy errors."""
    star_color, line_color = "#257de0", "#c2c2c2"
    fig, (start, end, error) = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")

    limit = 3.6
    for ax, positions, title in (
        (start, states.q[0], "Start, with the squares of the tree"),
        (end, states.q[-1], "End, inner region"),
    ):
        ax.scatter(*np.asarray(positions).T, s=8, color=star_color, linewidths=0, zorder=2)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x", ylabel="y", title=title, aspect="equal")

    # The squares do not depend on the opening angle.
    tree = make_gravity(masses, 0.5).build_tree(states.q[0])
    num_nodes = int(tree.num_nodes)
    half_widths = np.asarray(tree.half_width[:num_nodes])
    corners = np.asarray(tree.center[:num_nodes]) - half_widths[:, None]
    squares = [Rectangle(corner, 2 * h, 2 * h) for corner, h in zip(corners, half_widths, strict=True)]
    start.add_collection(PatchCollection(squares, facecolor="none", edgecolor=line_color, linewidth=0.6, zorder=1))

    error.semilogy(list(errors), list(errors.values()), "o-", color=star_color, linewidth=2, markersize=7)
    error.set(
        xlabel="opening angle",
        ylabel="largest relative energy error",
        title="Energy error",
        xticks=list(errors),
    )
    error.grid(axis="y", color="#e7e7e7")
    error.set_axisbelow(True)
    fig.savefig(output, dpi=110)
    plt.close(fig)


def main() -> None:
    masses, initial = initial_cluster()
    states, errors = {}, {}
    for opening_angle in OPENING_ANGLES:
        states[opening_angle], energies, status = simulate(masses, initial, jnp.asarray(opening_angle))
        if int(status) != SolutionStatus.SUCCESS:
            raise RuntimeError(f"Simulation with opening angle {opening_angle} failed.")
        errors[opening_angle] = largest_energy_error(energies)
        print(f"Opening angle {opening_angle:.2f}: largest relative energy error {errors[opening_angle]:.1e}")
    plot(masses, states[0.5], errors)


if __name__ == "__main__":
    main()
