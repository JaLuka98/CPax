"""Benchmark Barnes-Hut gravity against direct summation (CPax issue #99).

Usage example (from ``benchmarks/``):

    uv run barnes_hut_comparison.py --sizes 256 1024 4096 16384 --output report.json

For particles in a plane, the script measures one force evaluation with

- ``direct``: the default of CPax, automatic differentiation of
  ``gravitational_potential``, which stores all pairs;
- ``blocked``: the same exact sum, written by hand for a few rows of pairs at a
  time. It is not part of CPax. It shows how much of the difference is due to
  the memory of the dense sum rather than to the tree;
- ``barnes-hut θ``: ``BarnesHutGravity`` with opening angle θ.

The two parts of Barnes-Hut are also measured on their own: ``tree
construction``, which does not depend on θ, and ``traversal θ``, the forces from
a finished tree. The construction moves much memory, so its time can scatter by
tens of percent for many particles.

It reports compilation time, run time, the compiler's estimate of the memory for
temporary arrays and the result, and the relative force error of each particle
against a float64 sum.

The results are a baseline for later performance work and not a performance
claim: they depend on the platform, and the process should run alone. The
compiler estimates are not peak process or device memory.
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from cpax.mechanics import BarnesHutGravity, NewtonianSystem, SpatialTree
from cpax.mechanics._tree import tree_forces

if __package__:
    from .force_comparison import _measure, _memory_estimate, environment
    from .force_models import blocked_gravity_force, planar_particles
else:
    from force_comparison import _measure, _memory_estimate, environment
    from force_models import blocked_gravity_force, planar_particles

GRAVITATIONAL_CONSTANT = 1.0
# Slow evaluations are repeated less often, but at least twice per trial.
SECONDS_PER_TRIAL = 1.0
MINIMUM_REPETITIONS = 2


def _force_error(force: Callable[[jax.Array], jax.Array], q: jax.Array, reference: np.ndarray) -> dict[str, float]:
    """Return quantiles of the particles' force errors relative to their reference force."""
    difference = np.asarray(jax.jit(force)(q), dtype=np.float64) - reference
    error = np.linalg.norm(difference, axis=1) / np.linalg.norm(reference, axis=1)
    return {"median": float(np.median(error)), "p99": float(np.quantile(error, 0.99)), "max": float(np.max(error))}


def _measure_adaptively(
    function: Callable[[Any], Any], argument: Any, *, trials: int, repetitions: int, max_bytes: float = math.inf
) -> dict[str, Any]:
    """Call ``_measure`` with a number of repetitions that suits the run time.

    The argument may be any PyTree of arrays. Nothing is executed if the compiler estimates that the function needs more
    than ``max_bytes`` of temporary memory.
    """
    executable = jax.jit(function).lower(argument).compile()
    needed = (_memory_estimate(executable) or {}).get("temp_size_in_bytes", 0)
    if needed > max_bytes:
        return {"skipped_because_of_bytes": needed}
    jax.block_until_ready(executable(argument))
    started = time.perf_counter()
    jax.block_until_ready(executable(argument))
    affordable = int(SECONDS_PER_TRIAL / (time.perf_counter() - started))
    repetitions = min(repetitions, max(MINIMUM_REPETITIONS, affordable))
    return {**_measure(function, argument, trials=trials, repetitions=repetitions), "repetitions": repetitions}


def compare(
    distribution: str,
    size: int,
    *,
    opening_angles: Sequence[float],
    dtype: jnp.dtype,
    trials: int,
    repetitions: int,
    max_direct_bytes: float = 4e9,
) -> dict[str, Any]:
    """Measure every method for one set of particles.

    The dense direct sum is skipped if the compiler estimates that it needs
    more than ``max_direct_bytes`` of temporary memory.
    """
    q, masses = planar_particles(distribution, size, dtype=dtype)
    with jax.enable_x64(True):
        exact = blocked_gravity_force(masses.astype(jnp.float64), constant=GRAVITATIONAL_CONSTANT)
        reference = np.asarray(jax.jit(exact)(q.astype(jnp.float64)))

    def barnes_hut(opening_angle: float) -> BarnesHutGravity:
        return BarnesHutGravity(masses, opening_angle=opening_angle, gravitational_constant=GRAVITATIONAL_CONSTANT)

    def system_force(force_calculation: BarnesHutGravity | None) -> Callable[[jax.Array], jax.Array]:
        system = NewtonianSystem(potential=potential, mass=masses, force_calculation=force_calculation)
        # jax.jit cannot hash a bound method of a module with arrays.
        return lambda q: system.force(q)

    def traversal(opening_angle: float) -> Callable[[tuple[SpatialTree, jax.Array]], jax.Array]:
        return lambda tree_and_q: tree_forces(
            *tree_and_q, masses, opening_angle=opening_angle, gravitational_constant=GRAVITATIONAL_CONSTANT
        )

    gravity = barnes_hut(0.5)
    potential = gravity.reference_potential()
    forces = {
        "direct": system_force(None),
        "blocked": blocked_gravity_force(masses, constant=GRAVITATIONAL_CONSTANT),
        **{f"barnes-hut {angle:g}": system_force(barnes_hut(angle)) for angle in opening_angles},
    }

    methods: dict[str, Any] = {}
    for name, force in forces.items():
        limit = max_direct_bytes if name == "direct" else math.inf
        methods[name] = _measure_adaptively(force, q, trials=trials, repetitions=repetitions, max_bytes=limit)
        if "skipped_because_of_bytes" not in methods[name]:
            methods[name]["force_error"] = _force_error(force, q, reference)

    tree = gravity.build_tree(q)
    methods["tree construction"] = _measure_adaptively(
        lambda q: gravity.build_tree(q), q, trials=trials, repetitions=repetitions
    )
    for angle in opening_angles:
        methods[f"traversal {angle:g}"] = _measure_adaptively(
            traversal(angle), (tree, q), trials=trials, repetitions=repetitions
        )
    return {
        "distribution": distribution,
        "size": size,
        "dtype": str(q.dtype),
        "num_nodes": int(tree.num_nodes),
        "max_nodes": int(tree.children.shape[0]),
        "methods": methods,
    }


def scaling_exponents(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``p`` of ``time ~ N**p`` between consecutive sizes, for each distribution and method."""
    times: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for case in cases:
        for name, method in case["methods"].items():
            if "evaluation_us_median" in method:
                series = times.setdefault((case["distribution"], name), [])
                series.append((case["size"], method["evaluation_us_median"]))
    return [
        {
            "distribution": distribution,
            "method": name,
            "from": small,
            "to": large,
            "exponent": math.log(large_time / small_time) / math.log(large / small),
        }
        for (distribution, name), series in times.items()
        for (small, small_time), (large, large_time) in pairwise(sorted(series))
    ]


def _print_case(case: dict[str, Any]) -> None:
    print(f"\n{case['distribution']}, N = {case['size']}, {case['num_nodes']} of {case['max_nodes']} nodes")
    print(f"  {'method':18s} {'compile':>10s} {'run':>12s} {'memory':>10s} {'median error':>13s} {'99 % below':>11s}")
    for name, method in case["methods"].items():
        if "skipped_because_of_bytes" in method:
            print(f"  {name:18s} skipped: needs {method['skipped_because_of_bytes'] / 1e9:.1f} GB")
            continue
        estimate = method["compiler_memory_bytes"]
        memory = estimate and estimate["temp_size_in_bytes"] + estimate["output_size_in_bytes"]
        line = f"  {name:18s} {method['compile_ms_median']:7.0f} ms {method['evaluation_us_median'] / 1e3:9.2f} ms"
        line += f" {memory / 1e6:7.1f} MB" if memory is not None else f" {'?':>10s}"
        if "force_error" in method:
            line += f" {method['force_error']['median']:13.1e} {method['force_error']['p99']:11.1e}"
        print(line, flush=True)


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 1024, 4096], help="Particle counts")
    parser.add_argument("--distributions", nargs="+", choices=["uniform", "plummer"], default=["uniform", "plummer"])
    parser.add_argument("--opening-angles", nargs="+", type=float, default=[0.5, 1.0])
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    parser.add_argument("--trials", type=int, default=3, help="Cold compilation trials per method")
    parser.add_argument("--repetitions", type=int, default=25, help="Most evaluations per trial")
    parser.add_argument(
        "--max-direct-gb", type=float, default=4.0, help="Skip the dense direct sum above this memory estimate"
    )
    parser.add_argument("--output", type=Path, help="Write machine-readable JSON results")
    args = parser.parse_args(arguments)
    if min(args.trials, args.repetitions) <= 0 or min(args.sizes) < 2:
        parser.error("Trials and repetitions must be positive, and sizes at least 2.")

    with jax.enable_x64(args.precision == "float64"):
        report: dict[str, Any] = {
            **environment(),
            "note": "Times include dispatch and synchronisation; compiler memory is not peak RSS/device memory.",
            "cases": [],
        }
        for distribution in args.distributions:
            for size in sorted(args.sizes):
                case = compare(
                    distribution,
                    size,
                    opening_angles=args.opening_angles,
                    dtype=jnp.dtype(args.precision),
                    trials=args.trials,
                    repetitions=args.repetitions,
                    max_direct_bytes=1e9 * args.max_direct_gb,
                )
                report["cases"].append(case)
                _print_case(case)
    report["scaling_exponents"] = scaling_exponents(report["cases"])
    print("\nRun time ~ N**p between consecutive sizes:")
    for entry in report["scaling_exponents"]:
        print(
            f"  {entry['distribution']:8s} {entry['method']:18s} {entry['from']:6d} -> {entry['to']:6d}: "
            f"p = {entry['exponent']:.2f}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
