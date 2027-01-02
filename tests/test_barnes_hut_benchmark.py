"""Tests of the Barnes-Hut benchmark: its reference forces, and one small comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.barnes_hut_comparison import compare, main, scaling_exponents
from benchmarks.force_models import blocked_gravity_force, planar_particles
from cpax.mechanics import gravitational_potential


@pytest.mark.parametrize("distribution", ["uniform", "plummer"])
def test_blocked_direct_sum_matches_the_gravitational_potential(distribution):
    # 50 particles do not fill the last block of 16.
    with jax.enable_x64(True):
        q, masses = planar_particles(distribution, 50, dtype=jnp.float64)
        force = blocked_gravity_force(masses, constant=2.5, block_size=16)(q)
        reference = -jax.grad(gravitational_potential(masses, gravitational_constant=2.5))(q)
        assert q.shape == (50, 2)
        assert q.dtype == masses.dtype == jnp.float64
    np.testing.assert_allclose(force, reference, rtol=0, atol=1e-12 * np.max(np.abs(reference)))


def test_particles_are_reproducible_and_their_distribution_is_checked():
    for first, second in zip(planar_particles("plummer", 8), planar_particles("plummer", 8), strict=True):
        np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match="distribution must be one of"):
        planar_particles("ring", 8)


def test_comparison_reports_time_memory_and_error_of_every_method():
    result = compare("plummer", 64, opening_angles=[0.0, 1.0], dtype=jnp.float32, trials=1, repetitions=2)
    methods = result["methods"]
    forces = ["direct", "blocked", "barnes-hut 0", "barnes-hut 1"]
    parts = ["tree construction", "traversal 0", "traversal 1"]
    assert list(methods) == forces + parts
    for method in methods.values():
        assert method["compile_ms_median"] > 0
        assert method["evaluation_us_median"] > 0
    # Exact methods differ from the float64 reference by round-off only.
    for name in ("direct", "blocked", "barnes-hut 0"):
        assert methods[name]["force_error"]["median"] < 1e-5
    assert 1e-4 < methods["barnes-hut 1"]["force_error"]["median"] < 0.1
    assert not any("force_error" in methods[name] for name in parts)


def test_direct_sum_that_needs_too_much_memory_is_skipped():
    result = compare(
        "uniform", 64, opening_angles=[0.5], dtype=jnp.float32, trials=1, repetitions=1, max_direct_bytes=1000
    )
    direct = result["methods"]["direct"]
    assert "evaluation_us_median" not in direct
    assert direct["skipped_because_of_bytes"] > 1000
    assert "evaluation_us_median" in result["methods"]["blocked"]


def test_scaling_exponents_recover_a_power_law():
    cases = [
        {"distribution": "uniform", "size": n, "methods": {"direct": {"evaluation_us_median": 3.0 * n**2}}}
        for n in (16, 64, 1024)
    ]
    # A skipped measurement leaves no pair to compare.
    cases.append({"distribution": "uniform", "size": 4096, "methods": {"direct": {"skipped_because_of_bytes": 1}}})
    exponents = scaling_exponents(cases)
    assert [(e["from"], e["to"]) for e in exponents] == [(16, 64), (64, 1024)]
    np.testing.assert_allclose([e["exponent"] for e in exponents], 2.0)


def test_command_line_writes_a_report(tmp_path, capsys):
    output = tmp_path / "report.json"
    arguments = ["--sizes", "16", "32", "--distributions", "uniform", "--opening-angles", "0.5"]
    main([*arguments, "--trials", "1", "--repetitions", "1", "--output", str(output)])
    assert output.read_text().startswith("{")
    assert "barnes-hut 0.5" in capsys.readouterr().out
