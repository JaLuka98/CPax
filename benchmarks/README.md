# Benchmarks

These scripts measure parts of CPax on your own machine. They are not part of
the package, and their results are not performance claims: times depend on the
hardware and on the JAX version. Close other programs before a measurement.

| Script | Question | Issue |
|---|---|---|
| `force_comparison.py` | Is an analytical force faster than automatic differentiation? | #72 |
| `barnes_hut_comparison.py` | How does `BarnesHutGravity` compare with direct summation? | #99, #126 |

Run them from this directory, for example:

```bash
uv run barnes_hut_comparison.py --sizes 256 1024 4096 16384 65536 --output report.json
```

This run takes about 18 minutes, most of it for the direct sums at N = 65536.
`--help` lists the options.

## Barnes–Hut gravity

Measured on an Apple M5 CPU with JAX 0.12.2 in float32, at the commit that adds
these results (#126). All numbers, also for an opening angle of 1, are in
[`results/barnes_hut_cpu_sorted.json`](results/barnes_hut_cpu_sorted.json).

### Time of one force evaluation in ms, opening angle 0.5

| Particles | N | Direct (CPax) | Direct in blocks | Barnes–Hut | Tree construction only | Traversal only |
|---|---|---|---|---|---|---|
| uniform | 256 | 0.31 | 0.52 | 1.09 | 0.34 | 0.97 |
| uniform | 1024 | 2.29 | 7.95 | 9.46 | 1.32 | 7.50 |
| uniform | 4096 | 82 | 79 | 43 | 6.20 | 45 |
| uniform | 16384 | 1073 | 1087 | 143 | 18 | 139 |
| uniform | 65536 | – | 29003 | 773 | 74 | 637 |
| plummer | 256 | 0.32 | 0.69 | 2.49 | 0.26 | 1.27 |
| plummer | 1024 | 1.78 | 8.18 | 13 | 1.48 | 11 |
| plummer | 4096 | 84 | 77 | 63 | 6.71 | 65 |
| plummer | 16384 | 1100 | 1146 | 174 | 18 | 179 |
| plummer | 65536 | – | 31108 | 832 | 74 | 1090 |

- **Direct (CPax)** differentiates `gravitational_potential` and stores all pairs.
  At N = 65536, it was skipped because it needs 17 GB.
  **Direct in blocks** is the same sum, written by hand for 64 rows of pairs at a
  time; it is not part of CPax.
- The last two columns are separate measurements of the two parts of Barnes–Hut.
  Single times scatter, so the two parts add up to between 0.6 and 1.4 times the
  time of the whole.

### Force error and memory

| Particles | N | Error at 0.5 | Error at 1 | Direct (CPax) | Direct in blocks | Barnes–Hut |
|---|---|---|---|---|---|---|
| uniform | 256 | 0.6 % / 4 % | 3.5 % / 48 % | 1.1 | 0.2 | 0.3 |
| uniform | 1024 | 0.7 % / 10 % | 4.1 % / 53 % | 16.8 | 0.8 | 1.2 |
| uniform | 4096 | 0.8 % / 8 % | 4.3 % / 46 % | 67.1 | 3.2 | 4.8 |
| uniform | 16384 | 0.9 % / 9 % | 4.6 % / 51 % | 1074 | 12.8 | 19.3 |
| uniform | 65536 | 0.9 % / 10 % | 4.8 % / 53 % | 17180 | 51.1 | 77.3 |
| plummer | 256 | 0.8 % / 5 % | 3.5 % / 26 % | 1.1 | 0.2 | 0.3 |
| plummer | 1024 | 1.0 % / 6 % | 4.1 % / 31 % | 16.8 | 0.8 | 1.2 |
| plummer | 4096 | 1.1 % / 7 % | 4.3 % / 36 % | 67.1 | 3.2 | 4.8 |
| plummer | 16384 | 1.2 % / 7 % | 4.4 % / 36 % | 1074 | 12.8 | 19.3 |
| plummer | 65536 | 1.2 % / 7 % | 4.6 % / 35 % | 17180 | 51.1 | 77.3 |

The errors are the median and the 99 % quantile of the particles' relative force
errors. The last three columns are the compiler's estimates of the memory in MB.

### What this shows

1. **Barnes–Hut pays off for about ten thousand particles or more.** At N = 16384,
   it is 6 to 8 times faster than the direct sum of CPax, and at N = 65536 more
   than 30 times faster than the direct sum in blocks. At N = 1024, the direct sum
   of CPax is still 4 to 7 times faster.
   At N = 4096, neither method is clearly faster. Barnes–Hut is 1.3 to 1.9 times
   faster in the table above, but not in every control run (see below).
2. **The traversal now takes most of the time.** The tree construction takes 9 to
   14 % of a force evaluation for N ≥ 1024, and its time grows about like N.
3. **The tree needs little memory**, but so does a direct sum in blocks. Low memory is
   an advantage only over the dense sum that CPax uses today.

Compilation takes 40 to 90 ms for the direct sum of CPax and 0.4 to 0.8 s for
Barnes–Hut, without a clear dependence on N.

### Control runs with two JAX versions

The same code, measured with both versions in one session. Times in ms, opening
angle 0.5, float32:

| Particles | N | Direct, JAX 0.12.0.1 | Barnes–Hut, JAX 0.12.0.1 | Direct, JAX 0.12.2 | Barnes–Hut, JAX 0.12.2 |
|---|---|---|---|---|---|
| uniform | 4096 | 62 | 77 | 74 | 67 |
| plummer | 4096 | 59 | 97 | 75 | 85 |
| uniform | 16384 | 997 | 169 | 1030 | 144 |
| plummer | 16384 | 945 | 223 | 1069 | 188 |

The older version is paired with jaxlib 0.11.2. The reports are
[`results/barnes_hut_cpu_control_jax_0.12.0.1.json`](results/barnes_hut_cpu_control_jax_0.12.0.1.json)
and [`results/barnes_hut_cpu_control_jax_0.12.2.json`](results/barnes_hut_cpu_control_jax_0.12.2.json).
The version changes the times by less than a factor of 1.3, and Barnes–Hut is 4 to
7 times faster at N = 16384 with both.

### Spare node capacity

The default of `max_nodes` has room for about 8 nodes per particle. A capacity
for all positions (`BarnesHutGravity.worst_case_max_nodes`) makes a whole force
evaluation slower, although the tree is the same. Measured for #126, each with 24
alternating evaluations at an opening angle of 0.5 (not stored as a report):

| Particles | float32 | float64 |
|---|---|---|
| 16384, uniform | 1.20 times | 1.06 times |
| 16384, plummer | 1.11 times | 1.06 times |
| 8 × 2048, plummer, under `vmap` | 1.33 times | 1.51 times |

The memory grows from 19 to 39 MB in float32 and from 36 to 131 MB in float64 for
16384 particles. The smaller default therefore stays.

## Before #126: particles inserted one by one

The first version of `BarnesHutGravity` (#99) inserted the particles one after the
other. These times in ms are for an opening angle of 0.5 and float32:

| Particles | N | Barnes–Hut, JAX 0.12.0.1 | Construction, JAX 0.12.0.1 | Barnes–Hut, JAX 0.12.2 | Construction, JAX 0.12.2 | Construction today |
|---|---|---|---|---|---|---|
| uniform | 1024 | 20 | 20 | 8.5 | 0.9 | 1.3 |
| uniform | 4096 | 259 | 210 | 73 | 30 | 6.2 |
| uniform | 16384 | 2690 | 2977 | 675 | 573 | 18 |
| plummer | 1024 | 34 | 11 | 12 | 1.0 | 1.5 |
| plummer | 4096 | 317 | 238 | 83 | 29 | 6.7 |
| plummer | 16384 | 2677 | 2901 | 784 | 513 | 18 |

- The columns for JAX 0.12.0.1 (with jaxlib 0.11.2) are the original baseline. All
  its numbers are in [`results/barnes_hut_cpu.json`](results/barnes_hut_cpu.json).
- The columns for JAX 0.12.2 are the same code, measured again right before #126.
  They were not stored as a report.
  The newer compiler alone made the insertion 5 to 20 times faster, but its time
  still grew almost like N² for many particles.
- For N ≥ 1024, the direct sums took 16 to 67 % longer in the new report than in
  the original one. Compare times within one report rather than between the two.
