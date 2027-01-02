# Benchmarks

These scripts measure parts of CPax on your own machine. They are not part of
the package, and their results are not performance claims: times depend on the
hardware and on the JAX version. Close other programs before a measurement.

| Script | Question | Issue |
|---|---|---|
| `force_comparison.py` | Is an analytical force faster than automatic differentiation? | #72 |
| `barnes_hut_comparison.py` | How does `BarnesHutGravity` compare with direct summation? | #99 |

Run them from this directory, for example:

```bash
uv run barnes_hut_comparison.py --sizes 256 1024 4096 16384 --output report.json
```

This run takes about six minutes. `--help` lists the options.

## Baseline for Barnes–Hut gravity

Later performance work on `BarnesHutGravity` can be compared with this baseline.
It was measured on an Apple M5 CPU with JAX 0.12.0.1 in float32, at the
commit that adds this file. All numbers, also for an opening angle of 1, are in
[`results/barnes_hut_cpu.json`](results/barnes_hut_cpu.json).

### Time of one force evaluation in ms, opening angle 0.5

| Particles | N | Direct (CPax) | Direct in blocks | Barnes–Hut | Tree construction only | Traversal only |
|---|---|---|---|---|---|---|
| uniform | 256 | 0.27 | 0.69 | 2.04 | 1.43 | 1.33 |
| uniform | 1024 | 1.64 | 5.43 | 20 | 20 | 9.08 |
| uniform | 4096 | 52 | 57 | 259 | 210 | 44 |
| uniform | 16384 | 775 | 740 | 2690 | 2977 | 136 |
| plummer | 256 | 0.27 | 0.68 | 2.21 | 1.02 | 1.50 |
| plummer | 1024 | 1.54 | 5.63 | 34 | 11 | 13 |
| plummer | 4096 | 50 | 59 | 317 | 238 | 59 |
| plummer | 16384 | 839 | 688 | 2677 | 2901 | 184 |

- **Direct (CPax)** differentiates `gravitational_potential` and stores all pairs.
  **Direct in blocks** is the same sum, written by hand for 64 rows of pairs at a
  time; it is not part of CPax.
- The last two columns are separate measurements of the two parts of Barnes–Hut.
  The time of the construction scatters by 15 % and more for many particles,
  because it is limited by memory traffic. The parts therefore do not add up
  exactly.

### Force error and memory

| Particles | N | Error at 0.5 | Error at 1 | Direct (CPax) | Direct in blocks | Barnes–Hut |
|---|---|---|---|---|---|---|
| uniform | 256 | 0.6 % / 4 % | 3.5 % / 48 % | 1.1 | 0.2 | 0.3 |
| uniform | 1024 | 0.7 % / 10 % | 4.1 % / 53 % | 16.8 | 0.8 | 1.2 |
| uniform | 4096 | 0.8 % / 8 % | 4.3 % / 46 % | 67.1 | 3.2 | 4.7 |
| uniform | 16384 | 0.9 % / 9 % | 4.6 % / 51 % | 1074 | 12.8 | 18.9 |
| plummer | 256 | 0.8 % / 5 % | 3.5 % / 26 % | 1.1 | 0.2 | 0.3 |
| plummer | 1024 | 1.0 % / 6 % | 4.1 % / 31 % | 16.8 | 0.8 | 1.2 |
| plummer | 4096 | 1.1 % / 7 % | 4.3 % / 36 % | 67.1 | 3.2 | 4.7 |
| plummer | 16384 | 1.2 % / 7 % | 4.4 % / 36 % | 1074 | 12.8 | 18.9 |

The errors are the median and the 99 % quantile of the particles' relative force
errors. The last three columns are the compiler's estimates of the memory in MB.

### What this shows

1. **Barnes–Hut does not pay off yet.** Up to N = 16384, it is slower than both
   direct sums. Against the direct sum of CPax, its disadvantage shrinks from a
   factor of more than 10 at N = 1024 to about 3 at N = 16384.
2. **The tree construction is the reason.** It takes more than 90 % of the time at
   N = 16384 and grows almost like N². Inserting a particle still copies whole
   node arrays (#99).
3. **The traversal scales well.** From N = 4096 to 16384, its time grows a little
   more slowly than N. At N = 16384, it is about 5 times faster than the direct
   sum of CPax.
4. **The tree needs little memory**, but so does a direct sum in blocks. Low memory is
   an advantage only over the dense sum that CPax uses today.

Compilation takes 50 to 75 ms for the direct sum of CPax and 0.3 to 0.6 s for
Barnes–Hut, without a clear dependence on N.
