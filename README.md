# Wildfire Simulation on the GPU

CS6023 GPU Programming, Assignment 4.

A CUDA simulation of a wildfire spreading over an `N x N` terrain (up to 8192 x 8192) for `T` steps (up to 1000). Firefighter crews (up to 1024) put out the fire and refill their water at fire stations. The output must match a reference implementation **byte for byte**, and large tests are timed.

## The simulation

Each cell has a **fuel** value, an **elevation**, and a **state**: unburnt, burning, burnt or wet. In every step, the fire and the crews both read the grid as it was at the start of the step, and their changes combine at the end.

- **Fire spread.** Every burning cell gives heat to the other cells in the 5x5 square around it. The base heat is `H`. It is multiplied by a wind factor `W` if the target is straight downwind, and by a slope factor `S` if the target is more than `D` higher. Upwind and downhill targets are divided by those factors instead. Each source's contribution is rounded down before summing. An unburnt cell with fuel ignites when its total heat reaches `I`. Fire stations never ignite.
- **Burning.** Every burning cell loses 1 fuel per step and becomes burnt when its fuel reaches 0.
- **Crews.** A crew with water walks (at most `R` cells along each axis per step) towards the closest burning cell. "Closest" is measured in steps; ties go to the lowest row, then the lowest column. A crew with no water walks to the closest station instead. A crew that ends on a burning cell puts it out and uses 1 water. A crew that ends on a station refills to `X`. A cell put out in the same step that its fuel runs out ends up wet, not burnt.

## Implementation

All the work is in [`wildfire.cu`](wildfire.cu), which implements `run_simulation()` from [`wildfire.h`](wildfire.h). The timed region includes all allocation and copies. The host loop launches a few kernels per step and reads back one integer, the length of the burning list.

### Hybrid fire step: worklist or full grid

The kernel chosen depends on how much of the grid is burning:

- **Worklist** (`worklist_ignite` + `worklist_apply`). This is used while fewer than **4% of the N² cells** are burning.
  - **Ignition pass** (`worklist_ignite`). It starts one thread per (burning cell, neighbour) pair, so 24 threads per burning cell, which keeps enough memory requests in flight. A step-tagged stamp array, claimed with `atomicExch`, makes sure each candidate's heat is computed and appended only once per step, and the array never needs clearing. This pass only reads the grid, so every heat computation sees the start-of-step grid.
  - **Update pass** (`worklist_apply`). It applies the ignitions in place, then burns down the fuel of the cells that were burning at the start of the step. It builds the next burning list as it goes.
- **Full grid** (`fire_step_full`). This is used above that threshold. It runs one thread per cell in 32x8 tiles and reads from one copy of the state grid while writing the other (double buffering).
  - Each block loads its tile plus a 2-cell halo into shared memory. It loads the elevation tile only when it needs it.
  - Tiles with no burning cell within 2 cells only copy their state.
  - It builds the burning list in the same pass.
- **Division-free heat.** A source's contribution depends only on its wind class (3 options) and slope class (3 options). The 9 possible values of `floor(a / b)` are precomputed once on the host into a `__constant__` table, so there is no division per source.
- **Appending to the burning list.** Both fire paths append with one `atomicAdd` per warp: a `__ballot_sync` plus `__popc` gives each thread its slot.

### Crew targeting

- **Thread per crew** (`crew_step`). This is used while the fire is small: each crew scans the whole burning list.
- **Split search** (`crew_search_split` + `crew_finish`). This is used from **2048 burning cells** up. A 2D grid of (list chunk x crew) blocks scans the list. Each thread checks 4 entries, then the block reduces with a warp shuffle and shared memory, and the result goes into `atomicMin` on a 64-bit key per crew.
- The key is `(steps << 32) | (row << 16) | col`, so the minimum key is exactly the target the spec asks for, ties included.

### Measured thresholds

Both switch points were measured, not guessed. Per-step benchmarks (`tools/bench.cu`) on an MX450 gave:

- **Fire step.** The worklist is about as fast as the full grid at roughly 3% of cells burning when the fire is scattered, and 5–6% when it is one solid blob. This holds for both N = 2048 and N = 4096, so the threshold is a fraction of N². 4% keeps the worst-case loss on either side to about 1.3x.
- **Crew search.** The split search overtakes thread-per-crew at 1000–2000 burning cells, for every C from 1 to 1024.

| End-to-end, vs. the first hybrid version | Before | After | Speedup |
|---|---|---|---|
| N=8192, T=200, 3 fires | 1005 ms | 630 ms | 1.6x |
| N=4096, T=60, 200K scattered fires | 902 ms | 454 ms | 2.0x |
| N=8192, T=100, 50 fires, 64 crews | 6582 ms | 2122 ms | 3.1x |

The "after" outputs were byte-identical to the "before" outputs in every case.

## Build and test

You need an NVIDIA GPU with the CUDA Toolkit.

```bash
nvcc -arch=sm_70 harness.cu wildfire.cu -o main     # the grading build command
./main input/01_sample.in.bin out.bin               # prints "Simulation time: X ms" to stderr
bash run_testcases.sh                               # every input/*.in.bin vs output/*.out.bin, byte for byte

python3 convert.py out2txt input/01_sample.in.bin out.bin out.txt   # human-readable output
```

On the IIT Madras Aqua cluster: `qsub job.sh`.

**Debug builds.** These macros force a single code path, for testing. The defaults are the tuned automatic modes.

| Macro | Values | Default |
|---|---|---|
| `WF_FIRE_MODE` | 0 auto, 1 worklist only, 2 full grid only, 3 alternate every step | 0 |
| `WORKLIST_MAX_FRACTION` | worklist while fewer than this fraction of N² cells burn | 0.04 |
| `WF_CREW_MODE` | 0 auto, 1 thread per crew only, 2 split search only | 0 |
| `CREW_SPLIT_MIN_BURNING` | split search from this many burning cells | 2048 |

### Test cases and tools

- **Tests 01–13** are the public tests.
- **Tests 14–16** are hand-made. They cover rules the public tests don't reach:
  - 14: a crew idling on a station refills;
  - 15: an empty crew can't put out a fire;
  - 16: station ties are decided by steps, not raw distance.

The tools in `tools/` are for local testing only:

| Tool | Purpose |
|---|---|
| `reference.cpp` | Sequential CPU reference: a direct transcription of the spec's algorithms |
| `gen.py` | Random input generator with profiles (fire only, crews only, single step, full, edge cases) |
| `check.sh` | Random differential testing: `gen.py` → reference vs `./main` → byte compare |
| `biggen.cpp` | Fast generator for large inputs (N = 8192 in seconds) |
| `bench.cu` | Per-step benchmarks of each kernel pair, used to set the thresholds |

## Results

- All 16 fixed test cases pass.
- Thousands of random differential tests against the CPU reference pass, in every fire mode and crew mode, including mode switching every step.
- `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck) reports no errors.
- Runs at the maximum scale (N = 8192, T = 1000, 1024 crews; about 1.4 GiB of GPU memory).

## Files

```
wildfire.cu        the solution
wildfire.h         interface shared with the harness (provided)
harness.cu         I/O and timing harness (provided)
run_testcases.sh   runs the fixed test cases
job.sh             PBS job script for the Aqua cluster
convert.py         converts inputs/outputs between binary and text
input/, output/    test cases (.bin, with .txt versions for reading)
tools/             reference, generators, differential tester, benchmarks
```
