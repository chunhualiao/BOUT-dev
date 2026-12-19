# Correct inverse bit reversal and region counting in shifted-metric CUDA slices

**Fork review copy**   |   [Two-file diff](https://github.com/chunhualiao/BOUT-dev/compare/c6a4225ae317947e689d957c511cd87073f148ae...cb023c1e326cd180d0115bb2e42a1520c32390f6)   |   [Regression tests](https://github.com/chunhualiao/BOUT-dev/blob/cb023c1e326cd180d0115bb2e42a1520c32390f6/tests/unit/mesh/parallel/test_shiftedmetric.cxx#L473-L533)

| Proposed base | Proposed head |
| --- | --- |
| `boutproject/BOUT-dev:next` at `c6a4225ae` | `chunhualiao/BOUT-dev:fix/shiftedmetric-cuda-fft-next` at `cb023c1e3` |

The text below is a proposal for review. No pull request has been opened. This preview file is separate from the proposed changes.

---

### Purpose

A zero shift should preserve every sample. At `LocalNz = 16`, a third-mode cosine instead loses its odd samples on the cooperative CUDA path. At sample 1, the expected 0.382683 becomes approximately zero. The inverse FFT skips the swap between slots 11 and 13 because neither is in the lower half of the row.

Testing a second mesh in the same process also exposed an exception. The first invocation cached its region count in a function-static variable and rejected later meshes with a different count.

### Breaking changes and changes to results

No API, ABI, input or workflow changes are required. CUDA runs using shifted parallel slices can produce different values at supported lengths from 16 through 512. The previous permutation misplaced some frequency bins. The size of the effect on a full simulation has not been measured.

### Change Summary

- Visit every index during inverse bit reversal. Since reversing twice restores the original index, each pair is disjoint. Only its smaller member passes `i < rev_i` and accesses the two slots. No extra shared buffer or barrier is needed.
- Read the current region’s block count on each call. Keep the existing check for uniform batch sizes within a mesh.
- Exercise the cooperative kernel under `BOUT_HAS_CUDA` even when FFTW is disabled. Keep the FFTW-dependent tests under their existing guard.

### Validation

With a CUDA build configured for tests, run from the repository root.

```sh
cmake --build build --target serial_tests
./build/tests/unit/serial_tests --gtest_filter='ShiftedMetricCuda*.*'
```

- `ZeroShiftPreservesThirdMode` checks both neighbors on 16-point rows. Bin 13 must move to slot 11.
- `FractionalShiftsSampleNeighborPlanes` compares both directions against analytic sine and cosine values on nine 64-point rows. This exercises two warps per row and a partially filled final block. Running both tests in one process exercises the mesh change.

### Acceptance evidence

| Code tested with the new tests | 16-point test alone | 64-point test alone | Both in one process |
| --- | --- | --- | --- |
| Upstream `c6a4225ae` | Wrong values | Wrong values | Wrong values and stale region count |
| Inverse loop change `e57126455` | Pass | Pass | Stale region count |
| Complete patch `cb023c1e3` | Pass | Pass | Pass |

The comparison used the same test source with each revision’s `shiftedmetric.cxx`. On an RTX 3060 Laptop GPU, separate NVCC 12.9 builds with NetCDF enabled passed both focused tests in ten shuffled runs each with FFTW on and off. Both test orders ran in each configuration. RAJA and Umpire were disabled. The full CUDA `serial_tests` executable with FFTW enabled passed both regressions by name. The complete serial suite reported 2,036 passes, four existing skips and zero failures.

An independent double-precision GPU sweep covered lengths 16, 32, 64, 128, 256 and 512, with shifts of 0, +0.375 and −1.25 cells. Each case checked a full sine or cosine row against analytic values. Fractional cases excluded the Nyquist mode. At an absolute tolerance of `1e-12`, the upstream kernel failed 1,260 of 3,012 cases. The patched kernel passed all 3,012 with maximum absolute error `2.76e-13`.

NVIDIA Compute Sanitizer reported zero errors or race hazards in memcheck, racecheck and synccheck on both the two focused tests and the separate sweep.

### AI Assistance

OpenAI Codex helped diagnose the permutation and mesh-count defects, implement the changes, write the tests and prepare this description. The checks used direct analytic expectations, comparisons with the unmodified base and NVIDIA GPU tools.

### Documentation

The source comments and regression tests explain the skipped pair and test dimensions. The public interface and configuration are unchanged.

### Review Notes

The patch touches only `src/mesh/parallel/shiftedmetric.cxx` and `tests/unit/mesh/parallel/test_shiftedmetric.cxx`. The butterfly loops still have N/2 operations per stage. The changed loop enumerates candidate indices for a permutation, which requires checking all N positions.

### Remaining work

The fork’s [Python package workflow](https://github.com/chunhualiao/BOUT-dev/actions/runs/50520428867) passed. The [feature workflow](https://github.com/chunhualiao/BOUT-dev/actions/runs/50520428868/job/155884359547) and the [unchanged base workflow](https://github.com/chunhualiao/BOUT-dev/actions/runs/50520390816/job/155884234497) both hit the same error in `test-fci-boundary` grid generation. Zoidberg assigns `prog[0]` to a scalar NetCDF variable, which netCDF4 1.7.6 rejects. Resolve the dependency problem separately and rerun CI.

For a future upstream run, please confirm that both test names appear in the log for the submitted revision. The [Lassen job script](https://github.com/boutproject/BOUT-dev/blob/c6a4225ae317947e689d957c511cd87073f148ae/tests/gitlab/ci-tests.sh#L4-L88) runs two examples and does not invoke `serial_tests`.
