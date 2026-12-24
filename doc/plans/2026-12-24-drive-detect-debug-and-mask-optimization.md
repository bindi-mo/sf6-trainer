# Implementation Plan: Drive Gauge Detection Mask and Debug-Only Work Optimization

## Goal & Overview
- `analyze.drive_detect` is the next largest remaining algorithm stage (~2.8-3.7 s over 8,533 frames, two player gains per frame).
- Current per-frame work in `drive_gauge.cpp` includes:
  - Debug-only diagnostics executed unconditionally in normal builds: per-column recovery continuity scan (`recov_contig_ratio`), full-image `cv::Laplacian` + `meanStdDev` (`edge_std`), and `border_lost`.
  - A P2 full-color ROI `cv::flip` copy before grayscale conversion.
  - Rebuilding the recovery parallelogram mask with `fillPoly` every frame.
  - Repeated `compute_masked_ratio()` calls that allocate threshold/bitwise result Mats and scan full ROIs; six block masks, border mask, top border mask, center bar, and recovery bar are all evaluated this way.
- Optimize without changing detection behavior:
  - Compile out debug-only diagnostics unless `SCANNER_DEBUG` is defined.
  - Remove the P2 BGR flip: convert the original ROI to gray and flip only the single-channel gray image for P2; compute `detect_empty_roi` directly on the original ROI (pixel count and horizontal span are mirror-invariant).
  - Precompute nonzero pixel-offset lists and denominators for static masks once at initialization, and count lit pixels with direct threshold loops instead of allocating temporary Mats.
  - Cache the recovery parallelogram mask and its mask-pixel count per detector/size, and compute the recovery bar ratio directly from the gray ROI and cached mask.
  - Reuse gray working buffers per detector to reduce per-frame Mat allocations.
- Preserve all thresholds, formulas, mask geometry, state-machine logic, and output values; verify full output equality.

## Impacted Files
- `scanner-cpp/drive_gauge.cpp`
- `doc/plans/2026-12-24-drive-detect-debug-and-mask-optimization.md` (this plan)

## Tasks

### Task 1: Guard debug-only diagnostics
- **Target Files:** `scanner-cpp/drive_gauge.cpp`
- **Details:**
  - Move `recov_contig_ratio` computation, `cv::Laplacian` + `meanStdDev` (`edge_std`), and `border_lost` under `#ifdef SCANNER_DEBUG`.
  - Keep debug output values identical when `SCANNER_DEBUG` is enabled by computing continuity from the cached mask and gray ROI inside the debug block.

### Task 2: Remove P2 BGR flip and reuse gray buffers
- **Target Files:** `scanner-cpp/drive_gauge.cpp`
- **Details:**
  - Convert `roi_bgr` to gray first, then flip only the single-channel gray image for P2 before `GaussianBlur` (equivalent to the previous flip-then-convert order pixel-for-pixel).
  - Reuse detector-owned gray and flipped-gray Mats to reduce allocations.
  - Run `detect_empty_roi()` on the original BGR ROI; yellow pixel count and `span_x_norm` are unchanged because horizontal mirroring preserves both count and width span.
  - Preserve debug image construction under `SCANNER_DEBUG`.

### Task 3: Precompute static mask pixel lists and fuse masked counts
- **Target Files:** `scanner-cpp/drive_gauge.cpp`
- **Details:**
  - Extend `GaugeMaskSet` with precomputed nonzero flat pixel-offset lists for the border mask, top border mask, and all six block inner masks, plus the top border denominator.
  - Replace `compute_masked_ratio()` threshold + `bitwise_and` + `countNonZero` with direct loops over the pixel-offset lists (`gray[idx] > threshold`) using the same denominators.
  - Compute `center_bar_ratio` directly over the center ROI gray pixels (`> 100`), removing the temporary threshold Mat.
  - Cache the recovery parallelogram mask (built with the same `fillPoly` points) and its nonzero pixel count per detector recovery-ROI size; compute `recovery_bar_ratio` directly over gray pixels in `[80, 180]` masked by the cached mask.
- Preserve mask ordering/indexing, thresholds (`> 95`, `> 70`, `> 100`, inclusive `[80, 180]`), clamping, and all ratios exactly.

## Verification
- Build profile (`RelWithDebInfo`, `/DSCANNER_PROFILE`): `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare full runtime output excluding profile/timing lines with the pre-change log (`st6_profile_logo_opt.log`) and confirm `IDENTICAL`.
- Record `analyze.drive_detect` stage timing and share below.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).
- Record measurement results in this plan.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS.
- Runtime output comparison against `st6_profile_logo_opt.log`: **IDENTICAL** excluding per-block timing suffixes and `[Profile]` summary lines.

### Stage comparison

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `analyze.drive_detect` total | 2,808.99 ms | 1,003.69 ms | **-1,805.30 ms (-64.3%)** |
| `analyze.drive_detect` avg/frame | 329.19 µs | 117.62 µs | **-211.57 µs** |
| `analyze.drive_detect` share of `scanner_scan` | 1.80% | 0.64% | -1.16 pp |
| `scan.analyze_battle_frame` total | 7,107.13 ms | 5,147.25 ms | -1,959.88 ms |

- The per-frame path now skips debug-only continuity/Laplacian diagnostics unless `SCANNER_DEBUG` is defined, converts BGR to gray before a single-channel P2 flip, uses precomputed mask pixel-offset lists and direct threshold loops, caches the recovery parallelogram mask, and reuses gray working buffers per detector.
- Wall time remained dominated by `scan.cap.read` variance (139,025.67 -> 141,386.92 ms across these runs), so the `analyze.drive_detect` stage comparison is the relevant measurement.
- Normal Release build was rebuilt afterwards. `test_round_flow.exe` passed, `test_smoke.exe` scanned the target video (8533 frames) and passed, and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256 `D2FDA686644743962ABEC1FB3C71AD2F7F48749FD3EEEBCA3AA88A645427415C`).
