# Implementation Plan: HP Gauge Detection Profile and Border-Run Optimization

## Goal & Overview
- `analyze.hp_detect` is the largest remaining algorithm stage in the scanner profile (~6.15 s over 8,533 frames, ~0.72 ms/frame).
- Current per-frame work in `hp_gauge.cpp` includes:
  - Two full-gauge BGR-to-gray conversions for `gauge_frame_border_run()`, plus a second BGR-to-gray conversion for each inner gauge ROI inside `process_roi`.
  - A P2 horizontal `cv::flip` copy of the inner BGR ROI.
  - Column-major profile loops that access strided rows with `cv::Mat::at` and per-pixel float conversions/arithmetic.
  - A per-column `std::nth_element` over the 18 interior rows inside `gauge_frame_border_run()`.
- Optimize without changing detection behavior:
  - Convert each full gauge ROI to grayscale once and reuse the inner-row view.
  - Process P2 directly from mirrored column coordinates instead of flipping the BGR ROI.
  - Compute both the sheared luminance/std profile and the HP fill-color profile in one row-major pass with precomputed per-row shifts and exact integer color predicates.
  - Replace `gauge_frame_border_run()`'s per-column median selection with an exact equivalent count test against the contrast threshold.
  - Reuse detector-owned scratch buffers to avoid per-frame heap allocations.
- Preserve exact thresholds, formulas, tie/order behavior, and frame output; validate identical full scanner output on the target video.

## Impacted Files
- `scanner-cpp/hp_gauge.h`
- `scanner-cpp/hp_gauge.cpp`
- `doc/plans/2026-12-24-hp-detect-profile-and-border-run.md` (this plan)

## Tasks

### Task 1: Reuse one grayscale conversion and remove P2 BGR flip
- **Target Files:** `scanner-cpp/hp_gauge.cpp`
- **Details:**
  - Convert the full P1/P2 gauge BGR ROIs to grayscale once in `HpGaugeDetector::detect()`.
  - Derive the inner ROI grayscale views via `rowRange(border_pad_y, border_pad_y + inner_h)` instead of converting the inner BGR ROIs again (grayscale conversion is pixel-wise, so results are identical).
  - Pass a `mirrored` flag for P2 into `process_roi()` and sample the original inner gray/BGR rows at `w - 1 - (x + shift)` instead of calling `cv::flip` on the inner BGR ROI. This is pixel-for-pixel equivalent to the previous flipped-ROI processing.

### Task 2: Fuse and vectorize-friendly row-major HP profile computation
- **Target Files:** `scanner-cpp/hp_gauge.cpp`
- **Details:**
  - Add an equivalent integer predicate for `is_current_hp_fill_pixel()` (all inputs are 8-bit integers exactly representable as float; comparisons and differences are equivalent).
  - Compute `lum`, `lum_std`, and `fill_frac` together in a row-major pass over the inner ROI:
    - Precompute `shift = static_cast<int>(y * slope + 0.5f)` per row exactly as before.
    - Iterate rows with contiguous `const uchar*` row pointers.
    - Accumulate per-column `sum`, `sum_sq` (float) and fill count (int) in the same per-column y-order as before, then finalize with the same divisions, variance formula, and `sqrt(max(0, var))`.
  - Keep the existing standalone `compute_sheared_profile()` used during one-time calibration unchanged.

### Task 3: Exact border-run threshold equivalent and scratch reuse
- **Target Files:** `scanner-cpp/hp_gauge.h`, `scanner-cpp/hp_gauge.cpp`
- **Details:**
  - In `gauge_frame_border_run()`:
    - Compute per-column top/bottom maxima with row-major loops.
    - Replace median extraction with an exact equivalent: `baseline <= min(top_peak, bottom_peak) - 28` iff at least `interior_count / 2 + 1` interior pixels are `<=` that threshold. Count interior pixels with early exit once the required count is reached.
  - Add reusable scratch vectors to `HpGaugeDetector` for profiles, border peaks, and temporary accumulators so repeated frames do not reallocate working buffers.
  - Keep all `process_roi()` decisions, thresholds, calibration logic, fallback values, and outputs unchanged.

## Verification
- Build profile (`RelWithDebInfo`, `/DSCANNER_PROFILE`): `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare full output excluding timing lines/profile summary with the pre-change log (`IDENTICAL`) and record `analyze.hp_detect` and related stage timings below.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).
- Record measurement results in this plan.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS.
- Runtime output comparison against the pre-change profile log (`st6_profile_sa_opt2.log`): identical after excluding timing/profile lines and the pre-existing startup-log refactor lines from repository commit `74318f4` (not part of this change).

### Stage comparison

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `analyze.hp_detect` total | 6,151.72 ms | 3,506.68 ms | **-2,645.04 ms (-43.0%)** |
| `analyze.hp_detect` avg/frame | 720.93 µs | 410.96 µs | **-309.97 µs** |
| `analyze.hp_detect` share of `scanner_scan` | 3.94% | 2.24% | -1.70 pp |
| `scan.analyze_battle_frame` total | 10,635.26 ms | 8,982.49 ms | -1,652.77 ms |

- The per-frame path now performs one BGR-to-gray conversion per full gauge ROI (inner gray views reuse it), removes the P2 BGR `flip` copy via mirrored column sampling, computes luminance/std and fill-color profiles together in a row-major pass with integer color tests and reusable scratch buffers, and replaces the per-column `nth_element` border test with an exact equivalent threshold count with early exit.
- Other stages in the after run showed run-to-run CPU variance (for example `analyze.drive_detect` 3,124.52 -> 3,709.52 ms and `analyze.sa_detect` 1,336.87 -> 1,742.90 ms), and wall time remained dominated by `scan.cap.read` (130.8 s -> 130.3 s), so the `analyze.hp_detect` stage comparison is the relevant measurement.
- Normal Release build was rebuilt afterwards. `test_round_flow.exe` passed, `test_smoke.exe` scanned the target video (8533 frames) and passed, and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256 `C01C2520BCB9B9EF67C70F91876E7915EF9AD85DE62358BC6ABC4156A6A8F53F`).
