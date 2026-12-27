# Implementation Plan: SA Detection NCC Matching and Color Profile Optimization

## Goal & Overview
- `analyze.sa_detect` is the second-largest remaining scanner stage (~9.9-10.4 s over 8,533 frames), after `cap.read`.
- Detailed instrumentation of `analyze.sa_detect` (9,051 ms in the measured run) showed:
  - SA number template matching: ~7,200 ms (80%)
  - SA gauge fill color profile: ~1,528 ms (17%)
  - Gauge confidence grayscale/meanStdDev: ~178 ms
  - Number ROI grayscale conversion: ~134 ms
- `matchTemplate(TM_CCOEFF_NORMED)` is expensive here because OpenCV runs a DFT-based cross-correlation, rebuilds the template DFT, and computes integral images on every call; 85,585 calls are made for 5 templates x 2 players over 8,533 frames.
- Replace the matching path for the SA number templates (fixed 76x67 template over a 92x67 ROI, result height is always 1) with a specialized normalized cross-correlation implementation that mirrors OpenCV's `TM_CCOEFF_NORMED` formula, reuses precomputed template statistics, and computes ROI window statistics once per player/frame.
- Optimize the SA fill color profile loop: eliminate the P2 flip copy and per-pixel float conversions/rounding, accumulate integer scores in row-major order, while preserving identical score values and thresholds.
- Preserve all template order, search band/fallback, thresholds, confidence, latch, and detection behavior; validate identical full output on the target video.

## Impacted Files
- `scanner-cpp/sa_gauge.h`
- `scanner-cpp/sa_gauge.cpp`
- `doc/plans/2026-12-24-sa-detect-ncc-and-profile.md` (this plan)

## Tasks

### Task 1: Specialized single-row NCC for SA number templates
- **Target Files:** `scanner-cpp/sa_gauge.h`, `scanner-cpp/sa_gauge.cpp`
- **Details:**
  - Precompute each number template's mean and normalized deviation norm with `cv::meanStdDev` during `SaGaugeDetector::initialize()` (same computation as OpenCV `common_matchTemplate` for `TM_CCOEFF_NORMED`), storing them per template level.
  - In `read_number()`, build column sums and column squared sums prefix arrays of the grayscale ROI once; derive window sum and sum-of-squares for any x offset in O(1).
  - When a template's height equals the ROI height (all SA templates are 76x67 over a 67-row ROI), compute the normalized correlation for each x offset in the requested narrow/full band:
    - Use exact integer cross-correlation dot product (`uint8 * uint8` sums fit int32) with an SSE2 row helper and scalar fallback.
    - Apply the same normalization/clamping formula as OpenCV: `num = cross - sumI * meanT`, denominator from `diff2 = max(sumI2 - sumI^2/area, 0)` and the precomputed template norm, with the same `0.5`/`FLT_EPSILON` flat-window guard and `1.125` clamp rule.
    - Select the maximum score with first-offset tie behavior, and keep the existing edge-hit fallback to a full-ROI pass.
  - Fall back to the existing `matchTemplate` path if template and ROI dimensions do not match or the ROI is not `CV_8UC1`.
  - Keep template iteration order (3..0 then CA), thresholds, `number_match_x_` update rules, and latch logic unchanged.

### Task 2: Optimize SA fill color profile
- **Target Files:** `scanner-cpp/sa_gauge.cpp`
- **Details:**
  - Remove the P2 horizontal `flip` copy: read P2 pixels from mirrored original coordinates (`w - 1 - clamped_x`), matching the flipped inner ROI pixel-for-pixel.
  - Replace float color tests with equivalent integer comparisons for P1 and P2 fill predicates.
  - Accumulate per-column integer fill scores row-major with precomputed per-row `lround(y * slope)` offsets, then divide once by the inner height to produce the same `score_prof`.
  - Keep the smoothing window order and all threshold/scanning logic in `detect_sa_fill_bgr` unchanged.

## Verification
- Build profile: `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare the entire output (excluding timings/profile summary) with the pre-change log and confirm `analyze.sa_detect` reduction.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).
- Record measurement results in this plan.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS. Full output (all gauge/round/match lines excluding timing/profile summary) is identical to the pre-change log.

### Before: internal `sa_detect` breakdown (detailed instrumentation, 9,051 ms total)

| Component | Time | Share |
|---|---:|---:|
| SA number template matching | 7,200 ms | ~80% |
| SA gauge fill color profile | 1,528 ms | ~17% |
| Gauge confidence grayscale + meanStdDev | 178 ms | ~2% |
| Number ROI grayscale conversion | 134 ms | ~1% |

### Stage comparison

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `analyze.sa_detect` total | 9,945.09 ms | 1,336.87 ms | **-8,608.22 ms (-86.6%)** |
| `analyze.sa_detect` avg/frame | 1,165.49 µs | 156.67 µs | **-1,008.82 µs** |
| `analyze.sa_detect` share of `scanner_scan` | 20.61% | 0.86% | -19.75 pp |
| `scan.analyze_battle_frame` total | 18,131.26 ms | 10,635.26 ms | -7,496.00 ms |

- The specialized single-row NCC matcher removes the per-call OpenCV DFT/integral overhead; template statistics are computed once at initialization and ROI window statistics are built once per player/frame. The fill profiler now avoids the P2 flip copy and integer/float per-pixel overhead.
- Wall time in these runs was dominated by `scan.cap.read` variance (58-171 s across runs), so the stage timing above is the relevant comparison.
- Normal Release build was rebuilt afterwards; `test_round_flow.exe` and `test_smoke.exe` on the target video both pass, and `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).
