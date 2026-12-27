# Implementation Plan: Round Logo Half-Resolution Cache and End-Logo Direct NCC

## Goal & Overview
- Logo detection is the largest remaining non-video-decode stage in the scanner profile:
  - `scan.detect_round_end_logo`: ~6.6 s over 2,122 calls (~3.1 ms/call)
  - `scan.detect_match_end_logo`: ~0.90 s over 674 calls
  - `scan.detect_fight_logo_fast`: ~0.57 s over 164 calls
  - `scan.detect_round_start_logo`: ~0.38 s over 47 calls in the main scan, plus calls during `open.find_fight_frame`
- Common inefficiencies in `scanner.cpp` logo detection:
  - Half-resolution templates are recreated with `resize(..., 0.5, 0.5, INTER_AREA)` on every call; only `win.png` is currently cached.
  - `detect_round_end_logo()` resizes a ROI the same size as the template to half resolution and runs OpenCV DFT-based `matchTemplate` with `TM_CCOEFF_NORMED`, whose result is always a single 1x1 score.
- Optimize while preserving exact detection behavior:
  - Cache all 0.5x grayscale logo templates at load time (exact same `INTER_AREA` resize).
  - Precompute half-template mean/norm statistics for same-size NCC scoring.
  - For `detect_round_end_logo()`, replace single-score `matchTemplate` with a direct normalized cross-correlation using the same formula as OpenCV `TM_CCOEFF_NORMED`, with row-wise SSE2 dot/sum/square accumulation and scalar fallback.
  - Keep target order (KO then TimeOver), thresholds, bounds checks, ROI geometry, grayscale/resize pipeline, and all multi-position `matchTemplate` calls unchanged so existing scores/log output remain identical.

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-round-logo-half-cache-and-end-ncc.md` (this plan)

## Tasks

### Task 1: Cache all half-resolution templates and NCC statistics at load
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add per-logo half-template storage (`std::array<Mat, kRoundLogoCount> round_logos_half`) and precomputed stats (`mean`, `norm`, `flat`) to `ScannerImpl`, replacing the win-only `match_end_half_template` member.
  - In `load_round_logos()`, resize every loaded template once with the same `resize(tmpl, half, Size(), 0.5, 0.5, INTER_AREA)` call used previously.
  - Compute template mean and normalized deviation norm from each half template once with `meanStdDev` using the same formula as the SA number template matcher.

### Task 2: Reuse cached half templates in all half-resolution logo detectors
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - `detect_fight_logo_fast()`: use the cached half Fight template instead of resizing `fight_tmpl` on every call.
  - `detect_round_start_logo()`: use cached half Round/FinalRound templates instead of per-call resizes; keep target order and both `matchTemplate` calls unchanged.
  - `detect_match_end_logo()`: use the cached half Win template instead of `match_end_half_template`; keep ROI/margin and `matchTemplate` unchanged.
  - Keep full-resolution `detect_fight_logo()` behavior untouched because its score is printed in runtime output.

### Task 3: Direct same-size NCC for `detect_round_end_logo()`
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add a same-size normalized cross-correlation helper that returns the exact OpenCV `TM_CCOEFF_NORMED`-equivalent scalar:
    - Accumulate `sum(I)`, `sum(I^2)`, and `sum(T*I)` row-wise (`int64` totals; each row uses an SSE2 `uint8` dot/sum/square helper with scalar fallback).
    - Use precomputed template `mean` and normalized `norm`; compute `num = cross - sumI * meanT`, `diff2 = max(sumI2 - sumI^2/area, 0)`, and apply OpenCV's flat-window guard and `1.125` clamp behavior.
  - In `detect_round_end_logo()`, keep the same target order, bounds checks, full-ROI `cvtColor`, and half `resize`; score the equal-size half ROI/template directly instead of calling `matchTemplate`. Keep the existing `matchTemplate` fallback if half ROI and template dimensions differ.
  - Preserve the `0.45` threshold and early return order.

## Verification
- Build profile (`RelWithDebInfo`, `/DSCANNER_PROFILE`): `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare full runtime output excluding profile/timing lines with the pre-change log (`sf6_profile_hp_opt.log`) and confirm identical round/logo/match events.
- Record `detect_round_end_logo`, `detect_fight_logo_fast`, `detect_match_end_logo`, `detect_round_start_logo`, `open.find_fight_frame`, and total stage timings below.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).
- Record measurement results in this plan.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS.
- Runtime output comparison against `sf6_profile_hp_opt.log`: **IDENTICAL** excluding per-block timing suffixes and `[Profile]` summary lines (round/logo/match events and all gauge/telemetry output match).

### Stage comparison

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `scan.detect_round_end_logo` | 6,624.76 ms | 429.25 ms | **-6,195.51 ms (-93.5%)** |
| `scan.detect_round_end_logo` avg/call | 3,121.94 µs | 202.29 µs | **-2,919.65 µs (-93.5%)** |
| `scan.detect_fight_logo_fast` | 570.03 ms | 416.83 ms | -153.20 ms (-26.9%) |
| `scan.detect_match_end_logo` | 903.85 ms | 639.29 ms | -264.56 ms (-29.3%) |
| `scan.detect_round_start_logo` | 375.53 ms | 275.30 ms | -100.23 ms (-26.7%) |
| Total of four logo stages | 8,474.17 ms | 1,760.67 ms | **-6,713.50 ms (-79.2%)** |
| `open.find_fight_frame` | 18,254.78 ms | 13,831.35 ms | -4,423.43 ms (includes read variance) |

- `detect_round_end_logo()` now uses cached half templates and a direct same-size NCC score instead of DFT-based `matchTemplate`; all other half-resolution logo detectors reuse templates cached at load.
- Wall time and `open.find_fight_frame` include MSMF decode/read variance (`scan.cap.read` 130,340.86 -> 139,025.67 ms between these runs), so the per-stage logo measurements above are the relevant comparison.
- Normal Release build was rebuilt afterwards. `test_round_flow.exe` passed, `test_smoke.exe` scanned the target video (8533 frames) and passed, and `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256 `52999185311A3F2888F72FED79468A602560E308D28AD3B2A86AF290B6DB9927`).
