# Implementation Plan: Reduce SA Number Template Matching

## Goal & Overview
- Attack the second-largest cost in `analyze_battle_frame`: `sa_detect` (17.6 s in the current profile, 12.45% of `scanner_scan`).
- Internal instrumentation showed SA number template matching alone consumed ~10.9 s (85,330 `matchTemplate` calls, 5 templates × 2 players × 8,533 frames).
- The SA number is rendered at a virtually fixed horizontal offset in the padded ROI: 14,372 of 14,374 detected matches landed at the same x offset, with the remaining 2 within ±2 px.
- Narrow the horizontal search window adaptively around the last successful offset (radius 2 px) with a full-ROI fallback on boundary peaks; convert only the small ROIs to gray instead of the full 1920×1080 frame.
- Preserve matching results exactly on the target video.

## Impacted Files
- `scanner-cpp/sa_gauge.cpp`
- `scanner-cpp/sa_gauge.h`
- `doc/plans/2026-12-24-sa-number-template-matching.md` (this plan)

## Tasks

### Task 1: Adaptive narrow horizontal search in `read_number`
- **Target Files:** `scanner-cpp/sa_gauge.cpp`, `scanner-cpp/sa_gauge.h`
- **Details:**
  - Add `number_match_x_[2]` per player to remember the last successful full-ROI horizontal offset (initialized/reset to -1).
  - On the first call for a player (or after reset), run a full-ROI match to establish the offset.
  - On later calls, crop the ROI column range to `center ± 2 px` around the last offset, run `matchTemplate` on that narrow band, and map the result location back to full-ROI coordinates.
  - If the winning match lands on a band edge (outside the full-ROI boundary), rerun the full ROI to guarantee the same result.
  - Keep all template ordering, thresholds, and confidence/latch logic unchanged.

### Task 2: Convert only SA ROIs to grayscale
- **Target Files:** `scanner-cpp/sa_gauge.cpp`
- **Details:**
  - Remove the full-frame `cvtColor(bgr, gray, COLOR_BGR2GRAY)` in `SaGaugeDetector::detect`.
  - Convert only the P1/P2 SA bar ROIs for confidence estimation and the P1/P2 number ROIs for template matching. Per-pixel grayscale values are identical to the previous full-frame conversion.

## Verification
- Build profile: `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare `analyze.sa_detect` and ensure the entire test output is identical to the pre-change log (excluding timings/profile summary).
- Build normal Release afterwards; run `test_round_flow.exe`; confirm `build\Release\st6_scanner.dll` and `src-tauri\st6_scanner.dll` SHA256 match.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS, output identical to the pre-change run (all gauge/log lines excluding timing).

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `analyze.sa_detect` total | 17,605.44 ms | 11,855.56 ms | **-5,749.88 ms (-32.7%)** |
| `analyze.sa_detect` avg/frame | 2,063.22 µs | 1,389.38 µs | -673.84 µs |
| `sa_detect` share of `scanner_scan` | 12.45% | 7.22% | -5.23 pp |
| SA number `matchTemplate` positions | 17 per template (full padded ROI) | 5 per template (±2 px band) | ~3.4x narrower |

- Wall-clock total on the first post-change run was 148.92 s vs 154.89 s before (-3.9%), with `scanner_scan` 135.21 s vs 141.36 s.
- A second verification run showed 178.01 s total, but nearly all of the increase came from `scan.cap.read` variance (76.1 s → 101.1 s); `analyze.sa_detect` was stable at 11.86 s.
- Remaining `sa_detect` cost is mostly filled-bar color profile and the reduced template matching; `cap.read` remains the dominant overall cost (~54-62%).

## Done Criteria
- SA number template matching searches a narrow band around the learned offset and falls back to full ROI on edge peaks.
- Full-frame grayscale conversion in `SaGaugeDetector::detect` is removed.
- Profile run produces identical gauge/round/match output and reduces `analyze.sa_detect`.
- Normal Release build succeeds and `src-tauri/st6_scanner.dll` is the normal version.
