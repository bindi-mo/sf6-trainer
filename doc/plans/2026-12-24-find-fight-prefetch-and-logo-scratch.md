# Implementation Plan: Find-Fight Prefetch and Logo Detector Scratch Reuse

## Goal & Overview
- `open.find_fight_frame` currently takes ~13.6 s in the profile, reading every startup frame synchronously through `VideoReader::read()` while running round-start/fight logo detection on the main thread.
- The main scan loop already benefits from `VideoReader` prefetch (3-slot decode-ahead worker), which overlaps frame decoding with processing and keeps frame order exact. `find_fight_frame()` and the following calibration loop still use synchronous reads.
- Logo detectors also allocate large ROI/result `cv::Mat` buffers on every call (`detect_round_start_logo()` is called ~697 times during startup, `detect_fight_logo()` ~85 times).
- Optimize while preserving exact frame order, scores, thresholds, and output:
  - Start prefetching before the find-fight detection loop and keep the prefetch pipeline active across find-fight, calibration, and the main scan until scan completion.
  - Make `VideoReader::start_prefetch()` idempotent so an already-running prefetch pipeline is not reset (which would drop buffered decoded frames).
  - Scope prefetch management over the entire `scanner_scan()` call so all exit paths stop the worker cleanly, and remove the later duplicate scope.
  - Reuse per-detector scratch Mats for logo ROI grayscale/half-resize/result buffers in round-start, fight, fight-fast, match-end, and round-end detectors; OpenCV reuses the same allocation when size/type are unchanged, and all image/match processing remains identical.

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-find-fight-prefetch-and-logo-scratch.md` (this plan)

## Tasks

### Task 1: Idempotent prefetch start and persistent pipeline
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - In `VideoReader::start_prefetch()`, return immediately if `prefetch_enabled_` is already true, preserving ready slots and decoder position. Fresh starts keep the existing slot reset behavior.
  - Call `impl->cap.start_prefetch()` in `find_fight_frame()` before the frame detection loop so the worker decodes startup frames ahead of logo detection.
  - Leave prefetch running after `find_fight_frame()` returns so the trailing intro reads, calibration loop, and main scan consume frames in order from the same pipeline without discarding buffered frames.
  - Move the `PrefetchScope` RAII guard to cover the calibration + main loop portion of `scanner_scan()` (or earlier where appropriate) and remove the inner scope; its destructor stops prefetch on all exits. Ensure a second `scanner_scan()` call can restart prefetch normally after a stop.

### Task 2: Reuse logo detector scratch buffers
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add `mutable` scratch Mats to `ScannerImpl`:
    - `detect_round_start_logo`: full-gray ROI, half ROI, and one result Mat per target (`Round`, `FinalRound`).
    - `detect_fight_logo`: full-gray ROI and result Mat; adjust `match_round_log_template()` to accept a result scratch Mat.
    - `detect_fight_logo_fast`: gray ROI, half ROI, result Mat.
    - `detect_match_end_logo`: gray ROI, half ROI, result Mat.
    - `detect_round_end_logo`: per-target full-gray and half-gray Mats.
  - Use these Mats as `cvtColor`, `resize`, and `matchTemplate` output buffers while keeping every input, ROI, template, threshold, and loop order unchanged.

### Task 3: Cached DFT template matching for round-start logo search
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add a `CachedDftTemplate` helper that mirrors OpenCV `crossCorr()` DFT sizing and restores the single-tile precondition; each half-resolution Round/FinalRound template spectrum is computed once.
  - In `detect_round_start_logo()`, when both templates support the single-tile cached path and share the same DFT size:
    - Compute the half ROI complex DFT once per call and reuse it for both templates.
    - Compute the ROI integral and squared-integral images once per call.
    - Score each template with `mulSpectrums` (conjugate template) + inverse real DFT, applying the same `TM_CCOEFF_NORMED` normalization, flat-window guard, and `1.125` clamp as OpenCV's `common_matchTemplate()`.
    - Keep the original per-template `matchTemplate` fallback for any non-single-tile or incompatible-size case, and preserve target order/threshold/result-selection logic.

## Verification
- Build profile (`RelWithDebInfo`, `/DSCANNER_PROFILE`): `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare full runtime output excluding profile/timing lines with the pre-change log (`st6_profile_drive_opt.log`) and confirm `IDENTICAL` (including FIGHT confidence and all round/match events).
- Record `open.find_fight_frame` and logo stage timings below.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).
- Record measurement results in this plan.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS.
- Runtime output comparison against `st6_profile_drive_opt.log`: **IDENTICAL** excluding per-block timing suffixes and `[Profile]` summary lines, including the FIGHT logo confidence, round start/end frames, and all gauge/telemetry values.

### Stage comparison

| Metric | Pre-change (`drive_opt`) | Prefetch+scratch (`findfight_opt`) | + cached DFT (`findfight_dft`) | Change vs pre-change |
|---|---:|---:|---:|---:|
| `open.find_fight_frame` | 13,613.89 ms | 5,842.32 ms | **4,744.80 ms** | **-8,869.09 ms (-65.1%)** |
| `scan.detect_round_start_logo` (47 calls) | 296.25 ms | 290.70 ms | **191.45 ms** | **-104.80 ms (-35.4%)** |
| `scan.detect_round_start_logo` avg | 6,303.28 µs | 6,185.01 µs | **4,073.46 µs** | **-2,229.82 µs (-35.4%)** |
| `scan.detect_fight_logo_fast` | 422.94 ms | 427.91 ms | 407.16 ms | -15.78 ms |
| `scan.detect_match_end_logo` | 634.22 ms | 596.53 ms | 599.25 ms | -34.97 ms |
| `scan.detect_round_end_logo` | 400.66 ms | 337.08 ms | 355.36 ms | -45.30 ms |

- Decode throughput also recovered during the later runs (`scan.cap.read` 141.4 s in `drive_opt`, 37.5 s in `findfight_opt`, 37.0 s in `findfight_dft`), so wall-time differences include environment variance. The direct same-environment effect of the cached DFT path is visible between `findfight_opt` and `findfight_dft`: `open.find_fight_frame` 5,842.32 -> 4,744.80 ms (-18.8%), and `detect_round_start_logo` avg 6,185.01 -> 4,073.46 µs (-34.1%).
- Normal Release build was rebuilt afterwards. `test_round_flow.exe` passed, `test_smoke.exe` scanned the target video (8533 frames) and passed, and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256 `483F4575013EE5E496154A9E588086CF979B332753C82806A2625272ACE40DEB`).
