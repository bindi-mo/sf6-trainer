# Implementation Plan: Early-Exit Band Scan for Black Frame Detection

## Goal & Overview
- `scan.skip_black_frame` costs ~8.1 s (~0.85 ms/frame) and is the largest remaining non-detection stage after `cap.read` prefetching.
- Current implementation converts the entire 1920x1082 frame to grayscale and runs `minMaxLoc`, even though a frame is non-black as soon as any grayscale value is >= 10.
- Scan the frame in horizontal bands (128 rows) from the top. Convert each band to grayscale, check its max value, and return `false` (not black) immediately when a band contains a bright pixel. Return `true` only after every band is checked.
- The decision rule is exactly the same as before (`max(gray) < 10` => black): same `cvtColor(BGR2GRAY)` formula, same threshold, and all bands cover the full frame. Gameplay frames contain bright HUD pixels in the first band, so most frames convert only ~12% of the image.
- Reuse a scratch grayscale Mat across frames to avoid per-frame full-frame allocations where possible.

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-skip-black-frame-band-scan.md` (this plan)

## Tasks

### Task 1: Early-exit band scan in `skip_black_frame`
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add a `mutable Mat black_check_band` scratch buffer to `ScannerImpl`.
  - Process the frame in 128-row bands from top to bottom with `frame.rowRange(...)`, `cvtColor(band, black_check_band, COLOR_BGR2GRAY)`, and `minMaxLoc` per band.
  - Return `false` as soon as `max_val >= 10.0`; return `true` only if all bands have `max_val < 10.0`.
  - Keep the threshold and grayscale conversion identical to the original implementation.

## Verification
- Build profile and run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`.
- Confirm the full output (gauge/round/match lines excluding timing/profile summary) is identical to the pre-change log.
- Compare `scan.skip_black_frame`, `scanner_scan`, and wall time before/after; document results here.
- Rebuild normal Release, run `test_round_flow.exe` and `test_smoke.exe`, and confirm `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS. Full output (all gauge/round/match lines excluding timing/profile summary) is identical to the pre-change log.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Wall clock (total) | 64.07 s | 58.17 s | **-5.90 s (-9.2%)** |
| `scanner_scan` total | 52,113.12 ms | 48,258.31 ms | **-3,854.81 ms (-7.4%)** |
| `scan.skip_black_frame` | 8,138.97 ms (9,545 calls, 852.69 µs/call) | 677.67 ms (9,545 calls, 71.00 µs/call) | **-7,461.30 ms (-91.7%)** |
| `scan.cap.read` | 16,848.45 ms | 20,851.66 ms | +4,003.21 ms (run-to-run/wait variance) |
| `scan.analyze_battle_frame` | 18,255.11 ms | 18,131.26 ms | -123.85 ms |
| `open.find_fight_frame` | 11,625.37 ms | 9,605.96 ms | -2,019.41 ms |

- Most gameplay frames exit in the first 128-row band; the black-frame decision is unchanged because every band is checked when no bright pixel is found.
- Normal Release build was rebuilt afterwards; `test_round_flow.exe` and `test_smoke.exe` on the target video both pass, and `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).
