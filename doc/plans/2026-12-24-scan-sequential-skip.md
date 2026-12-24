# Implementation Plan: Replace Forward Seeks with Sequential Read-and-Discard

## Goal & Overview
- Remove the dominant `cap.set` (seek) cost measured in `scanner_scan` (40.55%, ~30 s per call, 3 calls).
- The PostRound skip of `min(ko_to_wins_delay_frames, ko_to_round_logo_delay_frames)` frames (150) is currently performed with `cap.set(CAP_PROP_POS_FRAMES, target)`. Replace it with sequential `cap.read` and discard, which costs roughly 150 × 8 ms ≈ 1.2 s per skip.
- Apply the same change to the forward skip from FIGHT detection to the round start frame (`fight_intro_frames`, 84) in `find_fight_frame`.
- Keep behavior identical: only seek-equivalent frame positions change, detection logic and thresholds are untouched.

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-scan-sequential-skip.md` (this plan)

## Tasks

### Task 1: Replace PostRound seek with read-and-discard
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Replace `pending_seek` with a `discard_until` frame index.
  - At the top of the scan loop, when `frame_idx < discard_until`, read and discard the frame (counting it in profiling), then continue without analysis or callbacks.
  - Clear `discard_until` when `frame_idx == discard_until`; the normal path then reads the target frame exactly as before.
  - Keep the existing skip calculation and target bounds check.
  - Add a `ScanDiscard` profiling stage so discard cost is visible separately from `cap.set`.

### Task 2: Replace final forward seek in `find_fight_frame`
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - After the FIGHT logo is detected at `detected_fight_frame`, the capture is positioned at `detected_fight_frame + 1`.
  - Sequentially read through `actual_start_frame` (`detected_fight_frame + max(0, fight_intro_frames)`) instead of `cap.set`, leaving `frame` holding the actual round start frame.
  - Remove the redundant initial `cap.set(CAP_PROP_POS_FRAMES, 0)` in `find_fight_frame` since `open_video` already resets the capture to frame 0 after the probe read.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (11211 frames, MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS (identical round/frame/HP results)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Wall clock (total) | 240.68 s | 154.89 s | **-85.79 s (-35.6%)** |
| `scanner_scan` total | 224.39 s | 141.36 s | **-83.03 s (-37.0%)** |
| `open.find_fight_frame` | 15.73 s | 13.13 s | -2.60 s (-16.5%) |
| `scan.cap.set` (seek) | 90.99 s (3 calls) | 0.00 s (0 calls) | **-90.99 s** |
| `scan.discard` (skip) | — | 2.85 s (447 calls) | +2.85 s |
| `scan.cap.read` | 75.84 s (9545) | 76.69 s (9545) | +0.85 s |
| `scan.skip_black_frame` | 7.78 s | 8.30 s | +0.52 s |
| `scan.analyze_battle_frame` | 42.93 s | 46.46 s | +3.53 s |

- The 3 PostRound skips (150 frames each) now read/discard 149 frames and read the target frame: 447 discard reads cost 2.85 s (~6.4 ms/frame) versus ~91 s for the 3 seeks.
- `open.find_fight_frame` improved by 2.6 s by removing the redundant seek to 0 and reading through the 84 fight-intro frames instead of seeking forward.
- Remaining scan cost is now dominated by `cap.read` (54.25%, ~8.0 ms/frame), `analyze_battle_frame` (32.87%: normalize 13.73%, SA detect 12.37%, HP 3.20%, Drive 2.27%), black-frame check (5.87%), and round-end logo detection (3.83%).
- Normal Release build was rebuilt after measurement and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).

## Done Criteria
- PostRound skips and the `find_fight_frame` forward skip use sequential read-and-discard with no behavior change.
- `cap.set` is no longer called in `scanner_scan`.
- Wall time improved and profile run produces identical round/match results.
- Normal Release build succeeds and `src-tauri/st6_scanner.dll` is the normal version.
