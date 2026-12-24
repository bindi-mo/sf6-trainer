# Implementation Plan: Unify `test_in_battle` and Stage-Level Scanner Profiling

## Goal & Overview
- Unify the test binary name to `test_in_battle` (retire `test_in_battle_gauge`). Update the README to match the actual behavior of the source.
- Add stage-level timers to `scanner_scan` in `scanner.cpp`, enabled only when `SCANNER_PROFILE` is defined.
- Build for measurement with RelWithDebInfo + `/DSCANNER_PROFILE` and run against video `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` to obtain the time breakdown.
- After measurement, rebuild normal Release so that `src-tauri/st6_scanner.dll` (overwritten by POST_BUILD) is restored to the normal version.

## Impacted Files
- `scanner-cpp/test_in_battle_gauge.cpp` (Rename to `test_in_battle.cpp`)
- `scanner-cpp/test_in_battle.cpp` (Create by rename)
- `scanner-cpp/CMakeLists.txt` (Modify)
- `scanner-cpp/README.md` (Modify)
- `scanner-cpp/scanner.cpp` (Modify: add `SCANNER_PROFILE` measurement code)
- `scanner-cpp/build-profile/` (Create: measurement build directory, generated)
- `src-tauri/st6_scanner.dll` (Updated by POST_BUILD; must be restored to normal Release version at the end)

## Tasks

### Task 1: Rename the test file
- **Target Files:** `scanner-cpp/test_in_battle_gauge.cpp`, `scanner-cpp/test_in_battle.cpp`
- **Details:**
  - Rename `test_in_battle_gauge.cpp` to `test_in_battle.cpp` (no content changes other than the names below).
  - After renaming, replace `test_in_battle_gauge` with `test_in_battle` in the source at line 8 (file name comment), line 16 (usage example), and line 104 (Usage output).
- **Verification:** `Select-String -Path scanner-cpp\test_in_battle.cpp -Pattern test_in_battle_gauge` returns no hits.

### Task 2: Unify the CMake target
- **Target Files:** `scanner-cpp/CMakeLists.txt`
- **Details:**
  - Change lines 48–49 to:
    - `add_executable(test_in_battle test_in_battle.cpp)`
    - `target_link_libraries(test_in_battle PRIVATE st6_scanner)`
  - Leave all other targets unchanged.
- **Verification:** `cd scanner-cpp; cmake -S . -B build -A x64` succeeds, and `cmake --build build --config Release --target test_in_battle` succeeds.

### Task 3: Update README (match actual source behavior)
- **Target Files:** `scanner-cpp/README.md`
- **Details:**
  - First read `scanner-cpp/test_in_battle.cpp` to confirm its actual behavior (full video scan or limited frames, what it validates).
  - Update the file list at line 69 to `test_in_battle.cpp` and align the description with the actual behavior (currently "Gauge test (full video scan)").
  - Update the table at line 171 (`test_in_battle.exe`, description "500 frames") to match the confirmed behavior. If the source scans the full video, remove the "500 frames" statement.
  - Line 164 usage example already says `test_in_battle.exe`; no change needed.
- **Verification:** No `test_in_battle_gauge` remains in the README. Table description matches the source's Usage output.

### Task 4: Add stage-level measurement to scanner.cpp
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Near the top of the file, add `#ifdef SCANNER_PROFILE`-guarded measurement infrastructure: a per-stage accumulator (accumulated nanoseconds and call count) and a RAII helper using `std::chrono::steady_clock`.
  - Measurement targets (inside the main loop of `scanner_scan`):
    - `cap.read` (decode)
    - `cap.set` (seek via pending_seek)
    - `skip_black_frame`
    - `analyze_battle_frame` overall, plus `normalizer->normalize`, HP, Drive, SA `detect` calls inside it
    - `on_frame` callback
    - `round_flow->update`
    - `detect_round_end_logo` (RoundActive)
    - `detect_fight_logo_fast` (WaitFight)
    - `detect_match_end_logo` (PostRound, when `wants_wins_search`)
    - `detect_round_start_logo` (PostRound, when `wants_round_logo_search`)
  - Measure `find_fight_frame` inside `scanner_open` as a single stage.
  - At the end of `scanner_scan` (including early returns), print stage name, total ms, call count, and average µs via `cout`. Keep measurement data in a `ScannerImpl` member or file-scope variable.
  - Measurement code must not affect anything when `SCANNER_PROFILE` is undefined (compile output and behavior unchanged).
  - Do not touch detection logic or threshold values.
- **Verification:**
  - Default build (`SCANNER_PROFILE` undefined): `cmake --build build --config Release` succeeds.
  - Without `SCANNER_PROFILE`, existing output (Round start/end, Match result) is unchanged.

### Task 5: Build for measurement
- **Target Files:** `scanner-cpp/build-profile/` (generated)
- **Details:**
  - Create the measurement build with:
    - `cd C:\Users\aquab\work\st6-trainer\scanner-cpp`
    - `cmake -S . -B build-profile -A x64 -DCMAKE_CXX_FLAGS="/DSCANNER_PROFILE"`
    - `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`
  - Note: at this point `src-tauri/st6_scanner.dll` is overwritten with the measurement build (restored in Task 7).
- **Verification:** `build-profile\RelWithDebInfo\test_in_battle.exe` exists.

### Task 6: Run measurement and record results
- **Target Files:** this plan (append results) or report in chat
- **Details:**
  - Run:
    - `.\build-profile\RelWithDebInfo\test_in_battle.exe ..\src-tauri\templates "E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv"`
  - Summarize per-stage total time, call count, and average time in a table.
  - Compute the share of each stage against total and identify dominant stages (decode, seek, skip_black_frame, normalize, gauge detections, logo detection).
  - If needed, confirm function-level hotspots with a sampling profiler (Visual Studio CPU Usage).
- **Verification:** Output contains values for all stages, and the sum of stages roughly matches total time.

### Task 7: Restore normal Release build
- **Target Files:** `scanner-cpp/build/` (generated), `src-tauri/st6_scanner.dll` (updated by POST_BUILD)
- **Details:**
  - `cd C:\Users\aquab\work\st6-trainer\scanner-cpp`
  - `cmake -S . -B build -A x64`
  - `cmake --build build --config Release`
  - This restores `src-tauri/st6_scanner.dll` to the normal version.
  - Rebuild `test_in_battle.exe` in Release as needed (`--target test_in_battle`).
- **Verification:**
  - `build\Release\st6_scanner.dll` and `src-tauri\st6_scanner.dll` have matching timestamps.
  - `build\Release\test_in_battle.exe` works (optional).
  - Measurement summary output does not appear in the normal Release build.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (11211 frames, MSMF / hardware decoding ID 2)
- Wall clock for the full run: **240.68 s** (`scanner_scan` total 224.39 s + `open.find_fight_frame` 15.73 s; frames processed: 8533, 3 rounds, score 2-1, PASS)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`

| Stage | Total ms | Calls | Avg µs/call | % of scan total |
|---|---:|---:|---:|---:|
| total (scanner_scan) | 224392.24 | 1 | — | 100.00% |
| open.find_fight_frame | 15732.66 | 1 | — | 7.01% (outside scanner_scan) |
| scan.cap.read | 75840.78 | 9545 | 7945.60 | 33.80% |
| scan.cap.set (seek) | 90985.56 | 3 | 30328519.53 | 40.55% |
| scan.skip_black_frame | 7782.73 | 9545 | 815.37 | 3.47% |
| scan.analyze_battle_frame (incl. below) | 42934.51 | 8533 | 5031.58 | 19.13% |
|   analyze.normalize | 17597.11 | 8533 | 2062.24 | 7.84% |
|   analyze.hp_detect | 4386.84 | 8533 | 514.10 | 1.95% |
|   analyze.drive_detect | 3064.90 | 8533 | 359.18 | 1.37% |
|   analyze.sa_detect | 16193.10 | 8533 | 1897.70 | 7.22% |
| scan.on_frame_callback | 10.44 | 8533 | 1.22 | 0.00% |
| scan.round_flow.update | 28.86 | 9545 | 3.02 | 0.01% |
| scan.detect_round_end_logo | 5284.87 | 2122 | 2490.51 | 2.36% |
| scan.detect_fight_logo_fast | 402.28 | 164 | 2452.94 | 0.18% |
| scan.detect_match_end_logo | 620.32 | 674 | 920.35 | 0.28% |
| scan.detect_round_start_logo | 310.26 | 47 | 6601.34 | 0.14% |

### Findings

1. **`cap.set` (seek) is the largest cost**: 40.55% of scan time in only 3 calls (~30.3 s each). These are the PostRound `pending_seek` jumps of 150 frames. Reading/discarding 150 frames sequentially would cost roughly 150 × 8 ms ≈ 1.2 s per seek, so replacing short forward seeks with read-and-discard is the highest-value candidate. Seek cost is also included in `open.find_fight_frame`.
2. **`cap.read` (decode)**: 33.80% (7.95 ms/frame) with hardware decoding already enabled.
3. **Battle-frame gauge analysis**: 19.13% total — `normalize` 7.84% (2.06 ms/frame), `sa_detect` 7.22% (1.90 ms/frame), `hp_detect` 1.95%, `drive_detect` 1.37%.
4. **`skip_black_frame`**: only 3.47% (0.82 ms/frame) — not dominant in this video.
5. **Logo detection**: round-end logo 2.36%; fight/match-end/round-start logos combined 0.60%.
6. Scanning inside `open.find_fight_frame` takes 15.73 s (7.01% of scan total) including the seek to the round start frame.

## Done Criteria
- The name `test_in_battle_gauge` is gone from source, CMake, and README.
- Normal Release build succeeds and `src-tauri/st6_scanner.dll` is the normal version.
- Stage-level time breakdown has been reported.
