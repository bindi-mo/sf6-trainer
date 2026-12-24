# Implementation Plan: Grab-Only Frame Skip for Discarded Frames

## Goal & Overview
- The latest profile (`st6_profile_latest.log`) is dominated by `scan.cap.read` (68,786 ms / 87.1% of 78,992 ms total). Frames are decoded on the prefetch worker via `cap_.read()`, which runs `grab()` plus BGR conversion and a Mat copy.
- Two paths advance the capture without using the frame pixels:
  - Post-round discard loop (`discard_until` in `scanner_scan()`, 447 frames, 2,256 ms in `scan.discard`).
  - Fight-intro frame skip in `find_fight_frame()` (reads up to `fight_intro_frames` frames before the round start, only the last one is kept).
- `cv::VideoCapture::grab()` advances/decodes the next frame without the BGR conversion and copy. A quick OpenCV measurement showed ~3 ms/frame for `grab()` versus ~15.7 ms/frame for `read()` (different OpenCV build, reference only).
- Add a grab-only skip path to `VideoReader` that is safe with the prefetch worker and preserves exact frame order, positions, EOF behavior, and pixel output:
  - Add a `Cmd::Grab` command executed on the worker thread (`cap_.grab()`, no retrieve).
  - Add a `discard_mode_` flag that pauses speculative prefetch-ahead while skipping. Draining frames already queued by the worker first preserves FIFO order; remaining frames use grab-only commands.
  - Use the skip API in the post-round discard loop and for the unused fight-intro frames (keeping the final frame read normally for `first_frame`).
- No detection algorithm, threshold, normalization, or frame analysis changes; only how unused frames are advanced.

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-25-discard-grab-decode-optimization.md` (this plan)

## Tasks

### Task 1: Add worker grab-only command and skip API to `VideoReader`
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add `Cmd::Grab` to `VideoReader::Cmd`; execute `result_bool_ = cap_.grab();` on the worker thread in `workerMain()`.
  - Add a `discard_mode_` guard so the worker does not start new `cap_.read()` prefetches while the consumer is skipping:
    - Skip prefetch at the top of the worker loop when `discard_mode_` is set.
    - Include `discard_mode_` in the idle/free-slot `req_cv_` wait predicates so the worker wakes promptly when skipping starts.
  - Add `bool skip(cv::Mat &frame)`:
    - When prefetch is not active/enabled, issue a synchronous `Cmd::Grab` through the existing command mailbox.
    - When prefetch is enabled/active: set `discard_mode_`, release any consumer slot and the caller's `frame`, notify the worker, and wait for any in-flight prefetch read to finish.
    - Drain one already-decoded frame from `ready_slots_` FIFO if present (it was decoded before skipping began, so skipping it is still required to stay in order).
    - Otherwise, if `prefetch_failed_` or prefetch is disabled, return `false` (EOF/read failure, matching `read()`).
    - Otherwise issue synchronous `Cmd::Grab` and return `result_bool_`; a successful grab returns `true` without touching `frame`.
    - Ensure accepted in-flight prefetch reads still enqueue their result so no frame is lost or reordered.
  - Clear `discard_mode_` and notify the worker in:
    - `read()` on the prefetch path, before waiting for a ready slot (resumes prefetch-ahead after a skip sequence).
    - `start_prefetch()` and `stop_prefetch()` initialization/reset.
  - Keep `consumer_slot_`/slot reuse rules unchanged; skip never assigns a consumer slot for discarded frames.

### Task 2: Use grab-only skip for discarded and fight-intro frames
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - In `scanner_scan()`'s `discard_until` branch, replace `impl->cap.read(frame)` with `impl->cap.skip(frame)` inside the same `ScanDiscard` profile timing and check only `discard_ok` for EOF (skip advances without retrieving, so `frame` is intentionally left empty/released).
  - In `find_fight_frame()`, skip the fight-intro frames before `actual_start_frame` with `cap.skip(frame)` and read the final frame (`actual_start_frame`) normally into `frame`:
    - Preserve the original behavior when `actual_start_frame == detected_fight_frame` (no intro reads; `frame` remains the detected FIGHT frame).
    - Keep the same error message and return value when a skip or final read fails.

## Verification
- Build profile (`RelWithDebInfo`, `/DSCANNER_PROFILE`): `cmake --build build-profile --config RelWithDebInfo --target test_in_battle`.
- Run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`; compare full runtime output excluding profile/timing lines with the pre-change log (`st6_profile_latest.log`) and confirm `IDENTICAL` (including FIGHT confidence, all gauge values, and round/match events).
- Confirm `scan.discard` and `open.find_fight_frame` timings improve.
- Build normal Release; run `test_round_flow.exe` and `test_smoke.exe`; confirm `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).
- Record measurement results below.

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS.
- Runtime output comparison against `st6_profile_latest.log`: **IDENTICAL** excluding per-block timing suffixes and `[Profile]` summary lines, including the FIGHT logo confidence, round start/end frames, and all gauge/telemetry values. Repeated on a second profile run with the same `IDENTICAL` result.

### Stage comparison

| Metric | Pre-change (`latest`) | Grab skip run 1 (`grab_opt`) | Grab skip run 2 (`grab_opt2`) |
|---|---:|---:|---:|
| `scanner_scan` total | 78,992.40 ms | 46,815.26 ms | 46,277.86 ms |
| `open.find_fight_frame` | 4,889.79 ms | 4,923.11 ms | 4,639.58 ms |
| `scan.cap.read` total | 68,786.13 ms | 38,112.93 ms | 37,648.40 ms |
| `scan.cap.read` avg | 7,206.51 µs | 3,992.97 µs | 3,944.31 µs |
| `scan.discard` total (447 calls) | 2,256.40 ms | **1,172.54 ms** | **1,145.69 ms** |
| `scan.discard` avg | 5,047.88 µs | **2,623.13 µs** | **2,563.07 µs** |
| `scan.analyze_battle_frame` | 5,306.82 ms | 5,083.77 ms | 5,085.80 ms |

- Decode throughput varied between runs: `scan.cap.read` avg dropped from 7,206.51 µs (pre-change run) to ~3,945–3,993 µs in both post-change runs, so the raw wall-time reduction includes environment variance.
- Within the post-change runs, the skip path averages ~2,563–2,623 µs/frame versus ~3,944–3,993 µs/frame for a decoded `read()` frame, i.e. grab-only advancing avoids roughly 1.3–1.4 ms/frame on discarded and fight-intro frames while keeping exact output.
- Normal Release build was rebuilt afterwards. `test_round_flow.exe` passed, `test_smoke.exe` scanned the target video (8533 frames) and passed, and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256 `63FD8222F5B1FF0314600C1E9247DA958B03F2F90536F0F02CAB7D6D8354207A`).
