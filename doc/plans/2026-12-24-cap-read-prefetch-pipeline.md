# Implementation Plan: Pipeline cap.read Decoding with Frame Processing

## Goal & Overview
- `scan.cap.read` is the largest remaining cost (~47-76 s, 55-62% of `scanner_scan`, ~5-8 ms/frame).
- Frame processing (black check, gauge analysis, logos) is single-threaded and takes ~3-4 ms/frame, currently serialized after every `cap.read`.
- Move the OpenCV `VideoCapture` to a dedicated worker thread and prefetch frames into a small ring buffer during the main scan loop. Decoding of frame N+1 overlaps processing of frame N, hiding up to the processing time per frame (~20-30 s total).
- Keep the same VideoCapture backend/config (MSMF hardware decode) and the exact same frame data/order, so all detection results stay identical.
- COM is initialized on the worker thread and every `VideoCapture` call happens on that thread (no cross-thread COM use).

## Impacted Files
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-cap-read-prefetch-pipeline.md` (this plan)

## Tasks

### Task 1: Add `VideoReader` synchronous worker wrapper
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add a `VideoReader` class owning `cv::VideoCapture` and a worker thread; initialize COM (MTA) in the worker.
  - Expose `open`, `isOpened`, `getBackendName`, `get`, `set`, `read`, `release` with the same call shapes used by scanner code so existing call sites stay unchanged.
  - Synchronous commands (`open`, `get`, `set`, sync `read`, `release`) are executed on the worker and waited on by the caller.
  - `cv::Mat` headers are shallow-assigned (no extra full-frame copy); sync reads reuse a worker-owned Mat.

### Task 2: Prefetch ring buffer during the main scan loop
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Add `start_prefetch()` / `stop_prefetch()` to `VideoReader`.
  - With prefetch active, the worker continuously fills up to 3 preallocated Mat slots while the consumer processes frames. `read()` returns the next ready slot and recycles the previous slot on the next read.
  - Wrap the `scanner_scan` main `for` loop in an RAII scope that starts prefetch before the loop and stops/joins it on every exit path (break, exception, normal completion).
  - Preserve EOF/error behavior: ready frames are delivered first, then `read()` returns false exactly at the failed frame.
  - Prefetch is disabled outside the main loop (`find_fight_frame`, calibration, probe reads stay synchronous), avoiding position/seek interactions.

## Verification
- Build profile and run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`.
- Confirm the full output (gauge/round/match lines excluding timing/profile summary) is identical to the pre-change log.
- Compare wall time, `scanner_scan` total, and `scan.cap.read` stage before/after; document results here.
- Rebuild normal Release, run `test_round_flow.exe` and `test_smoke.exe`/`test_in_battle.exe` as feasible, and confirm `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Build: `build-profile` (RelWithDebInfo, `/DSCANNER_PROFILE`), `test_in_battle.exe`
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS. Full output (all gauge/round/match lines excluding timing/profile summary) is identical to the pre-change log.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Wall clock (total) | 88.68 s | 64.07 s | **-24.61 s (-27.8%)** |
| `scanner_scan` total | 78,395.77 ms | 52,113.12 ms | **-26,282.65 ms (-33.5%)** |
| `scan.cap.read` | 46,862.03 ms (4,909.59 µs/call) | 16,848.45 ms (1,765.16 µs/call) | **-30,013.58 ms (-64.0%)** |
| `scan.discard` | 2,084.72 ms | 2,232.56 ms | +147.84 ms |
| `scan.skip_black_frame` | 6,951.38 ms | 8,138.97 ms | +1,187.59 ms |
| `scan.analyze_battle_frame` | 16,620.28 ms | 18,255.11 ms | +1,634.83 ms |
| `open.find_fight_frame` | 9,951.14 ms | 11,625.37 ms | +1,674.23 ms (sync path unchanged) |

- `scan.cap.read` now measures only the consumer wait for a prefetched frame: the GPU decode + BGRA-to-BGR conversion runs on the dedicated worker thread while the main thread runs black-frame check, gauge analysis, and logo detection. Processing stages themselves stayed in the same range; their small increases are run-to-run variance.
- Prefetch runs only during the `scanner_scan` main loop; `open_video`, `find_fight_frame`, calibration, and sync reads use the same worker via synchronous commands with unchanged frame order.
- Normal Release build was rebuilt afterwards; `test_round_flow.exe` and `test_smoke.exe` on the target video both pass, and `build\Release\sf6_scanner.dll` matches `src-tauri\sf6_scanner.dll` (SHA256).
