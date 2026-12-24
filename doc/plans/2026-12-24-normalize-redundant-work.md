# Implementation Plan: Reduce Redundant Work in RasterNormalizer::normalize

## Goal & Overview
- `analyze.normalize` costs ~18.9-20.1 s (12-14% of `scanner_scan`, ~2.3 ms/frame) on the target video.
- Current `normalize()` performs work that is redundant or unused:
  1. Full-frame BGR->gray + `minMaxLoc` for black-frame detection, even though `scanner_scan` already called `skip_black_frame()` with the identical check immediately before `analyze_battle_frame()`.
  2. `detect_content_region()` performs a full-frame `cvtColor` to grayscale that is never used (it always returns the full frame).
  3. `resize()` is always called even when the cropped frame already matches the canonical 1920x1080 size.
- Remove the redundant conversions and identity resize while keeping the normalized pixel output identical for the target video (1920x1082 -> 1920x1080).

## Impacted Files
- `scanner-cpp/raster_normalizer.h`
- `scanner-cpp/raster_normalizer.cpp`
- `scanner-cpp/scanner.cpp`
- `doc/plans/2026-12-24-normalize-redundant-work.md` (this plan)

## Tasks

### Task 1: Make the input black-frame check skippable
- **Target Files:** `scanner-cpp/raster_normalizer.h`, `scanner-cpp/raster_normalizer.cpp`, `scanner-cpp/scanner.cpp`
- **Details:**
  - Add `bool skip_black_check = false` to `RasterNormalizer::normalize`.
  - When true, skip the initial full-frame `cvtColor` + `minMaxLoc` black check (the cropped-frame check remains for non-full-frame crops).
  - In `analyze_battle_frame`, call `normalize(frame, true)` because the scan loop already established `!black` via `skip_black_frame()` (same BGR2GRAY + max<10 check).

### Task 2: Remove unused grayscale conversion in content detection
- **Target Files:** `scanner-cpp/raster_normalizer.cpp`
- **Details:**
  - In `detect_content_region`, drop the `cvtColor`/`gray` Mat; keep the existing behavior of treating the entire frame as content.

### Task 3: Skip identity resize
- **Target Files:** `scanner-cpp/raster_normalizer.cpp`
- **Details:**
  - If `cropped.size() == cv::Size(canonical_width_, canonical_height_)`, assign `normalized = cropped` directly instead of calling `resize`.
  - Otherwise keep the existing interpolation selection and `resize`.

## Verification
- Build profile and run on `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv`.
- Confirm output (all gauge/round/match lines excluding timing and profile summary) is identical to the pre-change log.
- Record `analyze.normalize` before/after in this document.
- Rebuild normal Release, run `test_round_flow.exe`, and confirm `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).

## Measurement Results

- Target video: `E:\OBS\StreetFighter6\2026-12-13 02-28-11.mkv` (MSMF / hardware decoding ID 2)
- Result: 3 rounds, score 2-1, winner P1, 8533 frames processed, PASS, output identical to the pre-change run (all gauge/log lines excluding timing and profile summary).

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `analyze.normalize` total | 18,888.90 - 20,072.44 ms | 11.57 ms | **~-99.9%** |
| `analyze.normalize` avg/frame | 2,213 - 2,352 µs | 1.36 µs | ~-99.9% |
| `scan.analyze_battle_frame` total | 41,326.80 - 41,987.93 ms | 16,620.28 ms | includes ~19-20 s normalize saving |
| Wall clock (this run) | 148.92 - 178.01 s | 88.68 s | hardware decode time also varied lower |

- The decoded frame already matches the canonical 1920x1080 size, so the previous `resize` was an expensive full-frame identity copy; the new size check returns the cropped frame directly.
- Skipping the duplicate black-frame grayscale/minMax pass and removing the unused `cvtColor` in `detect_content_region` accounted for the rest.
- Remaining `analyze_battle_frame` cost is dominated by SA detection (~9.4 s), HP detection (~4.5 s), and Drive detection (~2.7 s).
- Normal Release build was rebuilt after measurement and `build\Release\st6_scanner.dll` matches `src-tauri\st6_scanner.dll` (SHA256).
