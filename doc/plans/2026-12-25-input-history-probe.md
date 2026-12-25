# Implementation Plan: Input History Tracker Fix and Verification Probe

## Goal & Overview

Make the input-history feature in `scanner-cpp/` work, and get the verification probe
`test_input_tracker.exe` to the point where it can confirm, on video, that on-screen inputs
(direction, buttons, held-frame count) are being read correctly.

- Target video: `E:\OBS\StreetFighter6\2026-12-08 03-01-57.mkv` (1920x1080 via C++ capture, 60fps, starts at 0F)
- Verification range: 880F–3200F / P1=classic, P2=modern
- Build: **Debug** (Release restricts output and ROI saving)
- DLL name: `st6_scanner.dll` (unchanged)
- Gauge output is out of scope. The probe deals with inputs only.

### Facts measured from the screen (screenshots and video frames)

- The input history has 19 rows on each side. Row pitch is 34px, and the top-left y of the first
  row's template is 233 (normalized 1920x1080): `y = 233 + 34 * row_index`.
  The existing ratio-based spec (y 0.170–0.820) is off by about 50px.
- Order: **top = newest, bottom = oldest**. On a new input, existing rows shift down by one.
- Row layout:
  - P1 (left): counter (right-aligned x≈35–82) → direction (x≈85–124) → buttons (x≈122–190)
  - P2 (right): buttons (x≈1722–1800) → direction (x≈1796–1834) → counter (left-aligned x≈1836–1905)
  - The layout depends only on the side (P1/P2), not on classic/modern.
- Direction is either "N" (neutral = 5) or an arrow 1,2,3,4,6,7,8,9. Arrows can be matched in grayscale.
- The counter is 1–99 in white digits (black outline). It is shown next to the row and increments once
  per frame while the input is held. It clips at 99.
- Buttons are shown in color (classic: fist/foot icon × cyan/yellow/red; modern: colored circles and
  SP/DP/DI/AUTO/THROW badges). The existing templates are grayscale, so multiple labels match at the
  same position with high scores (e.g. LK 0.93 / HK 0.91). → Buttons need color information.

## Impacted Files

- `scanner-cpp/hud_offset.h` (Modify) - add input-history coordinate constants
- `scanner-cpp/input_tracker.h` (Modify) - clean up read API and event-tracking API
- `scanner-cpp/input_tracker.cpp` (Modify) - coordinates, matching (NMS, color), counter, event tracking
- `scanner-cpp/scanner.cpp` (Modify) - remove `#if 0`, connect to the new tracking API
- `scanner-cpp/CMakeLists.txt` (Modify) - add `test_input_tracker` target
- `scanner-cpp/test_input_tracker.cpp` (Create) - verification probe
- `src-tauri/templates/btn_classic_color/`, `btn_modern_color/` (Create) - color button templates
  - Existing `btn_classic/` and `btn_modern/` are left untouched (kept as fallback)

## Assumptions

- The C++ video capture (`cv::VideoCapture`) decodes the video at 1920x1080. The probe resizes the
  frame to 1920x1080 when the size differs.
- Control type (classic/modern) is passed to the probe as arguments (calibration is assumed done).

## Tasks

### Task 1: Add coordinate constants

- **Target Files:** `scanner-cpp/hud_offset.h`
- **Details:** Add the measured input-history values:
  - `INPUT_ROW_TOP_Y = 233`, `INPUT_ROW_PITCH = 34`, `INPUT_ROWS = 19`
  - P1/P2 X ranges for counter, direction, and button sub-ROIs
- **Verification:** No build needed yet. Confirm the constants are visible from other files.

### Task 2: Fix `read_input_row` coordinates to the measured values

- **Target Files:** `scanner-cpp/input_tracker.cpp`, `scanner-cpp/input_tracker.h`
- **Details:**
  - `read_input_row(frame, row_index, player)`: ROI y = `INPUT_ROW_TOP_Y + row_index * INPUT_ROW_PITCH`,
    height 34. Match direction, buttons, and counter in separate per-player sub-ROIs.
  - Expect a 1920x1080 frame (resize if different).
  - `match_templates`: convert the ROI to grayscale once, outside the loop.
    Add position-based NMS (keep the highest score for nearby matches), sort by x, and drop the
    confidence-based truncation (keep all matches).
  - Use `rows_visible` correctly.
- **Verification:** No unit test; confirm with the probe in Task 6 and a build after Task 5.

### Task 3: Implement counter reading

- **Target Files:** `scanner-cpp/input_tracker.cpp`, `scanner-cpp/input_tracker.h`
- **Details:**
  - In the counter ROI, extract bright (white) pixels to isolate the digits (white with black outline).
  - Match segmented digits against `num/0..9` templates, order them by x, and build a number (1–99).
  - Support two digits. Return `-1` when unreadable. Handle `F`/`minus` as before.
- **Verification:** Use the probe to check that the counter matches the frame-difference hold count.

### Task 4: Color template support for buttons
- **Target Files:** `input_tracker.cpp`, `input_tracker.h`, `src-tauri/templates/btn_classic_color/`, `btn_modern_color/`
- **Details:**
  - Button mapping confirmed from the user-provided control guide images (classic / modern):
    - classic: LP=cyan fist, MP=yellow fist, HP=red fist, LK=cyan foot, MK=yellow foot, HK=red foot
    - modern: L=cyan circle, M=yellow circle, H=red circle, SP, DP, DI, AUTO, THROW
  - Place color-template PNGs matching the in-game look under `btn_classic_color/` and `btn_modern_color/`.
    Templates are cropped from in-game screenshots (all except labels were taken from actual gameplay):
    THROW from screenshot 0035, AUTO from screenshot 0038, the rest from screenshots 0033–0037.
    The control guide images are dark and are used only to confirm labels, not as templates.
  - Match in color when the template has 3 channels; otherwise use the previous grayscale matching.
  - If either color folder contains color templates, match that control type in color only.
- **Verification:** Using the probe's ROI crops and match results, confirm no multiple labels at the same position.

### Task 5: Rework event tracking (replace `build_segment`)

- **Target Files:** `scanner-cpp/input_tracker.h`, `input_tracker.cpp`
- **Details:**
  - Keep independent state per player (P1/P2); remove the shared `current_segment_`.
  - Take the frame number explicitly (do not reuse `row_index` as a frame number).
  - Read only the newest row (row 0) per frame in `update_input_events(frame, frame_number, completed)`.
    - If the newest row's (direction, buttons) differs from the previous frame, start a new event and close the previous one.
    - If the content is the same but the counter resets to 1, start a new event (repeated input).
    - On close, prefer the on-screen counter for `hold_frames`; fall back to the frame difference if unreadable.
    - Compare labels after sorting (order-independent).
  - Output event: `player`, `frame_start`, `frame_end`, `hold_frames`, `counter_value`, `directions`, `buttons`.
  - Remove the old `build_segment`.
- **Verification:** Run the probe and confirm event start frames and held-frame counts match the on-screen display.

### Task 6: Remove `#if 0` in `scanner.cpp`

- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Remove the `#if 0` block in `analyze_battle_frame` (formerly lines 2461–2542).
  - Fill `InputEventNew` from the new tracking API.
    - The current API passes only one `InputEventNew` per frame, so for now set the newest-row
      state for P1 (player=1). Handling P2 and extending the API is a follow-up.
  - Also enable the frame-meter part (`MoveEventNew`) (keep the existing code).
  - Remove comments that reference the old specification (§).
- **Verification:** Debug build succeeds.

### Task 7: Add `test_input_tracker.exe`

- **Target Files:** `scanner-cpp/test_input_tracker.cpp` (Create), `scanner-cpp/CMakeLists.txt`
- **Details:**
  - Arguments: `<template_pack_path> <video_path> <start_frame> <end_frame> <out_dir> [p1_control] [p2_control]`
  - Compile `input_tracker.cpp` directly into the target (same approach as `test_round_flow`).
    Share the OpenCV static-library list with `st6_scanner`.
  - Open the video and read frames from `start_frame` to `end_frame`. Resize to 1920x1080 and call
    `InputTracker::update_input_events` for P1 and P2.
  - Output:
    - `events.csv`: player, frame_start, frame_end, hold_frames, counter, directions, buttons
    - `frames.csv`: frame, player, raw top-row reading (directions/buttons/counter/flag)
    - `roi/`: row-0 crops saved when an event starts
  - Exit code: 0 = success, 1 = argument/file error
- **Verification:** `cmake --build build --config Debug --target test_input_tracker` succeeds and
  running the probe produces the CSVs and images.

### Task 8: Verify on video

- **Target Files:** none (run only)
- **Details:**
  - Run `test_input_tracker.exe src-tauri/templates "E:\OBS\...mkv" 880 3200 out classic modern`.
  - Compare `events.csv` against the on-screen input history (with counters).
  - Record missed inputs, misreads, and held-frame mismatches, then fix the causes.
- **Verification:** For 880F–3200F, the main P1/P2 inputs match.

## Progress (implemented 2026-12-25)

- Tasks 1–7: implemented; Debug build succeeds.
  - `hud_offset.h`: measured input-history coordinates (row Y=233, pitch 34, per-player counter/direction/button X ranges).
  - `input_tracker.cpp/.h`: measured-coordinate ROIs, color template matching, and direction matching
    via binarized (brightness > 220) arrow masks with sliding IoU (threshold 0.60). This replaces the
    raw normalized-correlation threshold (0.72), which dropped valid arrows scoring ~0.71 and turned
    them into false neutral rows (e.g. 884–886F was split off from 883F). Neutral "N" peaks at IoU ~0.44.
    NMS + position-order sort for buttons; button ROIs widened (P1 x 122–235, P2 x 1690–1800) to
    fit up to 3 simultaneous buttons on both classic and modern;
    counter reading (binarize at brightness 225 → connected components → 16x24 normalize → normalized correlation),
    independent P1/P2 event tracking (new event on newest-row change or counter reset to 1).
  - `scanner.cpp`: removed `#if 0` and set `InputEventNew` (P1) from the newest row. Frame meter enabled too.
  - `test_input_tracker.cpp` + CMake target added (shared OpenCV library list).
  - Color templates: `src-tauri/templates/btn_classic_color/` (LP,MP,HP,LK,MK,HK) and
    `btn_modern_color/` (L,M,H,SP,DP,DI,AUTO,THROW). THROW is cut from actual display in screenshot 0035;
    AUTO is cut from the actual P1(modern) display in screenshot 0038.
    The control guide images are used only for label confirmation (too dark for templates).
  - Thresholds: direction 0.60 (binary-mask IoU), button 0.55, counter digit normalized correlation 0.45.
  - Event tracking reads only the newest row (row 0) per player per frame. No other rows are read or
    needed; the leftover `rows_visible` setting (InputTracker / ScannerConfig / `scanner_config.json`)
    and `INPUT_ROWS` constant were removed, and `read_input_row` now always reads row 0.
  - `test_input_tracker.exe` also writes `events.txt`, a human-readable log:
    `player startF-endF (span) counter=N dir=<n>(<symbol>) btn=<labels>` with `*` flags for partial
    events at range edges or counter clipping at 99. The 880F–3200F log was generated at
    `scanner-cpp/build/probe_880_3200/events.txt` for manual review against the video.
  - Removed old specification (§) comments from `input_tracker.cpp`, `calibration.cpp`, `drive_gauge.cpp`.
- Task 8: run.
  - Command: `test_input_tracker.exe src-tauri/templates "E:\OBS\StreetFighter6\2026-12-08 03-01-57.mkv" 880 3200 <out> classic modern`
  - Result: 414 events (113 with buttons). Event-start ROI crops visually confirmed for P1/P2 labels
    (e.g. 910F P1 HK, 1140F P2 L, 2877F P2 DP). After the direction IoU change, 880–886F is one
    continuous dir-9 event (hold 14), matching the on-screen counter.
  - The counter clips at 99 (when held longer than 99 frames, `hold_frames=99` while
    `frame_end - frame_start + 1` gives the actual length).
  - The video itself has duplicated/skipped counter updates (e.g. 1509→1510 same value, 1512→1513 +2),
    so simple +1 continuity is not used for validation.
  - Unverified: full comparison of 880F–3200F against ground-truth labels (no label list provided; spot checks only).
  - Known caveat: on-screen text such as HITS / COUNTER overlapping the input history may disturb
    counter or direction reading.

## Open Questions

- Color button templates were added under `src-tauri/templates/` (based on the game screen and the
  control guide mapping). Is this template pack layout acceptable?
- How to output P2 in `InputEventNew` (only one struct per frame). For now the probe verifies P1/P2 separately.
