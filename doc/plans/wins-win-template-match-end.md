# Implementation Plan: Support WIN / WINS Templates for Match-End Detection

## Goal & Overview
- The match-end banner text changes depending on the viewpoint: "WIN" or "WINS".
- `win.png` is the left 356px of `wins.png` (the "WIN" prefix), so it matches both WIN and WINS banners.
- Detect match end using only `win.png` at half resolution with a single ROI to minimize processing time. `wins.png` is not used or loaded.
- Reuse the existing two-frame confirmation (`update_streak` / `logo_confirmed`) in `round_flow.cpp`; no detection log is required.

## Impacted Files
- `scanner-cpp/hud_offset.h` (Modify)
- `scanner-cpp/scanner.cpp` (Modify)
- `scanner-cpp/README.md` (Modify)

## Assumptions / Measurements
- Actual templates: `win.png` (356x191) and `wins.png` (477x191). The plan's original sizes (100x191 / 221x191) were incorrect.
- `win.png` is byte-identical to the left 356px of `wins.png` (original HEAD `wins.png`), so it matches both WIN and WINS.
- Measured banner top-left positions: WIN `x≈781, y≈807`; WINS settled `x≈720, y≈807`.
- The original coordinate values (WIN 717, WINS 780) were effectively reversed.

## Tasks

### Task 1: Replace match-end coordinates in hud_offset.h with a single ROI
- **Target Files:** `scanner-cpp/hud_offset.h`
- **Details:**
  - Remove `ROUND_WINS_X`, `ROUND_WINS_Y`, `ROUND_WIN_X`, `ROUND_WIN_Y`.
  - Add `ROUND_MATCH_END_X = 750` and `ROUND_MATCH_END_Y = 805`.
  - With margin 50, the searchable top-left range is X `700..800` and Y `755..855`, covering both WIN (`x≈781`) and WINS (`x≈720`).
- **Verification:** Re-read the file and confirm constants/comments; all references updated in `scanner.cpp`.

### Task 2: Register only Win in the RoundLogo enum and template list
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Remove `Wins` from `enum class RoundLogo`; keep `Win` immediately before `Count`.
  - Remove `"wins"` / `"wins.png"` from `kRoundLogoNames` / `kRoundLogoFiles`.
  - Keep `"win"` / `"win.png"` at the matching position.
  - Update the enum comment to state that `win.png` matches both WIN and WINS.
- **Verification:** Build succeeds and startup log shows `round logo loaded: win` and `Loaded 6/6 round logo templates` (no `wins`).

### Task 3: Implement single-template half-resolution match-end detection
- **Target Files:** `scanner-cpp/scanner.cpp`
- **Details:**
  - Replace `detect_wins_logo` / `detect_match_end_logo(...)` with `double detect_match_end_logo(const Mat &frame) const`.
  - Cache the 0.5x-resized `win.png` once during `load_round_logos` in `ScannerImpl::match_end_half_template`.
  - Crop the ROI from `ROUND_MATCH_END_X/Y` with margin 50, convert to grayscale, resize the ROI with factor 0.5 (`INTER_AREA`), and run `matchTemplate(..., TM_CCOEFF_NORMED)` against the cached half-resolution template.
  - Return `max_val`, or `-1.0` if the template is not loaded / invalid or the ROI is empty/too small.
  - Remove unused `match_round_log_template` usage for the match-end logo.
- **Verification:** Build succeeds; matching cost drops from about 3.56 ms/frame (two full-res templates) to about 0.20 ms/frame.

### Task 4: Set signals.wins_logo from the single detection result
- **Target Files:** `scanner-cpp/scanner.cpp` (PostRound branch)
- **Details:**
  - In `wants_wins_search`, set `signals.wins_logo = detect_match_end_logo(frame) > 0.60`.
  - Do not output a matched-logo detection log.
  - Leave `round_flow.cpp` unchanged; reuse `update_streak` / `logo_confirmed` two-frame confirmation.
- **Verification:** `cmake --build build --config Debug --target test_in_battle_gauge` succeeds.

### Task 5: Verify on real videos
- **Target Files:** None (run only)
- **Details:**
  - `cd scanner-cpp`
  - `.\build\Debug\test_in_battle_gauge.exe ..\src-tauri\templates\ "E:\OBS\StreetFighter6\2026-11-07 14-28-50.mkv"`
  - `.\build\Debug\test_in_battle_gauge.exe ..\src-tauri\templates\ "E:\OBS\StreetFighter6\2026-12-08 03-01-57.mkv"`
  - Verify `Match ended` with plausible winner/rounds and no premature MatchEnded.
- **Results:**
  - 2026-11-07: `Match ended at frame 6041: rounds=2 score=2-0 winner=P1` (PASS)
  - 2026-12-08: `Match ended at frame 5658: rounds=2 score=2-0 winner=P1` (PASS)
  - `test_round_flow` all tests passed.

### Task 6: Update README template references
- **Target Files:** `scanner-cpp/README.md`
- **Details:**
  - Update the directory layout and PostRound table from `wins.png` to `win.png`.

## Additional Notes
- `wins.png` remains in the templates directory but is no longer used or loaded.
- On measured non-match PostRound frames, `win.png` max score was ≤0.332 (half-res), while real banners scored ≥0.93, giving a wide margin over the 0.60 threshold.
