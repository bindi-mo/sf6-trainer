# Implementation Plan: Frame Meter Action Detection and Action Output

## Goal & Overview

Read the SF6 frame meter bars for both players from normalized 1920x1080 video frames,
derive per-frame meter facts and per-move measurements, then match them against
normalized frame data and output JSON Lines (frame rows + action rows).

Scope confirmed with user: **scanner-cpp + frame-data normalization + verification CLI**.
Tauri Rust FFI migration and saving results from the Tauri app are out of scope for now.

## Impacted Files

- `scripts/normalize_frame_data.ts` (Create) - best-effort normalization of `src-tauri/frame_data/*.json`
- `src-tauri/frame_data/normalized/*.json` (Create, generated) - normalized move tables
- `scanner-cpp/frame_meter.h` (Modify) - new bar cell model, palette states, reader, tracker API
- `scanner-cpp/frame_meter.cpp` (Modify) - rewrite bar reader; remove cvtColor crash, minus/sign bugs, fixed 4-split
- `scanner-cpp/scanner_api.h` (Modify) - add frame meter cell facts to `FrameTelemetryNew`
- `scanner-cpp/scanner.cpp` (Modify) - call new frame meter reader, fill telemetry
- `scanner-cpp/CMakeLists.txt` (Modify) - add `test_frame_meter` target
- `scanner-cpp/test_frame_meter.cpp` (Create) - range verification probe writing facts JSONL
- `scripts/judge_actions.ts` (Create) - match measured actions to normalized moves, write final JSONL

## Tasks

### Task 1: Normalize frame data (bun)

- **Target Files:** `scripts/normalize_frame_data.ts`, generated `src-tauri/frame_data/normalized/*.json`
- **Details:**
  - Read `src-tauri/frame_data/*.json` (`character_id`, `moves[]`).
  - Parse `frame.startup` (int), `frame.active` (`A-B`, multi-hit `A-B(a-b, ...)` -> `[A,B]` + `segments`), `frame.recovery` (int, or `N total frames`).
  - `total`: if `total frames` string exists use it; else if recovery is int and active end known -> `active_end + recovery`.
  - `hit` / `block`: parse signed integers (`-1`, `4`, `+2`) to int or null.
  - `id`: `<character>.<command.classic or modern or move_name slug>` made unique.
  - Exclude moves without a usable startup OR without recoverable total; record counts in report and print summary.
  - Leave original `src-tauri/frame_data/*.json` untouched.
- **Verification:** `bun run scripts/normalize_frame_data.ts`; inspect one normalized file and the printed report.

### Task 2: Rewrite frame meter bar reader

- **Target Files:** `scanner-cpp/frame_meter.h`, `scanner-cpp/frame_meter.cpp`
- **Details:**
  - Constants: 80 cells, x = 366 + 15*k, y P1 = 815 / P2 = 855, sample 5 rows per cell to ignore digit glyphs.
  - `enum class FmState : uint8_t { Empty, Startup, Active, Recovery, PostDamageBlockRecovery, OtherRecovery, Parry, Invincible, Unknown }`.
  - Per cell store `state` + `bright` flag.
  - `read_bars(normalized_frame, p1, p2)` returns false if the bar area is absent/dark.
  - Provide compact bright-run output (e.g. `"G3 M3 B7"`) for JSONL facts.
  - Remove the old `cvtColor(BGR2GRAY)` on grayscale, minus=0 and 4-block digit code (or keep unused compatibility stubs only if scanner.cpp still needs them).
- **Verification:** compile `sf6_scanner` (`cmake --build build --config Debug --target sf6_scanner`); run reader on extracted video frames.

### Task 3: Expose per-frame meter facts through scanner API

- **Target Files:** `scanner-cpp/scanner_api.h`, `scanner-cpp/scanner.cpp`
- **Details:**
  - Add to `FrameTelemetryNew`: `unsigned char fm_p1[80]; unsigned char fm_p2[80];` (state | bright<<4) and keep `frame_meter_detected`.
  - In `analyze_battle_frame`: read bars from `norm_result.normalized_frame`, copy cells, set flag.
  - Initialize/reset frame meter detector without digit templates.
  - Keep legacy `MoveEventNew` fields zero or filled with basic current values (no crash).
- **Verification:** `cmake --build build --config Debug --target sf6_scanner`; existing `test_smoke` / `test_frame_meter` compile.

### Task 4: Frame state tracker and outcome facts

- **Target Files:** `scanner-cpp/frame_meter.h`, `scanner-cpp/frame_meter.cpp`
- **Details:**
  - Add `FrameMeterTracker`:
    - Per player track rightmost bright run (state, start cell, length) to handle hitstop freezes.
    - Detect page wrap/reset (rightmost index decreases sharply) and finalize pending blocks.
    - Build blocks: green -> startup block (startup = green cells + 1), magenta -> active, blue -> recovery.
    - On next startup block, sequence reset, or wrap: finalize action with measured {startup, active, recovery, total}.
    - Record active block start video frame and active length.
  - Outcome helper using stored telemetry samples:
    - hit: opponent HP drops within [active_start-2, active_end+2]
    - counter: hit while opponent was in bright green startup at hit frame
    - block: no HP drop, opponent Drive drops and opponent is in post-damage/block recovery during window
    - whiff: no HP/Drive change
    - unknown: missing/invalid telemetry
- **Verification:** add unit scenario in a small test (`test_frame_meter` range or unit harness) reproducing a 3/3/7 move and verifying state run lengths and total 13.

### Task 5: `test_frame_meter` verification probe

- **Target Files:** `scanner-cpp/test_frame_meter.cpp`, `scanner-cpp/CMakeLists.txt`
- **Details:**
  - Usage: `test_frame_meter <template_pack> <video> <start_frame> <end_frame> <out.jsonl> [p1_control] [p2_control]`
  - Direct `cv::VideoCapture` seek + read range, resize to 1920x1080.
  - Per frame: resize, read bar cells via `FrameMeterDetector`, HP/Drive via `HpGaugeDetector`/`DriveGaugeDetector` (same defaults as scanner), inputs via `InputTracker`.
  - Write JSONL rows:
    - `{"type":"frame","f":N,"p1":{"hp":..,"drive":..,"fm":"..","bar":"G3 M3 B7"},"p2":{...}}`
    - `{"type":"input","player":1,"start":..,"end":..,"directions":[..],"buttons":[..]}`
    - `{"type":"action_fact","player":1,"start":..,"end":..,"active_start":..,"active_end":..,"measured":{...},"outcome":"..","hit_frame":..}`
- **Verification:** run on `E:\OBS\StreetFighter6\2026-12-13 04-10-30.mkv` around 59.7s-60.5s (P1 5LP: 3 green/3 magenta/7 blue, hit) and inspect JSONL.

### Task 6: Action judge and final JSONL output (bun)

- **Target Files:** `scripts/judge_actions.ts`
- **Details:**
  - Args: `<facts.jsonl> <normalized_dir> <char_p1> <char_p2> <out.jsonl> [--p1-control classic|modern] [--p2-control ...]`.
  - Parse facts rows; group input events per player.
  - For each `action_fact`, pick candidate moves from the player's character normalized list:
    - match control command against input events near action start (lenient numpad motion subsequence + button match; support `>` chains, brackets).
    - rank by measured startup/total equality.
  - Emit final rows:
    - `frame` rows: `{"type":"frame","f":N,"p1":{"hp":..,"drive":..,"fm":".."},"p2":{...}}`
    - `action` rows: `{"type":"action","player":1,"move_id":"ryu.5LP","move_name":"...","input":{...},"meter":{...},"expected":{...},"outcome":"hit","hit_frame":..,"confidence":..}`
  - If no candidate: `move_id: null`, confidence low, outcome from fact.
- **Verification:** run on the probe output from Task 5; confirm hit action matches `ryu.5LP` (or correct Ken move depending on P1 character).
- `bunx tsc --noEmit` stays clean.

### Task 7: End-to-end check and documentation

- **Target Files:** `scanner-cpp/README.md` (brief section), plan status
- **Details:** document the new probe usage and JSONL output; note Tauri integration remains separate.
- **Verification:** `cmake --build build --config Debug --target test_frame_meter`; run probe + judge on real video range; `bunx tsc --noEmit`; `cargo check`.
