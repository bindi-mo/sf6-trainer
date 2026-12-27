# src-tauri/scripts

Helper scripts for frame data and scanner output processing.

This folder contains:

| File | Purpose |
|------|---------|
| `normalize_frame_data.ts` | Convert scraped frame data into compact normalized JSON |
| `judge_actions.ts` | Match measured actions to normalized moves and write final JSONL |
| `sf6_frame_data_processor.py` | Scrape / convert official SF6 frame data |
| `extract_templates.py` | Extract UI templates |
| `download_controller_images.py` | Download controller images |

---

## `judge_actions.ts`

`judge_actions.ts` is a Bun script that **takes the measured facts produced by the
scanner probe and matches them against normalized frame data to produce the final
result**. It is not part of the DLL; it belongs to the shared judging layer outside
the scanner.

### What it does

The JSONL written by `test_frame_meter.exe` only contains measured facts. It does
not know the `move_id` or the expected frame data. This script:

1. Reads `facts.jsonl`
   - `frame` rows: HP/Drive, frame meter state, center panel Damage / Combo Damage
   - `input` rows: input history events
   - `action_fact` rows: measured startup/active/recovery/total and outcome
2. Reads normalized frame data `src-tauri/frame_data/normalized/<character>.json`
3. For each `action_fact`, matches a move using:
   - inputs near the action start (`LP`, `2MK`, `236HP`, `623HK`, ...)
   - measured `startup` / `total` frame data
   - calculated `confidence`
4. Writes the final JSONL:
   - `frame` rows: per-frame state
   - `action` rows: `move_id` / `move_name` / `input` / `meter` (measured) /
     `expected` (normalized) / `outcome` / `hit_frame` / `confidence`

### When to use it

Use `judge_actions.ts` **after a video scan has finished**, as a post-processing
step. It is not used per-frame or in real time while decoding the video.

```
1. Normalize frame data (only when frame data changes)
   bun run src-tauri/scripts/normalize_frame_data.ts
        |
2. Measure a video range with the probe
   test_frame_meter.exe ... <facts.jsonl>
        |
3. Match measured actions against frame data (run judge here)
   bun run src-tauri/scripts/judge_actions.ts <facts.jsonl> ... <result.jsonl>
```

When you edit the frame data JSON under `src-tauri/frame_data/*.json`, re-run
step 1 and step 3. The DLL does not need to be rebuilt.

### When you do not need it

- If you only want to check decoding or meter reading, the `facts.jsonl` from
  `test_frame_meter` is enough.
- It is not called inside the per-frame scanner callback. When this is later
  integrated into the Tauri app, the same matching logic should run after the
  scan completes.

In short: run it **when you want to turn measured video facts into final results
by linking them to the editable move data table**.

### Command example (from repository root)

```powershell
bun run src-tauri/scripts/judge_actions.ts `
  <facts.jsonl> `
  src-tauri\frame_data\normalized `
  ken aki `
  results\match.jsonl `
  --p1-control classic --p2-control modern
```

---

## `normalize_frame_data.ts`

Reads `src-tauri/frame_data/*.json` and writes integer-only
`src-tauri/frame_data/normalized/*.json` plus `_report.json`.

Rules (best effort):

- Numeric strings become integers (`*` suffixes stripped).
- `active` `"A-B(seg, seg)"` becomes `[A, B]` plus `active_segments`.
- `total` comes from `"N total frames"` when present, otherwise
  `active_end + recovery` (the in-game 全体 value).
- `id` is `<character>.<command or name>` made unique.
- Moves with no usable startup/total are skipped and counted in `_report.json`.

```powershell
bun run src-tauri/scripts/normalize_frame_data.ts
# or with explicit directories:
bun run src-tauri/scripts/normalize_frame_data.ts --in src-tauri/frame_data --out src-tauri/frame_data/normalized
```

---

## Full verification flow

From the repository root:

```powershell
# 1. Normalize frame data (only when it changed)
bun run src-tauri/scripts/normalize_frame_data.ts

# 2. Run the C++ probe on a video range
cd scanner-cpp
.\build\Debug\test_frame_meter.exe ..\src-tauri\templates "<video.mkv>" 3000 3150 "$env:TEMP\facts.jsonl" classic modern

# 3. Judge actions and write final JSONL
bun run ..\src-tauri\scripts\judge_actions.ts "$env:TEMP\facts.jsonl" ..\src-tauri\frame_data\normalized ken aki "$env:TEMP\result.jsonl" --p1-control classic --p2-control modern
```
