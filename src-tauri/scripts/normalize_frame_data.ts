#!/usr/bin/env bun
/**
 * Normalize scraped SF6 frame data (src-tauri/frame_data/*.json) into a
 * compact, integer-only form used by the action judge.
 *
 * Usage (from repository root):
 *   bun run src-tauri/scripts/normalize_frame_data.ts [--in <dir>] [--out <dir>]
 *
 * Rules (best effort):
 * - Strings become integers; `*` suffixes are stripped.
 * - active "A-B(seg, seg)" -> [A,B] plus segments [[a,b],...].
 * - total: from "N total frames" when present, otherwise active_end + recovery.
 *   (In SF6 the meter shows: startup-1 green, active magenta, recovery blue;
 *    total = green + active + recovery = active_end + recovery.)
 * - Moves without a usable startup, total, or with no command are dropped.
 */

import { readdirSync, readFileSync, mkdirSync, writeFileSync, statSync } from "node:fs";
import { join, resolve, basename } from "node:path";

type RawMove = {
  move_name?: string;
  command?: { classic?: string; modern?: string; modern_manual?: string };
  frame?: { startup?: string; active?: string; recovery?: string };
  hit?: string;
  block?: string;
  damage?: string;
  attribute?: string;
  drive_gauge?: { hit?: string; dguard?: string; punish?: string };
  sa_gauge_gain?: string;
  miscellaneous?: string;
};

type RawCharacter = {
  character_id?: string;
  character_name?: string;
  moves?: RawMove[];
};

type NormalizedMove = {
  id: string;
  name: string;
  command: { classic: string; modern: string; modern_manual: string };
  startup: number;
  active: [number, number] | null;
  active_segments: [number, number][];
  recovery: number | null;
  total: number;
  on_hit: number | null;
  on_block: number | null;
  damage: number | null;
  attack_type: string | null;
};

type NormalizedCharacter = {
  character: string;
  character_name: string;
  source_file: string;
  move_count: number;
  skipped_count: number;
  moves: NormalizedMove[];
};

const scriptDir = (import.meta as unknown as { dir?: string }).dir ?? process.cwd();
const projectRoot = resolve(scriptDir, "..", "..");

function argValue(name: string, fallback: string): string {
  const idx = process.argv.indexOf(name);
  if (idx >= 0 && idx + 1 < process.argv.length) return process.argv[idx + 1]!;
  return fallback;
}

const inDir = resolve(projectRoot, argValue("--in", "src-tauri/frame_data"));
const outDir = resolve(projectRoot, argValue("--out", "src-tauri/frame_data/normalized"));

function stripStars(s: string): string {
  return s.replace(/\*/g, "").trim();
}

function parseIntLoose(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  let s = stripStars(String(raw));
  if (!s) return null;
  // "6+0" style: sum the parts
  if (/^[+-]?\d+(\s*\+\s*[+-]?\d+)+$/.test(s)) {
    return s
      .split("+")
      .map((p) => parseInt(p.trim(), 10))
      .reduce((a, b) => a + b, 0);
  }
  const m = s.match(/^[+-]?\d+/);
  if (!m) return null;
  return parseInt(m[0].replace("+", ""), 10);
}

function parseStartup(raw: unknown): number | null {
  const n = parseIntLoose(raw);
  return n !== null && n > 0 ? n : null;
}

type ParsedActive = {
  range: [number, number] | null;
  segments: [number, number][];
  raw: string;
};

function parseActive(raw: unknown): ParsedActive {
  const rawStr = raw === null || raw === undefined ? "" : String(raw).trim();
  const s = stripStars(rawStr);
  if (!s) return { range: null, segments: [], raw: rawStr };

  // "14-24(14-16, 22-24)" or "[*2] 1-12" or "21-until landing"
  const main = s.match(/^(\d+)\s*-\s*(\d+)/);
  let range: [number, number] | null = null;
  if (main) {
    const a = parseInt(main[1], 10);
    const b = parseInt(main[2], 10);
    if (a > 0 && b >= a) range = [a, b];
  }

  const segments: [number, number][] = [];
  const paren = s.match(/\(([^)]*)\)/);
  if (paren) {
    for (const part of paren[1]!.split(",")) {
      const m = part.trim().match(/^(\d+)\s*-\s*(\d+)$/);
      if (m) {
        const a = parseInt(m[1], 10);
        const b = parseInt(m[2], 10);
        if (a > 0 && b >= a) segments.push([a, b]);
      }
    }
  }
  if (segments.length === 0 && range) segments.push(range);
  return { range, segments, raw: rawStr };
}

type ParsedRecovery = {
  recovery: number | null;
  totalFromText: number | null;
};

function parseRecovery(raw: unknown): ParsedRecovery {
  if (raw === null || raw === undefined) return { recovery: null, totalFromText: null };
  const s = stripStars(String(raw));
  if (!s) return { recovery: null, totalFromText: null };

  const totalMatch = s.match(/(\d+)\s*total\s*frames?/i);
  const totalFromText = totalMatch ? parseInt(totalMatch[1], 10) : null;

  // "7", "43", "31+17 frame(s) after landing" -> not a normal recovery value;
  // only accept a leading integer when the string is a plain frame count.
  if (/^\d+$/.test(s)) {
    return { recovery: parseInt(s, 10), totalFromText };
  }
  return { recovery: null, totalFromText };
}

function slugify(s: string): string {
  return s
    .trim()
    .replace(/\s+/g, "_")
    .replace(/[^A-Za-z0-9_+\-[\]>]/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_|_$/g, "");
}

function normalizeFile(file: string): { character: NormalizedCharacter; skippedReasons: Record<string, number> } {
  const full = join(inDir, file);
  const raw = JSON.parse(readFileSync(full, "utf8")) as RawCharacter;
  const character = (raw.character_id || basename(file, ".json")).trim();
  const characterName = (raw.character_name || character).trim();
  const movesIn = Array.isArray(raw.moves) ? raw.moves : [];

  const skippedReasons: Record<string, number> = {};
  const skip = (why: string) => {
    skippedReasons[why] = (skippedReasons[why] || 0) + 1;
  };

  const moves: NormalizedMove[] = [];
  const usedIds = new Map<string, number>();

  for (const m of movesIn) {
    const name = (m.move_name || "").trim();
    const frame = m.frame || {};
    const startup = parseStartup(frame.startup);
    if (startup === null) {
      skip("no_startup");
      continue;
    }
    const active = parseActive(frame.active);
    const rec = parseRecovery(frame.recovery);

    let total: number | null = null;
    let recovery: number | null = rec.recovery;

    if (rec.totalFromText !== null) {
      total = rec.totalFromText;
      if (recovery === null && active.range) {
        const guess = total - active.range[1];
        if (guess >= 0) recovery = guess;
      }
    } else if (recovery !== null && active.range) {
      total = active.range[1] + recovery;
    } else if (recovery !== null && active.range === null && active.raw === "") {
      // No active frames listed (e.g. pure recovery moves): skip because total is unknown.
      skip("no_active_or_total");
      continue;
    }

    if (total === null || total <= 0) {
      skip("no_total");
      continue;
    }

    const command = {
      classic: (m.command?.classic || "").trim(),
      modern: (m.command?.modern || "").trim(),
      modern_manual: (m.command?.modern_manual || "").trim(),
    };

    const cmdKey = command.classic || command.modern || command.modern_manual || name;
    const baseId = `${character}.${slugify(cmdKey) || "move"}`;
    const n = (usedIds.get(baseId) || 0) + 1;
    usedIds.set(baseId, n);
    const id = n === 1 ? baseId : `${baseId}_${n}`;

    moves.push({
      id,
      name: name || command.classic || command.modern || id,
      command,
      startup,
      active: active.range,
      active_segments: active.segments,
      recovery,
      total,
      on_hit: parseIntLoose(m.hit),
      on_block: parseIntLoose(m.block),
      damage: parseIntLoose(m.damage),
      attack_type: (m.attribute || "").trim() || null,
    });
  }

  return {
    character: {
      character,
      character_name: characterName,
      source_file: file,
      move_count: moves.length,
      skipped_count: movesIn.length - moves.length,
      moves,
    },
    skippedReasons,
  };
}

function main() {
  mkdirSync(outDir, { recursive: true });
  const files = readdirSync(inDir)
    .filter((f) => f.toLowerCase().endsWith(".json") && statSync(join(inDir, f)).isFile())
    .sort();

  const reportFiles: Record<string, unknown>[] = [];
  let totalMoves = 0;
  let totalKept = 0;
  let totalSkipped = 0;

  for (const file of files) {
    const { character, skippedReasons } = normalizeFile(file);
    totalMoves += character.move_count + character.skipped_count;
    totalKept += character.move_count;
    totalSkipped += character.skipped_count;

    const outPath = join(outDir, `${character.character}.json`);
    writeFileSync(outPath, JSON.stringify(character, null, 2) + "\n", "utf8");
    reportFiles.push({
      source_file: file,
      character: character.character,
      character_name: character.character_name,
      kept: character.move_count,
      skipped: character.skipped_count,
      skipped_reasons: skippedReasons,
    });
    console.log(
      `${file.padEnd(20)} -> ${character.character}.json  kept=${character.move_count} skipped=${character.skipped_count}` +
        (Object.keys(skippedReasons).length ? ` (${JSON.stringify(skippedReasons)})` : "")
    );
  }

  const report = {
    generated_at: new Date().toISOString(),
    input_dir: inDir,
    output_dir: outDir,
    total_moves: totalMoves,
    kept: totalKept,
    skipped: totalSkipped,
    files: reportFiles,
  };
  writeFileSync(join(outDir, "_report.json"), JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(`\nTotal: ${totalMoves} moves, kept ${totalKept}, skipped ${totalSkipped}`);
  console.log(`Output: ${outDir}`);
}

main();
