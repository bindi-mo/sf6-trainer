#!/usr/bin/env bun
/**
 * Judge measured frame-meter actions against normalized frame data and write
 * the final JSONL (frame rows + action rows).
 *
 * Usage (from repository root):
 *   bun run src-tauri/scripts/judge_actions.ts <facts.jsonl> <normalized_dir> <char_p1> <char_p2> <out.jsonl> \
 *       [--p1-control classic|modern] [--p2-control classic|modern]
 *
 * The probe (test_frame_meter) produces facts; this script only matches moves
 * and adds move_id / expected frame data / confidence. Outcome comes from the
 * fact unless no action can be matched (then it is still kept).
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

type ControlType = "classic" | "modern";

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
  moves: NormalizedMove[];
};

type FactsFrame = {
  type: "frame";
  f: number;
  p1: { hp: number; drive: number; fm: string; bar: string };
  p2: { hp: number; drive: number; fm: string; bar: string };
  panel?: { p1: number; p2: number; p1c: number; p2c: number };
};

type FactsInput = {
  type: "input";
  player: "P1" | "P2";
  start: number;
  end: number;
  hold: number;
  directions: string[];
  buttons: string[];
};

type FactsAction = {
  type: "action_fact";
  player: 1 | 2;
  start: number;
  end: number;
  active_start: number;
  active_end: number;
  measured: { startup: number; active: number; recovery: number; total: number };
  outcome: string;
  hit_frame: number;
  opp_state_at_hit: string;
  confidence: number;
};

type FactRow = FactsFrame | FactsInput | FactsAction;

type MatchedSegment = {
  input: FactsInput;
  index: number;
};

function parseArgs(argv: string[]) {
  const positional: string[] = [];
  let p1Control: ControlType = "classic";
  let p2Control: ControlType = "classic";
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--p1-control") p1Control = (argv[++i] as ControlType) || "classic";
    else if (a === "--p2-control") p2Control = (argv[++i] as ControlType) || "classic";
    else positional.push(a);
  }
  return { positional, p1Control, p2Control };
}

function loadCharacter(dir: string, character: string): NormalizedCharacter {
  const candidates = [
    join(dir, `${character}.json`),
    join(dir, `${character.replace(/\s+/g, "_")}.json`),
  ];
  for (const p of candidates) {
    try {
      return JSON.parse(readFileSync(p, "utf8")) as NormalizedCharacter;
    } catch {
      /* try next */
    }
  }
  throw new Error(`Normalized character file not found for '${character}' in ${dir}`);
}

// ---------------------------------------------------------------------------
// Command matching
// ---------------------------------------------------------------------------

const PUNCHES = new Set(["LP", "MP", "HP"]);
const KICKS = new Set(["LK", "MK", "HK"]);

type ParsedSegment = {
  raw: string;
  motions: string[]; // single numpad digits, e.g. "236" -> ["2","3","6"]
  flexPunch: number; // generic P count
  flexKick: number; // generic K count
  exact: string[]; // required exact button labels
  optionalButtons: string[]; // e.g. A / AUTO
};

function parseSegment(rawIn: string): ParsedSegment | null {
  // Remove charge / full markers that have no button meaning.
  let raw = rawIn.trim();
  raw = raw.replace(/\((?:CHG|FULL)\)/gi, "");
  raw = raw.replace(/\[FULL(?:\+FULL)*\]/gi, "");
  if (!raw) return null;

  const motions: string[] = [];
  for (const ch of raw) {
    if (ch >= "0" && ch <= "9") motions.push(ch);
  }

  const tokenSource = raw.replace(/[^A-Za-z+]/g, " ").replace(/\+/g, " ");
  const tokens = tokenSource
    .split(/\s+/)
    .map((t) => t.toUpperCase())
    .filter((t) => t.length > 0 && t !== "CHG" && t !== "FULL");

  let flexPunch = 0;
  let flexKick = 0;
  const exact: string[] = [];
  const optionalButtons: string[] = [];

  for (const t of tokens) {
    if (t === "P") flexPunch++;
    else if (t === "K") flexKick++;
    else if (t === "A" || t === "AUTO") optionalButtons.push("AUTO");
    else if (t === "FULL") continue;
    else exact.push(t);
  }

  return { raw: rawIn, motions, flexPunch, flexKick, exact, optionalButtons };
}

function eventButtons(e: FactsInput): string[] {
  return e.buttons.map((b) => b.toUpperCase());
}

function buttonsMatch(seg: ParsedSegment, e: FactsInput): boolean {
  const btns = eventButtons(e);
  const set = new Set(btns);
  for (const req of seg.exact) {
    if (set.has(req)) continue;
    // Modern "A+SP" might be reported as AUTO + SP or just SP; exact SP still must be present.
    // Classic "A" never appears in exact.
    return false;
  }
  if (seg.flexPunch > 0) {
    let count = 0;
    for (const b of btns) if (PUNCHES.has(b)) count++;
    if (count < seg.flexPunch) return false;
  }
  if (seg.flexKick > 0) {
    let count = 0;
    for (const b of btns) if (KICKS.has(b)) count++;
    if (count < seg.flexKick) return false;
  }
  // Optional AUTO: if required list is empty and optional AUTO only, require at least one button.
  if (seg.exact.length === 0 && seg.flexPunch === 0 && seg.flexKick === 0) {
    if (seg.optionalButtons.length > 0 && btns.length === 0) return false;
  }
  return true;
}

function directionSequence(events: FactsInput[], uptoIndex: number, lookback = 16): string[] {
  const out: string[] = [];
  const from = Math.max(0, uptoIndex - lookback);
  for (let i = from; i <= uptoIndex; i++) {
    const ev = events[i]!;
    for (const d of ev.directions) out.push(d);
  }
  return out;
}

function isSubsequence(needle: string[], haystack: string[]): boolean {
  if (needle.length === 0) return true;
  let j = 0;
  for (const h of haystack) {
    if (h === needle[j]) {
      j++;
      if (j === needle.length) return true;
    }
  }
  return false;
}

/**
 * Lenient motion match: the required digits must appear as a subsequence in
 * the recent direction history ending at the candidate event (or any event
 * within the match window for direction-only commands).
 */
function motionMatches(seg: ParsedSegment, events: FactsInput[], candIdx: number): boolean {
  if (seg.motions.length === 0) return true;
  const dirs = directionSequence(events, candIdx, 24);
  return isSubsequence(seg.motions, dirs);
}

function hasAnyButton(e: FactsInput): boolean {
  return e.buttons.length > 0;
}

function matchSegment(
  seg: ParsedSegment,
  events: FactsInput[],
  minStart: number,
  maxStart: number,
  startIndex: number
): MatchedSegment | null {
  const requiresButtons = seg.exact.length > 0 || seg.flexPunch > 0 || seg.flexKick > 0 || seg.optionalButtons.length > 0;
  const requiresMotion = seg.motions.length > 0;

  for (let i = Math.max(0, startIndex); i < events.length; i++) {
    const ev = events[i]!;
    if (ev.start < minStart) continue;
    if (ev.start > maxStart) break;
    if (requiresButtons) {
      if (!hasAnyButton(ev) || !buttonsMatch(seg, ev)) continue;
      if (!motionMatches(seg, events, i)) continue;
      return { input: ev, index: i };
    }
    if (requiresMotion) {
      if (!motionMatches(seg, events, i)) continue;
      // For direction-only commands (dash "66", command normal "6"), require
      // the last motion digit on this event (or at the end of the sequence).
      const last = seg.motions[seg.motions.length - 1]!;
      if (!ev.directions.includes(last)) continue;
      return { input: ev, index: i };
    }
  }
  return null;
}

type CommandMatch = {
  ok: boolean;
  matchedSegments: MatchedSegment[];
};

function matchCommand(cmdRaw: string, events: FactsInput[], actionStart: number): CommandMatch {
  const cmd = cmdRaw.trim();
  if (!cmd) return { ok: false, matchedSegments: [] };
  const rawSegments = cmd.split(">").map((s) => s.trim()).filter(Boolean);
  const segments = rawSegments.map(parseSegment).filter((s): s is ParsedSegment => s !== null);
  if (segments.length === 0 || segments.length !== rawSegments.length) {
    return { ok: false, matchedSegments: [] };
  }

  // First input must be pressed shortly before/at the action start.
  let minStart = actionStart - 24;
  let maxStart = actionStart + 6;
  let searchFrom = 0;
  const matched: MatchedSegment[] = [];

  for (let s = 0; s < segments.length; s++) {
    const seg = segments[s]!;
    const hit = matchSegment(seg, events, minStart, maxStart, searchFrom);
    if (!hit) return { ok: false, matchedSegments: [] };
    matched.push(hit);
    searchFrom = hit.index + 1;
    // Following segments (target combos / strings) may happen later in the action.
    minStart = hit.input.end + 1;
    maxStart = actionStart + 90;
  }

  return { ok: true, matchedSegments: matched };
}

function inputSpan(events: FactsInput[], start: number, end: number): FactsInput[] {
  return events.filter((e) => e.end >= start && e.start <= end);
}

type MatchResult = {
  move: NormalizedMove | null;
  confidence: number;
  matched: MatchedSegment[];
  reason: string;
};

function matchMove(
  action: FactsAction,
  moves: NormalizedMove[],
  events: FactsInput[],
  control: ControlType
): MatchResult {
  const measured = action.measured;
  const cmdField = (m: NormalizedMove) => (control === "modern" ? m.command.modern : m.command.classic);

  // Primary: command matches near the action start.
  const cands: Array<{
    move: NormalizedMove;
    cmdScore: number;
    conf: number;
    matched: MatchedSegment[];
  }> = [];

  for (const m of moves) {
    const cmd = cmdField(m);
    if (!cmd) continue;
    const cm = matchCommand(cmd, events, action.start);
    if (!cm.ok) continue;

    let frameScore = 0;
    let exactCount = 0;
    if (m.startup === measured.startup) {
      frameScore += 0.5;
      exactCount++;
    } else if (Math.abs(m.startup - measured.startup) <= 1) {
      frameScore += 0.15;
    }
    if (m.total === measured.total) {
      frameScore += 0.5;
      exactCount++;
    } else if (Math.abs(m.total - measured.total) <= 1) {
      frameScore += 0.15;
    }

    const conf = Math.min(0.99, 0.45 + 0.25 * frameScore + (exactCount === 2 ? 0.25 : 0));
    cands.push({ move: m, cmdScore: 1, conf, matched: cm.matchedSegments });
  }

  if (cands.length > 0) {
    cands.sort((a, b) => {
      if (b.conf !== a.conf) return b.conf - a.conf;
      return a.move.id.localeCompare(b.move.id);
    });
    const best = cands[0]!;
    const tied = cands.filter((c) => Math.abs(c.conf - best.conf) < 1e-9).length;
    const conf = tied > 1 ? Math.max(0.4, best.conf - 0.15) : best.conf;
    return {
      move: best.move,
      confidence: Math.round(conf * 100) / 100,
      matched: best.matched,
      reason: "command+frames",
    };
  }

  // Fallback: frame data only. Accept only a unique exact (startup,total) match.
  const byFrames = moves.filter((m) => m.startup === measured.startup && m.total === measured.total);
  if (byFrames.length === 1) {
    const m = byFrames[0]!;
    const related = inputSpan(events, action.start - 8, action.start + 6).filter((e) => e.buttons.length > 0);
    const matched = related.length ? [{ input: related[related.length - 1]!, index: events.indexOf(related[related.length - 1]!) }] : [];
    return {
      move: m,
      confidence: 0.35,
      matched,
      reason: "frames-only",
    };
  }

  return { move: null, confidence: 0, matched: [], reason: "no-match" };
}

function describeInput(matched: MatchedSegment[]): { start: number | null; end: number | null; raw: string } {
  if (matched.length === 0) return { start: null, end: null, raw: "" };
  let start = matched[0]!.input.start;
  let end = matched[0]!.input.end;
  const parts: string[] = [];
  for (const m of matched) {
    start = Math.min(start, m.input.start);
    end = Math.max(end, m.input.end);
    const dir = m.input.directions.length ? m.input.directions.join("+") : "";
    const btn = m.input.buttons.length ? m.input.buttons.join("+") : "";
    parts.push([dir, btn].filter(Boolean).join(" "));
  }
  return { start, end, raw: parts.join(" > ") };
}

function main() {
  const { positional, p1Control, p2Control } = parseArgs(process.argv.slice(2));
  if (positional.length < 5) {
    console.error(
      "Usage: bun run src-tauri/scripts/judge_actions.ts <facts.jsonl> <normalized_dir> <char_p1> <char_p2> <out.jsonl> [--p1-control classic|modern] [--p2-control classic|modern]"
    );
    process.exit(1);
  }
  const [factsPath, normDir, charP1, charP2, outPath] = positional as [string, string, string, string, string];

  const rows: FactRow[] = readFileSync(factsPath, "utf8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l) as FactRow);

  const frames = rows.filter((r): r is FactsFrame => r.type === "frame");
  const inputs = rows.filter((r): r is FactsInput => r.type === "input");
  const actions = rows.filter((r): r is FactsAction => r.type === "action_fact");

  const p1Char = loadCharacter(normDir, charP1);
  const p2Char = loadCharacter(normDir, charP2);

  const inputsByPlayer: Record<"P1" | "P2", FactsInput[]> = { P1: [], P2: [] };
  for (const e of inputs) inputsByPlayer[e.player].push(e);
  for (const k of ["P1", "P2"] as const) inputsByPlayer[k].sort((a, b) => a.start - b.start || a.end - b.end);

  const lines: string[] = [];

  for (const fr of frames) {
    lines.push(
      JSON.stringify({
        type: "frame",
        f: fr.f,
        p1: { hp: fr.p1.hp, drive: fr.p1.drive, fm: fr.p1.fm },
        p2: { hp: fr.p2.hp, drive: fr.p2.drive, fm: fr.p2.fm },
        ...(fr.panel ? { panel: fr.panel } : {}),
      })
    );
  }

  let matchedCount = 0;
  const actionRows = actions
    .slice()
    .sort((a, b) => a.start - b.start || a.player - b.player);

  for (const act of actionRows) {
    const playerKey = act.player === 1 ? "P1" : "P2";
    const control = act.player === 1 ? p1Control : p2Control;
    const character = act.player === 1 ? p1Char : p2Char;
    const events = inputsByPlayer[playerKey];

    const res = matchMove(act, character.moves, events, control);
    const inputInfo = describeInput(res.matched);
    if (res.move) matchedCount++;

    const expected = res.move
      ? {
          startup: res.move.startup,
          active: res.move.active,
          recovery: res.move.recovery,
          total: res.move.total,
          on_hit: res.move.on_hit,
          on_block: res.move.on_block,
        }
      : null;

    lines.push(
      JSON.stringify({
        type: "action",
        player: act.player,
        move_id: res.move?.id ?? null,
        move_name: res.move?.name ?? null,
        input: {
          start: inputInfo.start ?? act.start,
          end: inputInfo.end ?? act.end,
          raw: inputInfo.raw,
        },
        meter: {
          startup: act.measured.startup,
          active: act.measured.active,
          recovery: act.measured.recovery,
          total: act.measured.total,
          advantage: null,
        },
        expected,
        outcome: act.outcome,
        hit_frame: act.hit_frame >= 0 ? act.hit_frame : null,
        confidence: Math.min(0.99, Math.round((res.move ? res.confidence : 0.1) * 100) / 100),
        match_reason: res.reason,
        fact_confidence: act.confidence,
      })
    );
  }

  const resolved = resolve(outPath);
  mkdirSync(dirname(resolved), { recursive: true });
  writeFileSync(resolved, lines.join("\n") + "\n", "utf8");

  console.log(
    `[Judge] frames=${frames.length} actions=${actions.length} matched=${matchedCount}/${actions.length} -> ${resolved}`
  );
}

if (import.meta.main) {
  main();
}

export { matchCommand, matchMove, parseSegment };
