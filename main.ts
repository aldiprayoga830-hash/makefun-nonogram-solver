// Nonogram solver in three deterministic phases per puzzle:
//   1. Exact line solving: a per-line placement DP (forward/backward
//      reachability over block placements) iterated to a fixpoint.
//   2. Depth-first search with propagation, branching on the first unknown
//      cell of the line with the fewest unknowns.
//   3. A fixed-seed stochastic local search over row placements (rows always
//      satisfy their clues; the energy is the sum of column run-edit
//      distances), for the dense random puzzles where exact search stalls.
// Every phase is budgeted by deterministic counters (line solves, moves),
// never by the clock, and every result is verified against all clues before
// it is used, so two executions always produce byte-identical output and an
// unsolved puzzle still yields a format-valid grid.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic per-puzzle budget for the exact phases, in line-solve units,
// scaled by puzzle area in solvePuzzle.
let workLeft = 0;

// ---------------------------------------------------------------------------
// Line solving.
//
// For one line (cells of UNKNOWN/EMPTY/FILLED, clues = block lengths), compute
// the cells filled in every consistent placement and the cells empty in every
// consistent placement, via forward/backward DP over block placements.
// Returns null on contradiction, else { fill, empty } Uint8Arrays over the line.
// ---------------------------------------------------------------------------
function solveLine(cells, clues) {
  const n = cells.length;
  const k = clues.length;
  const stride = k + 1;
  const size = (n + 1) * stride;

  const fillPref = new Int32Array(n + 1);
  const emptyPref = new Int32Array(n + 1);
  let unknowns = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    fillPref[i + 1] = fillPref[i] + (c === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (c === EMPTY ? 1 : 0);
    if (c === UNKNOWN) unknowns++;
  }
  const rangeHasEmpty = (a, b) => emptyPref[b] - emptyPref[a] > 0;

  const placementOk = (b, s) => {
    const L = clues[b];
    if (s + L > n || rangeHasEmpty(s, s + L)) return false;
    return s + L >= n || cells[s + L] !== FILLED;
  };
  const afterBlock = (b, s) => {
    const e = s + clues[b];
    return e >= n ? n : e + 1;
  };

  // F[p][b]: prefix [0, p) consistent with the first b blocks, p a boundary.
  const F = new Uint8Array(size);
  F[0] = 1;
  for (let p = 0; p <= n; p++) {
    const rowBase = p * stride;
    for (let b = 0; b < k; b++) {
      if (!F[rowBase + b]) continue;
      const L = clues[b];
      for (let s = p; s + L <= n; s++) {
        if (s > p && cells[s - 1] === FILLED) break;
        if (placementOk(b, s)) F[afterBlock(b, s) * stride + b + 1] = 1;
      }
    }
  }
  // F2[p][b]: F closed under gap extension.
  const F2 = new Uint8Array(size);
  for (let b = 0; b <= k; b++) {
    F2[b] = F[b];
    for (let p = 1; p <= n; p++) {
      F2[p * stride + b] =
        F[p * stride + b] || (F2[(p - 1) * stride + b] && cells[p - 1] !== FILLED) ? 1 : 0;
    }
  }
  if (!F2[n * stride + k]) return null;
  if (unknowns === 0) return { fill: new Uint8Array(n), empty: new Uint8Array(n) };

  // B[p][b]: suffix [p, n) consistent with blocks b..k-1, p a boundary.
  const B = new Uint8Array(size);
  B[n * stride + k] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const rowBase = p * stride;
    const nextBase = (p + 1) * stride;
    for (let b = 0; b <= k; b++) {
      let ok = 0;
      if (cells[p] !== FILLED && B[nextBase + b]) ok = 1;
      else if (b < k && placementOk(b, p) && B[afterBlock(b, p) * stride + b + 1]) ok = 1;
      B[rowBase + b] = ok;
    }
  }

  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let j = 0; j < n; j++) {
    if (cells[j] === FILLED) { canFill[j] = 1; continue; }
    for (let b = 0; b <= k; b++) {
      // (a) Cell j extends a gap run: the prefix [0, j) parses with b blocks
      // and the suffix [j+1, n) parses with blocks b..k-1.
      if (F2[j * stride + b] && B[(j + 1) * stride + b]) { canEmpty[j] = 1; break; }
      // (b) Cell j is the separator right after block b-1, which ends at j.
      if (b >= 1) {
        const s = j - clues[b - 1];
        if (s >= 0 && F2[s * stride + b - 1] && !rangeHasEmpty(s, j) &&
            B[(j + 1) * stride + b]) {
          canEmpty[j] = 1;
          break;
        }
      }
    }
  }
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      if (!F2[s * stride + b] || !placementOk(b, s) || !B[afterBlock(b, s) * stride + b + 1]) continue;
      canFill.fill(1, s, s + L);
    }
  }
  const fill = new Uint8Array(n);
  const empty = new Uint8Array(n);
  for (let j = 0; j < n; j++) {
    if (cells[j] === UNKNOWN) {
      if (canFill[j] && !canEmpty[j]) fill[j] = 1;
      else if (canEmpty[j] && !canFill[j]) empty[j] = 1;
    }
  }
  return { fill, empty };
}

// ---------------------------------------------------------------------------
// Puzzle state and propagation.
// ---------------------------------------------------------------------------
class Puzzle {
  constructor(width, height, rowClues, colClues) {
    this.w = width;
    this.h = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(width * height).fill(UNKNOWN);
    this.buf = new Int8Array(Math.max(width, height));
  }

  clone() {
    const p = new Puzzle(this.w, this.h, this.rowClues, this.colClues);
    p.grid.set(this.grid);
    return p;
  }

  // Line solving to a fixpoint. dirtyRows/dirtyCols limit the initial queue
  // (null = every line). Returns false on contradiction. If the work budget
  // runs out mid-propagation the partial state is kept and true is returned.
  propagate(dirtyRows, dirtyCols) {
    const { w, h, grid, buf } = this;
    const rowDirty = new Uint8Array(h);
    const colDirty = new Uint8Array(w);
    if (dirtyRows === null) rowDirty.fill(1);
    else for (const r of dirtyRows) rowDirty[r] = 1;
    if (dirtyCols === null) colDirty.fill(1);
    else for (const c of dirtyCols) colDirty[c] = 1;
    let pending = true;
    while (pending) {
      pending = false;
      for (let r = 0; r < h; r++) {
        if (!rowDirty[r]) continue;
        rowDirty[r] = 0;
        pending = true;
        if (--workLeft < 0) return true;
        for (let c = 0; c < w; c++) buf[c] = grid[r * w + c];
        const res = solveLine(buf.subarray(0, w), this.rowClues[r]);
        if (!res) return false;
        for (let c = 0; c < w; c++) {
          if (buf[c] !== UNKNOWN) continue;
          if (res.fill[c]) { grid[r * w + c] = FILLED; colDirty[c] = 1; }
          else if (res.empty[c]) { grid[r * w + c] = EMPTY; colDirty[c] = 1; }
        }
      }
      for (let c = 0; c < w; c++) {
        if (!colDirty[c]) continue;
        colDirty[c] = 0;
        pending = true;
        if (--workLeft < 0) return true;
        for (let r = 0; r < h; r++) buf[r] = grid[r * w + c];
        const res = solveLine(buf.subarray(0, h), this.colClues[c]);
        if (!res) return false;
        for (let r = 0; r < h; r++) {
          if (buf[r] !== UNKNOWN) continue;
          if (res.fill[r]) { grid[r * w + c] = FILLED; rowDirty[r] = 1; }
          else if (res.empty[r]) { grid[r * w + c] = EMPTY; rowDirty[r] = 1; }
        }
      }
    }
    return true;
  }

  isSolved() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }
}

// The branch cell: the first unknown cell of the line (rows first, then
// columns) with the fewest unknown cells. -1 when no cell is unknown.
function branchCell(puzzle) {
  const { w, h, grid } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let r = 0; r < h; r++) {
    let n = 0;
    let first = -1;
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === UNKNOWN) { n++; if (first < 0) first = r * w + c; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let c = 0; c < w; c++) {
    let n = 0;
    let first = -1;
    for (let r = 0; r < h; r++) {
      if (grid[r * w + c] === UNKNOWN) { n++; if (first < 0) first = r * w + c; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search with propagation. Deterministic branch order
// (FILLED, then EMPTY) and the shared per-puzzle work budget.
function search(puzzle) {
  if (!puzzle.propagate(null, null)) return null;
  if (puzzle.isSolved()) return puzzle;
  if (workLeft <= 0) return null;
  const cell = branchCell(puzzle);
  if (cell < 0) return null;
  for (const value of [FILLED, EMPTY]) {
    const child = puzzle.clone();
    child.grid[cell] = value;
    const solved = search(child);
    if (solved) return solved;
    if (workLeft <= 0) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Stochastic local search (deterministic, fixed-seed PRNG).
//
// Every row always satisfies its own clue (a placement is gaps + blocks);
// the energy is the sum over columns of the edit distance between the
// column's run list and its clue (substitute |ri - ci|, delete a run for ri,
// insert a clue for ci), which is 0 exactly when every column matches. A move
// transfers one unit of gap between neighbouring gaps of one row, changing
// exactly two cells, so the energy delta touches exactly two columns. Moves
// are proposed at random and directed at bad columns, accepted by a
// temperature schedule, with restarts from the best layout seen. All
// randomness comes from the seeded PRNG and the budget is a move counter.
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function columnError(runs, clues) {
  const m = runs.length;
  const k = clues.length;
  let prev = new Int32Array(k + 1);
  let cur = new Int32Array(k + 1);
  for (let j = 1; j <= k; j++) prev[j] = prev[j - 1] + clues[j - 1];
  for (let i = 1; i <= m; i++) {
    cur[0] = prev[0] + runs[i - 1];
    for (let j = 1; j <= k; j++) {
      const del = prev[j] + runs[i - 1];
      const ins = cur[j - 1] + clues[j - 1];
      const sub = prev[j - 1] + Math.abs(runs[i - 1] - clues[j - 1]);
      cur[j] = Math.min(del, ins, sub);
    }
    [prev, cur] = [cur, prev];
  }
  return prev[k];
}

function solveByAnnealing(puzzle, seed, moveCap) {
  const { w, h } = puzzle;
  const rand = mulberry32(seed);
  const grid = new Uint8Array(w * h);
  const rowGaps = [];
  const rowStarts = [];
  const rebuildRowStarts = (r) => {
    const clues = puzzle.rowClues[r];
    const gaps = rowGaps[r];
    const starts = rowStarts[r];
    let pos = 0;
    for (let b = 0; b < clues.length; b++) {
      pos += gaps[b];
      starts[b] = pos;
      pos += clues[b];
    }
  };
  const rebuildRow = (r) => {
    const clues = puzzle.rowClues[r];
    const gaps = rowGaps[r];
    let pos = 0;
    for (let c = 0; c < w; c++) grid[r * w + c] = EMPTY;
    for (let b = 0; b < clues.length; b++) {
      pos += gaps[b];
      for (let c = pos; c < pos + clues[b]; c++) grid[r * w + c] = FILLED;
      pos += clues[b];
    }
    rebuildRowStarts(r);
  };
  for (let r = 0; r < h; r++) {
    const clues = puzzle.rowClues[r];
    const k = clues.length;
    const filledSum = clues.reduce((a, b) => a + b, 0);
    const slack = w - filledSum - Math.max(0, k - 1);
    const gaps = new Int32Array(k + 1);
    if (k > 0) {
      const base = Math.floor(slack / (k + 1));
      let rem = slack - base * (k + 1);
      for (let i = 0; i <= k; i++) {
        gaps[i] = base + (rem-- > 0 ? 1 : 0) + (i > 0 && i < k ? 1 : 0);
      }
    }
    rowGaps.push(gaps);
    rowStarts.push(new Int32Array(k));
    rebuildRow(r);
  }
  const colErr = new Int32Array(w);
  const runsBuf = new Int32Array(h);
  const errOfColumn = (c) => {
    let m = 0;
    let run = 0;
    for (let r = 0; r < h; r++) {
      if (grid[r * w + c] === FILLED) run++;
      else if (run > 0) { runsBuf[m++] = run; run = 0; }
    }
    if (run > 0) runsBuf[m++] = run;
    return columnError(runsBuf.subarray(0, m), puzzle.colClues[c]);
  };
  let totalErr = 0;
  for (let c = 0; c < w; c++) { colErr[c] = errOfColumn(c); totalErr += colErr[c]; }
  const movable = [];
  for (let r = 0; r < h; r++) if (puzzle.rowClues[r].length > 0) movable.push(r);
  if (totalErr === 0 || movable.length === 0) {
    return totalErr === 0 ? finishAnnealed(puzzle, grid) : null;
  }

  const evalTransfer = (r, from, dir) => {
    const clues = puzzle.rowClues[r];
    const k = clues.length;
    const gaps = rowGaps[r];
    const minGap = from > 0 && from < k ? 1 : 0;
    if (gaps[from] <= minGap) return null;
    const to = from + dir;
    if (to < 0 || to > k) return null;
    const blockIdx = dir === 1 ? from : from - 1;
    if (blockIdx < 0 || blockIdx >= k) return null;
    const start = rowStarts[r][blockIdx];
    const len = clues[blockIdx];
    // dir === 1: block `from` shifts left by one (gap `from` shrinks).
    // dir === -1: block `from - 1` shifts right by one (gap `from` shrinks).
    const cOld = dir === 1 ? start + len - 1 : start;
    const cNew = dir === 1 ? start - 1 : start + len;
    if (cOld < 0 || cOld >= w || cNew < 0 || cNew >= w) return null;
    const before = colErr[cOld] + colErr[cNew];
    grid[r * w + cOld] = EMPTY;
    grid[r * w + cNew] = FILLED;
    const after = errOfColumn(cOld) + errOfColumn(cNew);
    grid[r * w + cOld] = FILLED;
    grid[r * w + cNew] = EMPTY;
    return { r, from, to, delta: after - before, cOld, cNew };
  };
  const applyTransfer = (cand) => {
    const { r, from, to, cOld, cNew } = cand;
    rowGaps[r][from]--;
    rowGaps[r][to]++;
    grid[r * w + cOld] = EMPTY;
    grid[r * w + cNew] = FILLED;
    rebuildRowStarts(r);
    const eOld = errOfColumn(cOld);
    const eNew = errOfColumn(cNew);
    totalErr += (eOld - colErr[cOld]) + (eNew - colErr[cNew]);
    colErr[cOld] = eOld;
    colErr[cNew] = eNew;
  };
  const snapshotGaps = () => rowGaps.map((g) => Int32Array.from(g));
  const restoreGaps = (snap) => {
    for (let r = 0; r < h; r++) { rowGaps[r].set(snap[r]); rebuildRow(r); }
    totalErr = 0;
    for (let c = 0; c < w; c++) { colErr[c] = errOfColumn(c); totalErr += colErr[c]; }
  };

  let bestErr = totalErr;
  let bestSnap = snapshotGaps();
  let moves = 0;
  let sinceBest = 0;
  while (moves < moveCap && totalErr > 0) {
    moves++;
    const T = Math.max(0.12, 2.2 * (1 - moves / moveCap));
    let chosen = null;
    for (let s = 0; s < 3; s++) {
      let cand = null;
      if (rand() < 0.6) {
        // Directed: a bad column, a random row, the block nearest the column.
        let c = Math.floor(rand() * w);
        for (let t = 0; t < 5 && colErr[c] === 0; t++) c = Math.floor(rand() * w);
        const r = Math.floor(rand() * h);
        const clues = puzzle.rowClues[r];
        if (clues.length === 0) continue;
        let bi = 0;
        let bd = Infinity;
        for (let b = 0; b < clues.length; b++) {
          const center = rowStarts[r][b] + clues[b] / 2;
          const d = Math.abs(center - c);
          if (d < bd) { bd = d; bi = b; }
        }
        const dir = rand() < 0.5 ? 1 : -1;
        cand = evalTransfer(r, dir === 1 ? bi : bi + 1, dir) ||
               evalTransfer(r, dir === 1 ? bi + 1 : bi, -dir);
      } else {
        const r = movable[Math.floor(rand() * movable.length)];
        const k = puzzle.rowClues[r].length;
        const from = Math.floor(rand() * (k + 1));
        const dir = rand() < 0.5 ? 1 : -1;
        cand = evalTransfer(r, from, dir);
      }
      if (cand && (!chosen || cand.delta < chosen.delta)) chosen = cand;
    }
    if (!chosen) { sinceBest++; continue; }
    if (chosen.delta <= 0 || rand() < Math.exp(-chosen.delta / T)) applyTransfer(chosen);
    if (totalErr < bestErr) {
      bestErr = totalErr;
      bestSnap = snapshotGaps();
      sinceBest = 0;
    } else sinceBest++;
    if (sinceBest > 30000) {
      restoreGaps(bestSnap);
      for (let i = 0; i < 5; i++) {
        const r = movable[Math.floor(rand() * movable.length)];
        const clues = puzzle.rowClues[r];
        const k = clues.length;
        const filledSum = clues.reduce((a, b) => a + b, 0);
        const slack = w - filledSum - (k - 1);
        rowGaps[r].fill(0);
        for (let b = 1; b < k; b++) rowGaps[r][b] = 1;
        for (let u = 0; u < slack; u++) rowGaps[r][Math.floor(rand() * (k + 1))]++;
        rebuildRow(r);
      }
      totalErr = 0;
      for (let c = 0; c < w; c++) { colErr[c] = errOfColumn(c); totalErr += colErr[c]; }
      sinceBest = 0;
    }
  }
  return totalErr === 0 ? finishAnnealed(puzzle, grid) : null;
}

function finishAnnealed(puzzle, grid) {
  const solved = new Puzzle(puzzle.w, puzzle.h, puzzle.rowClues, puzzle.colClues);
  solved.grid.set(grid);
  return solved;
}

// ---------------------------------------------------------------------------
// Verification and driver.
// ---------------------------------------------------------------------------
// Full independent check: every cell assigned and every line's run list
// equal to its clue. Gates every solving phase before its result is used.
function verifySolved(puzzle) {
  const { w, h, grid } = puzzle;
  const runsMatch = (cells, clues) => {
    let ci = 0;
    let run = 0;
    for (let i = 0; i <= cells.length; i++) {
      const filled = i < cells.length && cells[i] === FILLED;
      if (filled) run++;
      else if (run > 0) {
        if (ci >= clues.length || clues[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    return ci === clues.length;
  };
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    if (!runsMatch(line.subarray(0, w), puzzle.rowClues[r])) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    if (!runsMatch(line.subarray(0, h), puzzle.colClues[c])) return false;
  }
  return true;
}

function solvePuzzle(puzzle, index) {
  // Budgets scale with puzzle area: the exact search earns its keep on the
  // small and mid tiers; on the large tier both phases are a bounded lottery
  // ticket so the whole set stays well inside the wall budget.
  const area = puzzle.w * puzzle.h;
  const large = area > 2500;
  workLeft = large ? 15_000 : 40_000;
  if (!puzzle.propagate(null, null)) return puzzle; // inconsistent; emit as-is
  if (puzzle.isSolved() && verifySolved(puzzle)) return puzzle;
  const solved = search(puzzle);
  if (solved && verifySolved(solved)) return solved;
  const annealed = solveByAnnealing(puzzle, 0x5eed + index * 7919, large ? 20_000 : 40_000);
  if (annealed && verifySolved(annealed)) return annealed;
  return puzzle;
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clues = (line) =>
    line === undefined ? [] : line.split(/\s+/).map(Number).filter((x) => x > 0);
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(clues(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(clues(lines[1 + height + c]));
  return new Puzzle(width, height, rowClues, colClues);
}

function render(puzzle) {
  const rows = [];
  for (let r = 0; r < puzzle.h; r++) {
    let line = '';
    for (let c = 0; c < puzzle.w; c++) {
      line += puzzle.grid[r * puzzle.w + c] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const ids = readdirSync(IN_DIR).sort();
for (let i = 0; i < ids.length; i++) {
  const text = readFileSync(join(IN_DIR, ids[i], 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const solved = solvePuzzle(puzzle, i);
  mkdirSync(join(OUT_DIR, ids[i]), { recursive: true });
  writeFileSync(join(OUT_DIR, ids[i], 'solution.txt'), render(solved));
}
