// Nonogram solver: exact line solving by dynamic programming over block placements,
// constraint propagation to a fixed point, probing (each unknown cell tried both ways,
// contradictions ruled out, conclusions both trials agree on kept), then depth-first
// search with propagation at every node when probing alone is not enough. Where
// probing leaves a giant open core in a middle-tier puzzle, the search budget is
// spent as a portfolio of short, seed-perturbed restarts plus the heuristic
// engines (placement descent and the min-conflicts flip walk), which also carry
// the largest tier, where propagation barely bites.
//
// The program reads every instance under the input directory (i001, i002, ...), each
// holding a puzzle.txt ("<width> <height>", then the row clues, then the column clues,
// an empty line's clue written "0"), and writes each answer as solution.txt in the
// matching output directory: one line a row, '#' filled and '.' empty.
//
// Everything is deterministic: no clock, no randomness, no environment reads beyond
// the two directory overrides the harness itself uses. Search effort is budgeted in
// counted line-solving work, never in seconds, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

/** Parse puzzle.txt's text into {width, height, rows, cols}; a clue of "0" is []. */
export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/** The block lengths of a line of cells (FILLED counts, anything else breaks a run). */
export function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a complete grid (no UNKNOWN) satisfies every clue of the puzzle. */
export function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    const c = lineClueOf(grid.subarray(y * W, (y + 1) * W));
    if (c.length !== rows[y].length || !c.every((v, i) => v === rows[y][i])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    const c = lineClueOf(col);
    if (c.length !== cols[x].length || !c.every((v, i) => v === cols[x][i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// The line solver.
//
// solveLine(cells, clue, out, counts) decides, for one line, which cells are
// filled in every placement of the clue's blocks that respects the known cells,
// which are empty in every such placement, and which stay open. It runs a
// forward/backward dynamic program over (blocks placed, cells used):
//
//   fwd[j][i]  the first j blocks fit in cells [0, i)
//   bwd[j][i]  blocks j..k-1 fit in cells [i, L)
//
// A block placement is legal when its span holds no known-empty cell and the
// cells just outside its span (when they exist) are not known-filled, since a
// block must be separated from its neighbours by at least one empty cell.
// A cell can be empty when some split j has fwd[j][c] and bwd[j][c+1]; it can
// be filled when some block placement covers it with both sides reachable.
// When counts is a Float64Array it is filled with the number of placements
// (capped) that fill each cell, and the return's `placements` is their total.
// ---------------------------------------------------------------------------

const COUNT_CAP = 1e15;

export function makeLineSolver() {
  let capL = 0;
  let capK = 0;
  let fwd = null;
  let bwd = null;
  let cfwd = null;
  let cbwd = null;
  let ePre = null;
  let fPre = null;

  function ensure(L, k) {
    if (L <= capL && k <= capK) return;
    capL = Math.max(L, capL);
    capK = Math.max(k, capK);
    fwd = new Uint8Array((capK + 1) * (capL + 1));
    bwd = new Uint8Array((capK + 1) * (capL + 2));
    cfwd = new Float64Array((capK + 1) * (capL + 1));
    cbwd = new Float64Array((capK + 1) * (capL + 2));
    ePre = new Int32Array(capL + 1);
    fPre = new Int32Array(capL + 1);
  }

  /**
   * cells: Int8Array of length L with UNKNOWN/FILLED/EMPTY. clue: block lengths.
   * out: Int8Array of length L, overwritten with the deduced cells.
   * counts: optional Float64Array of length L for placement counts per cell.
   * Returns {ok, placements}: ok=false is a contradiction (out untouched).
   */
  function solveLine(cells, clue, out, counts) {
    const L = cells.length;
    const k = clue.length;
    ensure(L, k);
    const W1 = capL + 1;
    const W2 = capL + 2;
    for (let i = 0; i < L; i++) {
      ePre[i + 1] = ePre[i] + (cells[i] === EMPTY ? 1 : 0);
      fPre[i + 1] = fPre[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;
    const noFilled = (a, b) => fPre[b] - fPre[a] === 0;
    const wantCounts = counts != null;

    // Forward pass.
    for (let i = 0; i <= L; i++) {
      const v = noFilled(0, i) ? 1 : 0;
      fwd[i] = v;
      if (wantCounts) cfwd[i] = v;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowPrev = (j - 1) * W1;
      fwd[rowJ] = 0;
      if (wantCounts) cfwd[rowJ] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = cells[i - 1] !== FILLED && fwd[rowJ + i - 1] === 1;
        let ways = cells[i - 1] !== FILLED ? cfwd[rowJ + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (s === 0 || (cells[s - 1] !== FILLED && fwd[s - 1] === 1)) {
              ok = true;
              if (wantCounts) ways += s === 0 ? cfwd[0] : cells[s - 1] !== FILLED ? cfwd[s - 1] : 0;
            }
          } else if (s >= 1 && cells[s - 1] !== FILLED && fwd[rowPrev + s - 1] === 1) {
            ok = true;
            if (wantCounts) ways += cfwd[rowPrev + s - 1];
          }
        }
        fwd[rowJ + i] = ok ? 1 : 0;
        if (wantCounts) cfwd[rowJ + i] = Math.min(ways, COUNT_CAP);
      }
    }
    if (fwd[k * W1 + L] !== 1) return { ok: false, placements: 0 };

    // Backward pass.
    for (let i = 0; i <= L; i++) {
      const v = noFilled(i, L) ? 1 : 0;
      bwd[k * W2 + i] = v;
      if (wantCounts) cbwd[k * W2 + i] = v;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const rowJ = j * W2;
      const rowNext = (j + 1) * W2;
      bwd[rowJ + L] = 0;
      if (wantCounts) cbwd[rowJ + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = cells[i] !== FILLED && bwd[rowJ + i + 1] === 1;
        let ways = cells[i] !== FILLED ? cbwd[rowJ + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (e === L || (cells[e] !== FILLED && bwd[k * W2 + e] === 1)) {
              ok = true;
              if (wantCounts) ways += e === L ? cbwd[k * W2 + L] : cells[e] !== FILLED ? cbwd[k * W2 + e] : 0;
            }
          } else if (e < L && cells[e] !== FILLED && bwd[rowNext + e + 1] === 1) {
            ok = true;
            if (wantCounts) ways += cbwd[rowNext + e + 1];
          }
        }
        bwd[rowJ + i] = ok ? 1 : 0;
        if (wantCounts) cbwd[rowJ + i] = Math.min(ways, COUNT_CAP);
      }
    }

    // What each cell can be.
    if (wantCounts) counts.fill(0);
    for (let c = 0; c < L; c++) {
      let canEmpty = false;
      if (cells[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
            canEmpty = true;
            break;
          }
        }
      }
      let canFilled = false;
      for (let j = 0; j < k; j++) {
        if (canFilled && !wantCounts) break;
        const len = clue[j];
        const lo = Math.max(0, c - len + 1);
        const hi = Math.min(c, L - len);
        for (let s = lo; s <= hi; s++) {
          const e = s + len;
          if (!noEmpty(s, e)) continue;
          const leftOk =
            j === 0
              ? s === 0 || (cells[s - 1] !== FILLED && fwd[s - 1] === 1)
              : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
          if (!leftOk) continue;
          const rightOk =
            j === k - 1
              ? e === L || (cells[e] !== FILLED && bwd[k * W2 + e] === 1)
              : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
          if (!rightOk) continue;
          canFilled = true;
          if (wantCounts) {
            const lw =
              j === 0 ? (s === 0 ? cfwd[0] : cells[s - 1] !== FILLED ? cfwd[s - 1] : 0) : cfwd[j * W1 + s - 1];
            const rw =
              j === k - 1
                ? e === L
                  ? cbwd[k * W2 + L]
                  : cells[e] !== FILLED
                    ? cbwd[k * W2 + e]
                    : 0
                : cbwd[(j + 1) * W2 + e + 1];
            counts[c] = Math.min(counts[c] + lw * rw, COUNT_CAP);
          } else break;
        }
      }
      if (!canEmpty && !canFilled) return { ok: false, placements: 0 };
      out[c] = canFilled && canEmpty ? UNKNOWN : canFilled ? FILLED : EMPTY;
    }
    return { ok: true, placements: wantCounts ? cfwd[k * W1 + L] : 0 };
  }

  return { solveLine };
}

// ---------------------------------------------------------------------------
// The cost line solver: the same placement dynamic program, but counting
// mismatches instead of possibilities. It works on a plain 0/1 line (the
// local search below keeps every row a legal placement, so its lines are
// always complete) and answers:
//   minCost(bits, clue)       flips needed to make the line fit its clue
//   pinCosts(bits, clue, y)   that minimum with cell y pinned empty / filled
//   bestPlacement(c0, c1, clue)  the cheapest placement under per-cell costs
// ---------------------------------------------------------------------------

export function makeCostLine() {
  let capL = 0;
  let capK = 0;
  let F = null;
  let B = null;
  let onePre = null;
  let zeroPre = null;

  function ensure(L, k) {
    if (L <= capL && k <= capK) return;
    capL = Math.max(L, capL);
    capK = Math.max(k, capK);
    F = new Float64Array((capK + 1) * (capL + 1));
    B = new Float64Array((capK + 1) * (capL + 2));
    onePre = new Int32Array(capL + 1);
    zeroPre = new Int32Array(capL + 1);
  }

  // Fill F (first j blocks in [0, i)) and B (blocks j.. in [i, L)) with the
  // minimum mismatch counts against bits. Strides: F rows are capL+1 wide,
  // B rows capL+2 wide (its index i runs 0..L with room for i+1 reads).
  function tables(bits, clue) {
    const L = bits.length;
    const k = clue.length;
    ensure(L, k);
    const W1 = capL + 1;
    const W2 = capL + 2;
    for (let i = 0; i < L; i++) {
      onePre[i + 1] = onePre[i] + bits[i];
      zeroPre[i + 1] = zeroPre[i] + (bits[i] === 0 ? 1 : 0);
    }
    const gapCost = (i) => bits[i]; // cell read as empty: wrong when it is 1
    const spanCost = (a, b) => zeroPre[b] - zeroPre[a]; // cells read as filled
    for (let i = 0; i <= L; i++) F[i] = onePre[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowP = (j - 1) * W1;
      F[rowJ] = Infinity;
      for (let i = 1; i <= L; i++) {
        let best = F[rowJ + i - 1] + gapCost(i - 1);
        const s = i - len;
        if (s >= 0) {
          const left = s === 0 ? (j === 1 ? 0 : Infinity) : F[rowP + s - 1] + gapCost(s - 1);
          const cand = left + spanCost(s, i);
          if (cand < best) best = cand;
        }
        F[rowJ + i] = best;
      }
    }
    for (let i = 0; i <= L; i++) B[k * W2 + i] = onePre[L] - onePre[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const rowJ = j * W2;
      const rowN = (j + 1) * W2;
      B[rowJ + L] = Infinity;
      for (let i = L - 1; i >= 0; i--) {
        let best = B[rowJ + i + 1] + gapCost(i);
        const e = i + len;
        if (e <= L) {
          const right = e === L ? (j === k - 1 ? 0 : Infinity) : B[rowN + e + 1] + gapCost(e);
          const cand = spanCost(i, e) + right;
          if (cand < best) best = cand;
        }
        B[rowJ + i] = best;
      }
    }
    return { L, k, W1, W2, gapCost, spanCost };
  }

  // The tables of the most recent begin() call, kept for pin queries.
  let cur = null;

  /** Build the tables for bits/clue and keep them for pin()/allPins(). */
  function begin(bits, clue) {
    cur = tables(bits, clue);
    cur.bits = bits;
    cur.clue = clue;
    return F[cur.k * cur.W1 + cur.L];
  }

  /** Minimum flips to make bits fit clue. */
  function minCost(bits, clue) {
    return begin(bits, clue);
  }

  /** Cost of the line as pinned at cell i: v 0 for empty, 1 for filled. */
  function pin(i, v) {
    const { L, k, W1, W2, gapCost, spanCost, clue } = cur;
    if (v === 0) {
      let best = Infinity;
      for (let j = 0; j <= k; j++) {
        const cand = F[j * W1 + i] + gapCost(i) + B[j * W2 + i + 1];
        if (cand < best) best = cand;
      }
      return best;
    }
    let best = Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const lo = Math.max(0, i - len + 1);
      const hi = Math.min(i, L - len);
      for (let s = lo; s <= hi; s++) {
        const e = s + len;
        const left = s === 0 ? (j === 0 ? 0 : Infinity) : F[j * W1 + s - 1] + gapCost(s - 1);
        if (left === Infinity) continue;
        const right = e === L ? (j === k - 1 ? 0 : Infinity) : B[(j + 1) * W2 + e + 1] + gapCost(e);
        if (right === Infinity) continue;
        const cand = left + spanCost(s, e) + right;
        if (cand < best) best = cand;
      }
    }
    return best;
  }

  /** [cost with cell y empty, cost with cell y filled], other cells as in bits. */
  function pinCosts(bits, clue, y) {
    begin(bits, clue);
    return [pin(y, 0), pin(y, 1)];
  }

  /**
   * [line cost after setting cell i empty, after setting it filled], from
   * the current tables: the cheapest placement overall once cell i holds
   * the new value, whether or not the placement agrees with it there.
   */
  function postPair(i) {
    const { L, k, W1, bits } = cur;
    const total = F[k * W1 + L];
    const v = bits[i];
    const pSame = pin(i, v);
    const pOther = pin(i, 1 - v);
    const flipped = Math.min(pOther - 1, pSame + 1);
    return v === 0 ? [total, flipped] : [flipped, total];
  }

  /** postPair for a fresh line: builds the tables first. */
  function postCosts(bits, clue, i) {
    begin(bits, clue);
    return postPair(i);
  }

  /**
   * Pin costs for every cell from the current tables: two Float64Arrays,
   * empty and filled. One pass over block placements covers the line.
   */
  function allPins() {
    const { L, k, W1, W2, gapCost, spanCost, clue } = cur;
    const pin0 = new Float64Array(L).fill(Infinity);
    const pin1 = new Float64Array(L).fill(Infinity);
    for (let i = 0; i < L; i++) {
      let best = Infinity;
      for (let j = 0; j <= k; j++) {
        const cand = F[j * W1 + i] + gapCost(i) + B[j * W2 + i + 1];
        if (cand < best) best = cand;
      }
      pin0[i] = best;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        const left = s === 0 ? (j === 0 ? 0 : Infinity) : F[j * W1 + s - 1] + gapCost(s - 1);
        if (left === Infinity) continue;
        const right = e === L ? (j === k - 1 ? 0 : Infinity) : B[(j + 1) * W2 + e + 1] + gapCost(e);
        if (right === Infinity) continue;
        const cand = left + spanCost(s, e) + right;
        for (let i = s; i < e; i++) if (cand < pin1[i]) pin1[i] = cand;
      }
    }
    return { pin0, pin1 };
  }

  /**
   * The cheapest placement of clue under per-cell costs (cost0[i] for an
   * empty cell, cost1[i] for a filled one): {cells, cost} with cells a
   * Uint8Array of 0/1. Costs may be any non-negative numbers.
   */
  function bestPlacement(cost0, cost1, clue) {
    const L = cost0.length;
    const k = clue.length;
    ensure(L, k);
    const W1 = capL + 1;
    const T = F; // reuse the forward table's buffer
    const span1 = new Float64Array(L + 1);
    for (let i = 0; i < L; i++) span1[i + 1] = span1[i] + cost1[i];
    for (let i = 0; i <= L; i++) T[i] = span1[0] + (i === 0 ? 0 : T[i - 1] + cost0[i - 1]);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowP = (j - 1) * W1;
      T[rowJ] = Infinity;
      for (let i = 1; i <= L; i++) {
        let best = T[rowJ + i - 1] + cost0[i - 1];
        const s = i - len;
        if (s >= 0) {
          const left = s === 0 ? (j === 1 ? 0 : Infinity) : T[rowP + s - 1] + cost0[s - 1];
          const cand = left + (span1[i] - span1[s]);
          if (cand < best) best = cand;
        }
        T[rowJ + i] = best;
      }
    }
    // Walk back from (k, L), preferring the gap step on ties so the result
    // is the leftmost cheapest placement: one fixed choice, run to run.
    const cells = new Uint8Array(L);
    let j = k;
    let i = L;
    while (j > 0) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowP = (j - 1) * W1;
      if (i > 0 && T[rowJ + i] === T[rowJ + i - 1] + cost0[i - 1]) {
        i--;
        continue;
      }
      const s = i - len;
      cells.fill(1, s, i);
      i = s === 0 ? 0 : s - 1;
      j--;
    }
    return { cells, cost: T[k * W1 + L] };
  }

  return { minCost, pinCosts, postCosts, postPair, bestPlacement, begin, pin, allPins };
}

// ---------------------------------------------------------------------------
// The local search: alternating descent over line placements.
//
// State: a complete grid of FILLED/EMPTY cells. The objective is the total
// number of flips all lines need to fit their clues, rows plus columns, by
// the cost DP. A sweep in one direction re-places every line of that
// direction at its cheapest placement given the crossing lines' pin costs;
// columns are independent given one row's bits (and rows given one
// column's), so each re-placement is the exact best move for that line and
// the objective never rises within a sweep. Sweeps alternate direction:
// after the row sweeps stall, column sweeps re-place the columns, which
// breaks the rows in new places the next row sweep can profitably fix.
// At objective 0 every line fits and the grid is a solution. When a full
// alternation stalls, a seeded perturbation — some lines re-placed under
// noised costs, from the best state seen — restarts the descent. The seed
// derives only from the puzzle's size, so every run walks the same path.
// ---------------------------------------------------------------------------

export class LocalSearch {
  constructor(puzzle, work, seedSalt = 0) {
    this.puzzle = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.cost = makeCostLine();
    this.work = work; // shared {n} counter, for the caller's budget
    let s = (0x9e3779b9 ^ (this.W * 65536 + this.H) ^ Math.imul(seedSalt + 1, 0x85ebca6b)) >>> 0;
    this.next = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    this.lineBits = new Uint8Array(Math.max(this.W, this.H));
    // Guided-search weights per line, all 1 until a stall bumps them.
    this.rowW = new Float64Array(this.H).fill(1);
    this.colW = new Float64Array(this.W).fill(1);
  }

  /** Raise the weights of the lines that still do not fit (cap 8). */
  bumpWeights(grid) {
    const { rows, cols } = this.puzzle;
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.lineBits[x] = grid[y * W + x] === FILLED ? 1 : 0;
      if (this.cost.minCost(this.lineBits.subarray(0, W), rows[y]) > 0) this.rowW[y] = Math.min(8, this.rowW[y] + 1);
      this.work.n += W * (rows[y].length + 1);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.lineBits[y] = grid[y * W + x] === FILLED ? 1 : 0;
      if (this.cost.minCost(this.lineBits.subarray(0, H), cols[x]) > 0) this.colW[x] = Math.min(8, this.colW[x] + 1);
      this.work.n += H * (cols[x].length + 1);
    }
  }

  /** Objective: flips needed over rows plus columns. */
  objective(grid) {
    const { rows, cols } = this.puzzle;
    const { W, H } = this;
    let total = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.lineBits[x] = grid[y * W + x] === FILLED ? 1 : 0;
      total += this.cost.minCost(this.lineBits.subarray(0, W), rows[y]);
      this.work.n += W * (rows[y].length + 1);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.lineBits[y] = grid[y * W + x] === FILLED ? 1 : 0;
      total += this.cost.minCost(this.lineBits.subarray(0, H), cols[x]);
      this.work.n += H * (cols[x].length + 1);
    }
    return total;
  }

  /**
   * One descent sweep: re-place every row at its cheapest placement given
   * the columns' pin costs. When transpose is set the roles swap (the grid
   * itself is untouched; lines are read and written across). Returns how
   * many lines changed.
   */
  sweep(grid, transpose) {
    const { rows, cols } = this.puzzle;
    const W = transpose ? this.H : this.W;
    const H = transpose ? this.W : this.H;
    const lineClues = transpose ? cols : rows;
    const crossClues = transpose ? rows : cols;
    const at = (i, j) => (transpose ? grid[j * this.W + i] : grid[i * this.W + j]);
    const put = (i, j, v) => {
      if (transpose) grid[j * this.W + i] = v;
      else grid[i * this.W + j] = v;
    };
    let changed = 0;
    const cost0 = new Float64Array(W);
    const cost1 = new Float64Array(W);
    const crossW = transpose ? this.rowW : this.colW;
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < W; j++) {
        for (let t = 0; t < H; t++) this.lineBits[t] = at(t, j) === FILLED ? 1 : 0;
        const [c0, c1] = this.cost.postCosts(this.lineBits.subarray(0, H), crossClues[j], i);
        cost0[j] = c0 * crossW[j];
        cost1[j] = c1 * crossW[j];
        this.work.n += H * (crossClues[j].length + 1) * 2;
      }
      const { cells } = this.cost.bestPlacement(cost0, cost1, lineClues[i]);
      this.work.n += W * (lineClues[i].length + 1);
      let diff = false;
      for (let j = 0; j < W; j++) {
        const v = cells[j] === 1 ? FILLED : EMPTY;
        if (at(i, j) !== v) {
          put(i, j, v);
          diff = true;
        }
      }
      if (diff) changed++;
    }
    return changed;
  }

  /** Re-place a few random lines, in a random direction, under noised costs. */
  perturb(grid, strength) {
    const { rows, cols } = this.puzzle;
    const transpose = this.next() < 0.5;
    const W = transpose ? this.H : this.W;
    const H = transpose ? this.W : this.H;
    const lineClues = transpose ? cols : rows;
    const crossClues = transpose ? rows : cols;
    const at = (i, j) => (transpose ? grid[j * this.W + i] : grid[i * this.W + j]);
    const cost0 = new Float64Array(W);
    const cost1 = new Float64Array(W);
    for (let t = 0; t < strength; t++) {
      const i = Math.floor(this.next() * H);
      for (let j = 0; j < W; j++) {
        for (let u = 0; u < H; u++) this.lineBits[u] = at(u, j) === FILLED ? 1 : 0;
        const [c0, c1] = this.cost.postCosts(this.lineBits.subarray(0, H), crossClues[j], i);
        cost0[j] = c0 + this.next() * 2;
        cost1[j] = c1 + this.next() * 2;
        this.work.n += H * (crossClues[j].length + 1) * 2;
      }
      const { cells } = this.cost.bestPlacement(cost0, cost1, lineClues[i]);
      for (let j = 0; j < W; j++) {
        const v = cells[j] === 1 ? FILLED : EMPTY;
        if (transpose) grid[j * this.W + i] = v;
        else grid[i * this.W + j] = v;
      }
    }
  }

  /**
   * Descend from a fresh start (rows at the placements closest to the
   * columns' filled shares) until the objective reaches 0, the budget runs
   * out, or the perturbations stop helping. Returns a solution or null.
   */
  run(budget, maxRounds = 300, out = null) {
    const { rows, cols } = this.puzzle;
    const { W, H } = this;
    const grid = new Int8Array(W * H);
    const share = new Float64Array(W);
    for (let x = 0; x < W; x++) {
      let sum = 0;
      for (const b of cols[x]) sum += b;
      share[x] = H === 0 ? 0 : sum / H;
    }
    const cost0 = new Float64Array(W);
    const cost1 = new Float64Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        cost1[x] = 1 - share[x];
        cost0[x] = share[x];
      }
      const { cells } = this.cost.bestPlacement(cost0, cost1, rows[y]);
      for (let x = 0; x < W; x++) grid[y * W + x] = cells[x] === 1 ? FILLED : EMPTY;
    }
    return this.descend(grid, budget, maxRounds, out);
  }

  /** Descend from a given complete grid instead of a fresh start. */
  runFrom(grid, budget, maxRounds = 300, out = null) {
    return this.descend(grid.slice(), budget, maxRounds, out);
  }

  /** The alternating descent itself, from a complete grid. */
  descend(grid, budget, maxRounds, out) {
    let best = this.objective(grid);
    if (best === 0) return grid;
    let bestGrid = grid.slice();
    if (out !== null) {
      out.bestF = best;
      out.bestGrid = bestGrid.slice();
    }
    let stalls = 0;
    for (let round = 0; round < maxRounds; round++) {
      if (this.work.n > budget) return null;
      // Alternate directions, each swept to its own stall.
      for (const transpose of [false, true]) {
        for (;;) {
          const changed = this.sweep(grid, transpose);
          const now = this.objective(grid);
          if (now === 0) return grid;
          if (now < best) {
            best = now;
            bestGrid = grid.slice();
            if (out !== null) {
              out.bestF = best;
              out.bestGrid = bestGrid.slice();
            }
          }
          if (changed === 0) break;
          if (this.work.n > budget) return null;
        }
      }
      if (this.objective(grid) >= best) {
        // A full alternation gained nothing: raise the violated lines'
        // weights, jump from the best state, and descend again.
        grid.set(bestGrid);
        this.bumpWeights(grid);
        this.perturb(grid, 4 + Math.floor(this.next() * 8));
        if (++stalls > 60) return null;
      } else {
        stalls = 0;
      }
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// The flip search: min-conflicts over single cells of a complete grid.
//
// Where the placement descent stalls — every line individually optimal,
// the errors locked in cycles no single line move can break — flipping
// single cells walks the landscape directly. The objective is the same
// flip count over all lines. A step picks a violated line, ranks its cells
// by the exact change a flip would make to that line's cost (from its pin
// tables), checks the few best against their crossing line's pin cost, and
// flips the best total. A flip changes the objective by at most 2, so the
// walk is fine-grained; a short tabu tenure stops immediate reversals,
// occasional random walk moves and seeded restarts escape local minima,
// and the best state seen is kept throughout. All randomness comes from a
// seeded generator fixed by the puzzle's size: the same walk every run.
// ---------------------------------------------------------------------------

export class FlipSearch {
  constructor(puzzle, work, seedSalt = 0) {
    this.puzzle = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.work = work; // shared {n} counter, for the caller's budget
    let s = (0x85ebca6b ^ (this.W * 131 + this.H * 17) ^ Math.imul(seedSalt + 1, 0x9e3779b9)) >>> 0;
    this.next = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    this.rowLine = [];
    this.colLine = [];
    for (let y = 0; y < this.H; y++) this.rowLine.push(makeCostLine());
    for (let x = 0; x < this.W; x++) this.colLine.push(makeCostLine());
    this.placer = makeCostLine();
    this.bits = new Uint8Array(this.W * this.H);
    this.rowBits = [];
    this.colBits = [];
    for (let y = 0; y < this.H; y++) this.rowBits.push(new Uint8Array(this.W));
    for (let x = 0; x < this.W; x++) this.colBits.push(new Uint8Array(this.H));
    this.rowCost = new Int32Array(this.H);
    this.colCost = new Int32Array(this.W);
    this.rowDirty = new Uint8Array(this.H).fill(1);
    this.colDirty = new Uint8Array(this.W).fill(1);
    this.tabuUntil = new Int32Array(this.W * this.H);
    this.violBuf = new Int32Array(this.W + this.H);
    this.F = 0;
    this.stepCount = 0;
  }

  refreshRow(y) {
    if (!this.rowDirty[y]) return;
    this.rowCost[y] = this.rowLine[y].begin(this.rowBits[y], this.puzzle.rows[y]);
    this.work.n += 2 * this.W * (this.puzzle.rows[y].length + 1);
    this.rowDirty[y] = 0;
  }

  refreshCol(x) {
    if (!this.colDirty[x]) return;
    this.colCost[x] = this.colLine[x].begin(this.colBits[x], this.puzzle.cols[x]);
    this.work.n += 2 * this.H * (this.puzzle.cols[x].length + 1);
    this.colDirty[x] = 0;
  }

  /** (Re)initialise: rows placed near the columns' filled shares, plus noise. */
  init(noise) {
    const { rows, cols } = this.puzzle;
    const { W, H } = this;
    const share = new Float64Array(W);
    for (let x = 0; x < W; x++) {
      let sum = 0;
      for (const b of cols[x]) sum += b;
      share[x] = H === 0 ? 0 : sum / H;
    }
    const cost0 = new Float64Array(W);
    const cost1 = new Float64Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        cost1[x] = 1 - share[x] + (noise > 0 ? this.next() * noise : 0);
        cost0[x] = share[x] + (noise > 0 ? this.next() * noise : 0);
      }
      const { cells } = this.placer.bestPlacement(cost0, cost1, rows[y]);
      for (let x = 0; x < W; x++) {
        this.bits[y * W + x] = cells[x];
        this.rowBits[y][x] = cells[x];
        this.colBits[x][y] = cells[x];
      }
    }
    this.F = 0;
    for (let y = 0; y < H; y++) {
      this.rowDirty[y] = 1;
      this.refreshRow(y);
      this.F += this.rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      this.colDirty[x] = 1;
      this.refreshCol(x);
      this.F += this.colCost[x];
    }
    this.tabuUntil.fill(0);
  }

  /** Flip one cell whose pin deltas are known; updates costs and objective. */
  applyFlip(y, x, rowDelta, colDelta) {
    const { W } = this;
    const bit = this.bits[y * W + x] ^ 1;
    this.bits[y * W + x] = bit;
    this.rowBits[y][x] = bit;
    this.colBits[x][y] = bit;
    this.rowCost[y] += rowDelta;
    this.colCost[x] += colDelta;
    this.F += rowDelta + colDelta;
    this.rowDirty[y] = 1;
    this.colDirty[x] = 1;
    this.tabuUntil[y * W + x] = this.stepCount + 7 + Math.floor(this.next() * 7);
  }

  /**
   * One min-conflicts step: pick a violated line, score every one of its
   * cells by the exact objective change a flip would make (its own line's
   * post-flip cost plus the crossing line's, both from cached tables), and
   * flip the best — occasionally a random cell of the line instead, the
   * walk move that keeps the search out of ruts. Returns false when no
   * line is violated.
   */
  step() {
    const { rows, cols } = this.puzzle;
    const { W, H } = this;
    this.stepCount++;
    let nViol = 0;
    for (let y = 0; y < H; y++) if (this.rowCost[y] > 0) this.violBuf[nViol++] = y;
    for (let x = 0; x < W; x++) if (this.colCost[x] > 0) this.violBuf[nViol++] = H + x;
    if (nViol === 0) return false;
    const pick = this.violBuf[Math.floor(this.next() * nViol)];
    const isRow = pick < H;
    const li = isRow ? pick : pick - H;
    const L = isRow ? W : H;
    // The chosen line's own post-flip cost per cell.
    let pins;
    let lineCost;
    if (isRow) {
      this.refreshRow(li);
      pins = this.rowLine[li].allPins();
      lineCost = this.rowCost[li];
      this.work.n += 2 * W * (rows[li].length + 1);
    } else {
      this.refreshCol(li);
      pins = this.colLine[li].allPins();
      lineCost = this.colCost[li];
      this.work.n += 2 * H * (cols[li].length + 1);
    }
    const ownDelta = (c) => {
      const bit = isRow ? this.bits[li * W + c] : this.bits[c * W + li];
      const pSame = bit === 1 ? pins.pin1[c] : pins.pin0[c];
      const pOther = bit === 1 ? pins.pin0[c] : pins.pin1[c];
      return Math.min(pOther - 1, pSame + 1) - lineCost;
    };
    const crossDelta = (c) => {
      if (isRow) {
        this.refreshCol(c);
        return this.colLine[c].postPair(li)[this.bits[li * W + c] ^ 1] - this.colCost[c];
      }
      this.refreshRow(c);
      return this.rowLine[c].postPair(li)[this.bits[c * W + li] ^ 1] - this.rowCost[c];
    };
    const flipCell = (c) => {
      const y = isRow ? li : c;
      const x = isRow ? c : li;
      const od = ownDelta(c);
      const cd = crossDelta(c);
      this.applyFlip(y, x, isRow ? od : cd, isRow ? cd : od);
    };
    if (this.next() < 0.1) {
      // Walk move: a random non-tabu cell of the violated line.
      for (let tries = 0; tries < 8; tries++) {
        const c = Math.floor(this.next() * L);
        const y = isRow ? li : c;
        const x = isRow ? c : li;
        if (this.tabuUntil[y * W + x] > this.stepCount) continue;
        flipCell(c);
        return true;
      }
      return true;
    }
    let bestCell = -1;
    let bestTotal = Infinity;
    for (let c = 0; c < L; c++) {
      const y = isRow ? li : c;
      const x = isRow ? c : li;
      if (this.tabuUntil[y * W + x] > this.stepCount) continue;
      const total = ownDelta(c) + crossDelta(c);
      this.work.n += 16;
      if (total < bestTotal) {
        bestTotal = total;
        bestCell = c;
      }
    }
    if (bestCell < 0) {
      // Every cell tabu: flip the first cell of the line regardless.
      flipCell(0);
      return true;
    }
    flipCell(bestCell);
    return true;
  }

  /** Flip a few percent of the best grid's cells at random, then refresh all. */
  perturbFrom(grid, rate) {
    const { W, H } = this;
    this.bits.set(grid);
    for (let i = 0; i < this.bits.length; i++) {
      if (this.next() < rate) this.bits[i] ^= 1;
    }
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        this.rowBits[y][x] = this.bits[y * W + x];
        this.colBits[x][y] = this.bits[y * W + x];
      }
    this.F = 0;
    for (let y = 0; y < H; y++) {
      this.rowDirty[y] = 1;
      this.refreshRow(y);
      this.F += this.rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      this.colDirty[x] = 1;
      this.refreshCol(x);
      this.F += this.colCost[x];
    }
    this.tabuUntil.fill(0);
  }

  /** Load a complete FILLED/EMPTY grid as the walk's state. */
  loadGrid(grid) {
    const { W, H } = this;
    for (let i = 0; i < this.bits.length; i++) this.bits[i] = grid[i] === FILLED ? 1 : 0;
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        this.rowBits[y][x] = this.bits[y * W + x];
        this.colBits[x][y] = this.bits[y * W + x];
      }
    this.F = 0;
    for (let y = 0; y < H; y++) {
      this.rowDirty[y] = 1;
      this.refreshRow(y);
      this.F += this.rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      this.colDirty[x] = 1;
      this.refreshCol(x);
      this.F += this.colCost[x];
    }
    this.tabuUntil.fill(0);
  }

  /**
   * Walk until the objective reaches 0, the budget runs out, or the step
   * cap hits. Restarts alternate between perturbing the best grid seen and
   * fresh noised initialisations. The best state is reported through out.
   * Returns a solution grid or null.
   */
  walkLoop(budget, maxSteps, out) {
    let bestF = this.F;
    let bestGrid = this.bits.slice();
    if (out !== null) {
      out.bestF = bestF;
      out.bestBits = bestGrid.slice();
    }
    if (bestF === 0) return this.toGrid();
    let sinceBest = 0;
    let restarts = 0;
    for (let s = 0; s < maxSteps; s++) {
      if ((s & 255) === 0 && this.work.n > budget) return null;
      if (!this.step()) break;
      if (this.F === 0) return this.toGrid();
      if (this.F < bestF) {
        bestF = this.F;
        bestGrid = this.bits.slice();
        if (out !== null) {
          out.bestF = bestF;
          out.bestBits = bestGrid.slice();
        }
        sinceBest = 0;
      } else if (++sinceBest > 30000) {
        restarts++;
        if (restarts % 3 === 0) this.init(0.6);
        else this.perturbFrom(bestGrid, 0.02 + this.next() * 0.03);
        if (this.F < bestF) {
          bestF = this.F;
          bestGrid = this.bits.slice();
          if (out !== null) {
            out.bestF = bestF;
            out.bestBits = bestGrid.slice();
          }
        }
        sinceBest = 0;
      }
    }
    return null;
  }

  run(budget, maxSteps = 2_000_000, out = null) {
    this.init(0);
    return this.walkLoop(budget, maxSteps, out);
  }

  runFrom(grid, budget, maxSteps = 2_000_000, out = null) {
    this.loadGrid(grid);
    return this.walkLoop(budget, maxSteps, out);
  }

  /** The current bits as a FILLED/EMPTY grid in the solver's encoding. */
  toGrid() {
    const grid = new Int8Array(this.W * this.H);
    for (let i = 0; i < this.bits.length; i++) grid[i] = this.bits[i] === 1 ? FILLED : EMPTY;
    return grid;
  }
}

// ---------------------------------------------------------------------------
// The puzzle solver: propagation, probing and search over one shared grid.
// Work is counted in "line cells": the length of every line solved, summed.
// Budgets are counts, so the search a run performs never depends on the clock.
// ---------------------------------------------------------------------------

export class Solver {
  constructor(puzzle) {
    this.puzzle = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.line = makeLineSolver();
    this.workRef = { n: 0 }; // shared with the local search
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.counts = new Float64Array(Math.max(this.W, this.H));
    // Seeded perturbation for the restart portfolio (see solve()): null is
    // the plain v1 branching, byte for byte; a function is a PRNG stream a
    // restart consults to sometimes take the second-best branch cell or the
    // disfavoured value first. The seed derives only from the puzzle's size
    // and the restart's index, so every run walks the same trees.
    this.perturbRnd = null;
  }

  /** Arm (seed !== null) or clear (seed === null) branch perturbation. */
  setPerturb(seed) {
    if (seed === null) {
      this.perturbRnd = null;
      return;
    }
    let s = (0x27d4eb2f ^ Math.imul(seed + 1, 0x9e3779b9) ^ (this.W * 1315423911 + this.H * 2654435761)) >>> 0;
    this.perturbRnd = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  get work() {
    return this.workRef.n;
  }

  set work(v) {
    this.workRef.n = v;
  }

  /**
   * Line solving to a fixed point on grid (changed in place), starting from the
   * given dirty lines (all lines when null). Returns 'solved', 'stuck' or
   * 'contradiction'. Stops early with 'stuck' when the work budget runs out.
   */
  propagate(grid, budget, dirtyRows = null, dirtyCols = null) {
    const W = this.W;
    const H = this.H;
    const { rows, cols } = this.puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (;;) {
      let any = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        any = true;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += W;
        if (this.work > budget) return 'stuck';
        if (!this.line.solveLine(this.rowBuf, rows[y], this.rowOut, null).ok) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        any = true;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += H;
        if (this.work > budget) return 'stuck';
        if (!this.line.solveLine(this.colBuf, cols[x], this.colOut, null).ok) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
          }
        }
      }
      if (!any) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(this.puzzle, grid) ? 'solved' : 'contradiction';
  }

  /** Line solving after setting one cell of a copy: the copy and its status. */
  trial(grid, cell, value, budget) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, budget, dr, dc);
    return { grid: g, status };
  }

  /** Unknown cells ordered by their lines' unknown counts (most settled first). */
  probeOrder(grid) {
    const { W, H } = this;
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) {
          rowUnknown[y]++;
          colUnknown[x]++;
        }
    const order = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
    order.sort((a, b) => {
      const sa = rowUnknown[(a / W) | 0] + colUnknown[a % W];
      const sb = rowUnknown[(b / W) | 0] + colUnknown[b % W];
      return sa - sb || a - b;
    });
    return order;
  }

  /** Set one cell on grid and re-propagate from just its two lines. */
  fixCell(grid, cell, value, budget) {
    grid[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    return this.propagate(grid, budget, dr, dc);
  }

  /**
   * Light probing on grid (changed in place): each unknown cell is tried both
   * ways on copies; a value whose copy contradicts is ruled out and the other
   * is fixed on the grid itself. No merging of the copies' conclusions, which
   * keeps a pass cheap. Passes repeat until one fixes nothing.
   * Returns 'solved', 'stuck' or 'contradiction'.
   */
  probeLite(grid, budget) {
    let status = this.propagate(grid, budget);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (const cell of this.probeOrder(grid)) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > budget) return 'stuck';
        const a = this.trial(grid, cell, FILLED, budget);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'contradiction') {
          status = this.fixCell(grid, cell, EMPTY, budget);
          if (status !== 'stuck') return status;
          moved = true;
          continue;
        }
        const b = this.trial(grid, cell, EMPTY, budget);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'contradiction') {
          status = this.fixCell(grid, cell, FILLED, budget);
          if (status !== 'stuck') return status;
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  /**
   * Full probing on grid (changed in place): like light probing, and cells
   * both trial copies settle the same way are set as well. Stronger and
   * dearer; used when light probing and search are not enough.
   * Returns 'solved', 'stuck' or 'contradiction'.
   */
  probe(grid, budget) {
    let status = this.propagate(grid, budget);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (const cell of this.probeOrder(grid)) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > budget) return 'stuck';
        const a = this.trial(grid, cell, FILLED, budget);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY, budget);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          const dr = new Uint8Array(this.H);
          const dc = new Uint8Array(this.W);
          this.work += Math.ceil(grid.length / 8); // the merge scan below
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              dr[(i / this.W) | 0] = 1;
              dc[i % this.W] = 1;
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, budget, dr, dc);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /**
   * The branch cell after propagation stalls: an unknown cell of the line with
   * the fewest unknowns. Within that line each candidate is scored by the
   * placement counts of its row and of its column together: the cell whose
   * combined share of filled placements sits closest to even is the most
   * informative guess, and the value more placements prefer is tried first.
   */
  branchChoice(grid, guide = null) {
    const W = this.W;
    const H = this.H;
    const { rows, cols } = this.puzzle;
    let bestLine = null; // {isRow, index, unknown}
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (bestLine === null || n < bestLine.unknown)) bestLine = { isRow: true, index: y, unknown: n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (bestLine === null || n < bestLine.unknown)) bestLine = { isRow: false, index: x, unknown: n };
    }
    if (bestLine === null) return null;
    // Placement counts along the chosen line.
    const lineCells = new Int8Array(bestLine.isRow ? W : H);
    if (bestLine.isRow) {
      for (let x = 0; x < W; x++) lineCells[x] = grid[bestLine.index * W + x];
    } else {
      for (let y = 0; y < H; y++) lineCells[y] = grid[y * W + bestLine.index];
    }
    const lineClue = bestLine.isRow ? rows[bestLine.index] : cols[bestLine.index];
    const lineOut = new Int8Array(lineCells.length);
    const lineCounts = new Float64Array(lineCells.length);
    const lr = this.line.solveLine(lineCells, lineClue, lineOut, lineCounts);
    this.work += lineCells.length;
    let cell = -1;
    let bestScore = Infinity;
    let firstValue = FILLED;
    let cell2 = -1;
    let bestScore2 = Infinity;
    let firstValue2 = FILLED;
    const crossCounts = new Float64Array(bestLine.isRow ? H : W);
    const crossCells = new Int8Array(bestLine.isRow ? H : W);
    const crossOut = new Int8Array(bestLine.isRow ? H : W);
    for (let i = 0; i < lineCells.length; i++) {
      if (lineCells[i] !== UNKNOWN) continue;
      const pLine = lr.placements > 0 ? lineCounts[i] / lr.placements : 0.5;
      // Placement counts along the crossing line, for the same cell.
      const crossIndex = bestLine.isRow ? i : bestLine.index;
      if (bestLine.isRow) {
        for (let y = 0; y < H; y++) crossCells[y] = grid[y * W + i];
      } else {
        for (let x = 0; x < W; x++) crossCells[x] = grid[i * W + x];
      }
      const crossClue = bestLine.isRow ? cols[i] : rows[i];
      const cr = this.line.solveLine(crossCells, crossClue, crossOut, crossCounts);
      this.work += crossCells.length;
      const crossPos = bestLine.isRow ? bestLine.index : i;
      const pCross = cr.placements > 0 ? crossCounts[crossPos] / cr.placements : 0.5;
      void crossIndex;
      const p = (pLine + pCross) / 2;
      const score = Math.abs(p - 0.5);
      const candCell = bestLine.isRow ? bestLine.index * W + i : i * W + bestLine.index;
      const candValue = p >= 0.5 ? FILLED : EMPTY;
      if (score < bestScore) {
        cell2 = cell;
        bestScore2 = bestScore;
        firstValue2 = firstValue;
        bestScore = score;
        cell = candCell;
        firstValue = candValue;
      } else if (score < bestScore2) {
        cell2 = candCell;
        bestScore2 = score;
        firstValue2 = candValue;
      }
    }
    // A guide grid (from the local search) outranks the counts for the
    // value order: it encodes a globally near-consistent assignment.
    if (guide !== null && cell >= 0 && guide[cell] !== UNKNOWN) firstValue = guide[cell];
    // A perturbed restart (see setPerturb) sometimes takes the runner-up
    // cell, or tries the disfavoured value first: the tree's size varies
    // enormously with these choices, and a portfolio of short restarts
    // samples that variance instead of marrying one ordering. With
    // perturbation off this method is exactly v1's.
    if (this.perturbRnd !== null && cell >= 0) {
      if (cell2 >= 0 && this.perturbRnd() < 0.2) {
        cell = cell2;
        firstValue = firstValue2;
      }
      if (this.perturbRnd() < 0.25) firstValue = firstValue === FILLED ? EMPTY : FILLED;
    }
    return { cell, firstValue };
  }

  /**
   * Depth-first search from a grid that is already at a propagation fixed
   * point: each child sets one cell and re-propagates from just that cell's
   * lines. When few cells are left open, a light probing pass runs at the
   * node first. Gives up (returns null) past maxNodes or the work budget.
   */
  search(grid, budget, maxNodes, guide = null) {
    let nodes = 0;
    const visit = (g, cell) => {
      if (nodes++ > maxNodes || this.work > budget) return null;
      let status;
      if (cell < 0) {
        status = this.propagate(g, budget);
      } else {
        const dr = new Uint8Array(this.H);
        const dc = new Uint8Array(this.W);
        dr[(cell / this.W) | 0] = 1;
        dc[cell % this.W] = 1;
        status = this.propagate(g, budget, dr, dc);
      }
      if (status === 'solved') return g;
      if (status === 'contradiction') return null;
      let unknown = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown++;
      if (unknown <= 48) {
        status = this.probeLite(g, budget);
        if (status === 'solved') return g;
        if (status === 'contradiction') return null;
      }
      const choice = this.branchChoice(g, guide);
      if (choice === null) return null;
      const other = choice.firstValue === FILLED ? EMPTY : FILLED;
      for (const v of [choice.firstValue, other]) {
        const next = g.slice();
        next[choice.cell] = v;
        const found = visit(next, choice.cell);
        if (found !== null) return found;
        if (nodes > maxNodes || this.work > budget) return null;
      }
      return null;
    };
    return visit(grid.slice(), -1);
  }

  /**
   * The hard regime of the middle tiers: full probing left a giant open
   * core (a thousand-plus unknowns in one component) that one depth-first
   * burn has never finished — its tree's size varies by orders of
   * magnitude with the branch choices, so the budget is spent as a
   * portfolio of short restarts instead: the first with the plain
   * ordering, the rest with seeded perturbations (see setPerturb), each
   * capped at a slice of the work left. The heuristic chain then gets
   * its (cheap, fast) shot, and one plain search closes with whatever
   * budget remains. Returns a complete grid, or null.
   */
  hardSearch(grid, budget) {
    const cap = (f) => Math.min(budget, Math.floor(budget * f));
    let restarts = 0;
    while (this.work < cap(0.85) && restarts < 16) {
      const slice = restarts === 0 ? 1_500_000 : 1_000_000;
      this.setPerturb(restarts === 0 ? null : restarts);
      const found = this.search(grid, Math.min(budget, this.work + slice), 100000);
      this.setPerturb(null);
      if (found !== null) return found;
      restarts++;
    }
    let guide = null;
    let guideF = Infinity;
    if (this.work < cap(0.92)) {
      const w = { n: 0 };
      const local = new LocalSearch(this.puzzle, w);
      const out = {};
      const foundLocal = local.run(25_000_000, 300, out);
      this.work += Math.ceil(w.n * LS_UNIT);
      if (foundLocal !== null && verifyGrid(this.puzzle, foundLocal)) return foundLocal;
      if (out.bestGrid) {
        guide = out.bestGrid;
        guideF = out.bestF;
      }
    }
    if (guide !== null && this.work < cap(0.96)) {
      const w = { n: 0 };
      const flip = new FlipSearch(this.puzzle, w);
      const out = {};
      const foundFlip = flip.runFrom(guide, 25_000_000, 200000, out);
      this.work += Math.ceil(w.n * FLIP_UNIT);
      if (foundFlip !== null && verifyGrid(this.puzzle, foundFlip)) return foundFlip;
      if (out.bestBits && out.bestF < guideF) {
        const g2 = new Int8Array(this.W * this.H);
        for (let i = 0; i < g2.length; i++) g2[i] = out.bestBits[i] === 1 ? FILLED : EMPTY;
        guide = g2;
      }
    }
    if (this.work < budget) {
      const found = this.search(grid, budget, 200000);
      if (found !== null) return found;
    }
    return null;
  }

  /**
   * Solve the puzzle in stages of growing effort. Propagation and light
   * probing settle the easy puzzles outright. When few cells stay open the
   * depth-first search finishes the job; when a giant open blob remains —
   * the big, sparse tiers, where propagation barely bites — the local
   * search over row placements is the tool that works, so it runs before
   * the expensive mop-up of full probing and deep search. Every stage
   * shares the one work budget. Returns a complete grid, or null.
   */
  solve(budget) {
    const grid = new Int8Array(this.W * this.H);
    let status = this.propagate(grid, budget);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    // Stage caps as fractions of the budget, so no stage starves the rest.
    // The routing is by how much propagation left open, because the stages
    // have proven strengths: probing and search finish the small and
    // medium puzzles (probing first — it collapses them), while on the
    // giant open blobs of the big tier only the heuristic engines bite,
    // and probing/search there are pure waste.
    const cap = (f) => Math.min(budget, Math.floor(budget * f));
    if (unknown <= 600) {
      status = this.probeLite(grid, cap(0.15));
      if (status === 'solved') return grid;
      if (status === 'contradiction') return null;
      for (const nodes of [300, 3000]) {
        const found = this.search(grid, cap(0.35), nodes);
        if (found !== null) return found;
        if (this.work > cap(0.35)) break;
      }
    } else if (unknown <= 2500) {
      status = this.probe(grid, cap(0.45));
      if (status === 'solved') return grid;
      if (status === 'contradiction') return null;
      let left = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) left++;
      if (left > 900) {
        // Probing barely bit: this is the hard regime (see hardSearch).
        // Nothing downstream in this method applies — the portfolio
        // spends the budget itself and reports.
        return this.hardSearch(grid, budget);
      }
      // Probing collapsed the puzzle to a few hundred open cells: one
      // deep search with the whole budget finishes it. (v1 ran a capped
      // search here and then restarted the same tree from the root with
      // a bigger node cap, paying for the shared prefix twice.)
      const found = this.search(grid, budget, 200000);
      if (found !== null) return found;
    }
    // The heuristic engines count in their own units; each stage runs on a
    // private counter and debits the shared one at a calibrated rate, so
    // the budget stays a single deterministic bound on the whole solve.
    // Their best grids are kept only as fallbacks for the flip stage:
    // measured on the hard middle tiers, a heuristic grid used as the
    // search's value-order guide makes the search slower, not faster, so
    // the final search below runs unguided.
    let guide = null;
    let guideF = Infinity;
    if (this.work < cap(0.55)) {
      const w = { n: 0 };
      const local = new LocalSearch(this.puzzle, w);
      const out = {};
      const foundLocal = local.run(Math.floor((cap(0.55) - this.work) / LS_UNIT), 300, out);
      this.work += Math.ceil(w.n * LS_UNIT);
      if (foundLocal !== null && verifyGrid(this.puzzle, foundLocal)) return foundLocal;
      if (out.bestGrid) {
        guide = out.bestGrid;
        guideF = out.bestF;
      }
    }
    if (unknown > 2500 && guide !== null && this.work < cap(0.8)) {
      const w = { n: 0 };
      const flip = new FlipSearch(this.puzzle, w);
      const out = {};
      const foundFlip = flip.runFrom(guide, Math.floor((cap(0.8) - this.work) / FLIP_UNIT), 200000, out);
      this.work += Math.ceil(w.n * FLIP_UNIT);
      if (foundFlip !== null && verifyGrid(this.puzzle, foundFlip)) return foundFlip;
      if (out.bestBits && out.bestF < guideF) {
        const g2 = new Int8Array(this.W * this.H);
        for (let i = 0; i < g2.length; i++) g2[i] = out.bestBits[i] === 1 ? FILLED : EMPTY;
        // One more descent from the walk's best state: the two engines'
        // local optima differ, and each can profit from the other's.
        if (this.work < cap(0.95)) {
          const w2 = { n: 0 };
          const local2 = new LocalSearch(this.puzzle, w2);
          const out2 = {};
          const found2 = local2.runFrom(g2, Math.floor((cap(0.95) - this.work) / LS_UNIT), 300, out2);
          this.work += Math.ceil(w2.n * LS_UNIT);
          if (found2 !== null && verifyGrid(this.puzzle, found2)) return found2;
          if (out2.bestGrid && out2.bestF < out.bestF) guide = out2.bestGrid;
          else guide = g2;
        } else {
          guide = g2;
        }
      }
    }
    if (this.work > budget || unknown > 2500) return null;
    return this.search(grid, budget, 60000);
  }

  /** The best grid to answer with when solve() gave up: partial, unknowns empty. */
  partialGrid() {
    const grid = new Int8Array(this.W * this.H);
    this.propagate(grid, Infinity);
    return grid;
  }
}

/** Solve one puzzle; returns a complete grid (unknowns left as EMPTY if unsolved). */
// Calibrated debit rates: one local-search work unit and one flip-search
// work unit, priced in the exact methods' line cells by measured throughput
// (the exact search runs at roughly 1.5M line cells a second on the large
// tiers; the heuristic engines process their cheaper units far faster).
const LS_UNIT = 0.022;
const FLIP_UNIT = 0.04;

export function solvePuzzle(puzzle, budget) {
  const solver = new Solver(puzzle);
  const solved = solver.solve(budget);
  const grid = solved ?? solver.partialGrid();
  return { grid, solved: solved !== null, work: solver.work };
}

/** A grid as solution.txt's text: '#' filled, '.' otherwise, a newline a row. */
export function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // Deterministic work budgets in line cells (the exact methods' unit; the
  // heuristic engines debit the same counter at calibrated rates). A set
  // budget bounds the whole run's work so even a set where every stage
  // burns its full cap finishes far inside the time limit, and a per-puzzle
  // cap, scaled by area, keeps one hard puzzle from starving the rest.
  // Counting work (never the clock) is what makes the two graded
  // executions perform exactly the same computation.
  let remaining = 30_000_000;
  for (const id of readdirSync(I).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    // Per-tier caps: the largest tier gets a leaner one — every engine's
    // evidence says its puzzles are decided early or not at all, and the
    // saved work is pure margin against a slow grader. The middle tier
    // gets a larger one than v1's: it is where the marginal work converts
    // (probing collapses most draws; the hard core gets a restart
    // portfolio), while the big tier's engines plateau long before their
    // old cap, so its cut costs nothing observed.
    const area = puzzle.width * puzzle.height;
    const own = area > 2500 ? 2_500_000 : area > 900 ? 14_000_000 : 3_000_000;
    const { grid, work } = solvePuzzle(puzzle, Math.min(own, remaining));
    remaining -= work;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

const invoked = process.argv[1] !== undefined && fileURLToPath(import.meta.url) === resolve(process.argv[1]);
if (invoked) main();
