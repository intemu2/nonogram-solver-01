// Nonogram solver — single file, Node 22, no dependencies, no network,
// no clock reads. Deterministic: every budget is counted in work units
// (line solves), never in wall time, so two runs write identical bytes.
//
// Method (from the planner blueprint, validated on the practice set):
//   1. Exact line solving (forward/backward DP) propagated to a fixed point.
//   2. Probing: try each unknown cell both ways, keep what both trials agree on.
//   3. Belief propagation over the row/column line factors (sum-product
//      marginals via the same block DP, in log-odds), then decimation:
//      fix the cells whose belief is strongest, re-run BP, repeat.
//   4. Depth-first search over the cells BP leaves undecided, branching on
//      the most-believed cell first, with dirty-line propagation only.
// A portfolio of attempts runs per puzzle (cheap first), each capped in
// work units; the first attempt that verifies wins. A puzzle no attempt
// solves still gets a format-valid partial grid (0 points, but passed).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { W: number; H: number; rows: number[][]; cols: number[][] };

// ---- work accounting -------------------------------------------------
// One unit ~= one exact line solve. Everything (BP sweeps, probing,
// DFS nodes) is charged here; when the shared budget is spent the solver
// stops trying new attempts and writes its best partial grid.
class Budget {
  used = 0;
  limit: number;
  constructor(limit: number) { this.limit = limit; }
  get left(): number { return this.limit - this.used; }
  spend(n: number): boolean { this.used += n; return this.used <= this.limit; }
}

// ---- parsing / output ------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.trimEnd().split('\n');
  const [W, H] = lines[0]!.split(' ').map(Number);
  const num = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  return { W: W!, H: H!, rows: lines.slice(1, 1 + H!).map(num), cols: lines.slice(1 + H!, 1 + H! + W!).map(num) };
}

function clueOf(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { W, H } = p;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
    if (!sameClue(clueOf(line.subarray(0, W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
    if (!sameClue(clueOf(line.subarray(0, H)), p.cols[x]!)) return false;
  }
  return true;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const { W, H } = p;
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---- exact line solver ------------------------------------------------
// solveLine(line, clue, out): every placement of the blocks consistent
// with the known cells, weighed. Writes into out the cells every placement
// agrees on (FILLED / EMPTY / UNKNOWN) and returns true; returns false
// when no placement fits (contradiction). Scratch buffers are module
// level and reused, so a line solve allocates nothing.
const MAXL = 72;
const MAXK = 72;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canEmpty = new Uint8Array(MAXL);
const _fillMark = new Int32Array(MAXL + 1);

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    _emptyBefore[i + 1] = _emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    _filledBefore[i + 1] = _filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => _emptyBefore[b]! - _emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => _filledBefore[b]! - _filledBefore[a]! === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) _fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary cells the DP reads but never writes (shared scratch!):
  // j blocks cannot fit in zero cells, and blocks cannot fit past L.
  for (let j = 1; j <= k; j++) _fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = _fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = _fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && _fwd[(j - 1) * W1 + s - 1] === 1;
      }
      _fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (_fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) _bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) _bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && _bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = _bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      }
      _bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { _canEmpty[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] === 1 && _bwd[j * W2 + c + 1] === 1) { e = 1; break; }
    }
    _canEmpty[c] = e;
  }
  for (let c = 0; c <= L; c++) _fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? _fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? _bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      _fillMark[s]!++;
      _fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += _fillMark[c]!;
    const f = run > 0;
    const e = _canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = line[c] === FILLED ? FILLED : f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- propagation ------------------------------------------------------
// propagate(grid, ...): exact line solving to a fixed point, starting
// from the dirty lines given (all of them when null). The grid is changed
// in place. Returns 'solved' | 'stuck' | 'contradiction' plus the line
// solves spent. 'over' is set when the work cap stopped it early (the
// caller treats that as stuck; the cap is work-counted, so deterministic).
const _rowBuf = new Int8Array(MAXL);
const _rowOut = new Int8Array(MAXL);
const _colBuf = new Int8Array(MAXL);
const _colOut = new Int8Array(MAXL);

type PropResult = { status: 'solved' | 'stuck' | 'contradiction'; work: number; over: boolean };

function propagate(
  p: Puzzle, grid: Int8Array, cap: number,
  dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null,
): PropResult {
  const { W, H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { _rowBuf[x] = grid[y * W + x]!; if (_rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > cap) return { status: 'stuck', work, over: true };
      if (!solveLine(_rowBuf.subarray(0, W), rows[y]!, _rowOut)) return { status: 'contradiction', work, over: false };
      for (let x = 0; x < W; x++) {
        if (_rowOut[x] !== _rowBuf[x]) { grid[y * W + x] = _rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { _colBuf[y] = grid[y * W + x]!; if (_colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > cap) return { status: 'stuck', work, over: true };
      if (!solveLine(_colBuf.subarray(0, H), cols[x]!, _colOut)) return { status: 'contradiction', work, over: false };
      for (let y = 0; y < H; y++) {
        if (_colOut[y] !== _colBuf[y]) { grid[y * W + x] = _colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work, over: false };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work, over: false };
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---- probing ----------------------------------------------------------
// probe(grid, ...): line solving, then each unknown cell tried both ways
// on a copy with dirty propagation from that cell. A value that
// contradicts is ruled out (the other trial's grid is adopted, it may
// have forced more cells); cells both trials agree on are set. Repeats
// until a full pass moves nothing or the work cap is spent.
function probe(p: Puzzle, grid: Int8Array, budget: Budget, cap: number): PropResult {
  const { W, H } = p;
  let spent = 0;
  const take = (n: number): boolean => { spent += n; budget.spend(n); return spent <= cap && budget.left >= 0; };
  let r = propagate(p, grid, cap - spent, null, null);
  spent += r.work; budget.spend(r.work);
  if (r.status !== 'stuck') return { status: r.status, work: spent, over: false };
  const trial = (cell: number, value: number): { grid: Int8Array; status: string; work: number } => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const rr = propagate(p, g, Math.max(0, cap - spent), dr, dc);
    return { grid: g, status: rr.status, work: rr.work };
  };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (spent >= cap || budget.left <= 0) return { status: 'stuck', work: spent, over: true };
      const a = trial(cell, FILLED);
      spent += a.work; budget.spend(a.work);
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work: spent, over: false }; }
      const b = trial(cell, EMPTY);
      spent += b.work; budget.spend(b.work);
      if (spent >= cap || budget.left <= 0) return { status: 'stuck', work: spent, over: true };
      if (b.status === 'solved') { grid.set(b.grid); return { status: 'solved', work: spent, over: false }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work: spent, over: false };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]!; changed = true; }
        }
        if (changed) {
          const rr = propagate(p, grid, Math.max(0, cap - spent), null, null);
          spent += rr.work; budget.spend(rr.work);
          if (rr.status !== 'stuck') return { status: rr.status, work: spent, over: false };
        }
      }
      if (changed) moved = true;
      if (!take(0)) return { status: 'stuck', work: spent, over: true };
    }
  }
  return { status: 'stuck', work: spent, over: false };
}

// ---- depth-first search ------------------------------------------------
// Iterative DFS over fully propagated grids. Branch cell: either the
// first unknown of the line with the fewest unknowns (MRV), or the first
// unknown in a caller-supplied order (belief order). Value order: a
// caller-supplied first value per cell (belief sign, or FILLED).
// Propagation after a branch starts dirty from the branched cell only.
function dfs(
  p: Puzzle, start: Int8Array, budget: Budget, cap: number, nodeCap: number,
  order: number[] | null, firstVal: (cell: number) => number,
): { grid: Int8Array | null; nodes: number; work: number } {
  const { W, H } = p;
  const N = W * H;
  let nodes = 0;
  let work = 0;
  const stack: { g: Int8Array; cell: number }[] = [{ g: start.slice(), cell: -1 }];
  const mrvCell = (grid: Int8Array): number => {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  };
  while (stack.length > 0) {
    const frame = stack.pop()!;
    const gg = frame.g;
    let r: PropResult;
    if (frame.cell < 0) {
      r = propagate(p, gg, Math.max(0, cap - work), null, null);
    } else {
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(frame.cell / W) | 0] = 1;
      dc[frame.cell % W] = 1;
      r = propagate(p, gg, Math.max(0, cap - work), dr, dc);
    }
    work += r.work;
    budget.spend(r.work);
    nodes++;
    if (nodes > nodeCap || work > cap || budget.left <= 0) return { grid: null, nodes, work };
    if (r.status === 'solved') return { grid: gg, nodes, work };
    if (r.status !== 'stuck') continue;
    const cell = order !== null
      ? (() => { for (const i of order) if (gg[i] === UNKNOWN) return i; return -1; })()
      : mrvCell(gg);
    if (cell < 0) continue;
    const first = firstVal(cell);
    const second = first === FILLED ? EMPTY : FILLED;
    const g1 = gg.slice(); g1[cell] = first;
    const g2 = gg.slice(); g2[cell] = second;
    stack.push({ g: g2, cell });
    stack.push({ g: g1, cell });
  }
  return { grid: null, nodes, work };
}

// ---- belief propagation -------------------------------------------------
// lineMarginals(L, clue, incoming log-odds, fixed): the posterior P(cell
// filled) of each cell under this line's clue alone, with the incoming
// messages of the other direction as per-cell weights. Block DP with
// prefix products (weights capped so products stay in float64 range).
// Returns null when the line is infeasible under the fixed cells.
const _wE = new Float64Array(MAXL);
const _wF = new Float64Array(MAXL);
const _pF = new Float64Array(MAXL + 1);
const _zF = new Int32Array(MAXL + 1);
const _pE = new Float64Array(MAXL + 1);
const _zE = new Int32Array(MAXL + 1);
const _marg = new Float64Array(MAXL);
const _Fb = new Float64Array((MAXK + 1) * (MAXL + 1));
const _Bb = new Float64Array((MAXK + 1) * (MAXL + 1));

function lineMarginals(L: number, clue: number[], a: Float64Array, fixed: Int8Array): Float64Array | null {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    _wE[i] = fixed[i] === FILLED ? 0 : 1;
    _wF[i] = fixed[i] === EMPTY ? 0 : Math.exp(Math.min(10, Math.max(-10, a[i]!)));
  }
  _pF[0] = 1; _pE[0] = 1; _zF[0] = 0; _zE[0] = 0;
  for (let i = 0; i < L; i++) {
    _pF[i + 1] = _wF[i]! > 0 ? _pF[i]! * _wF[i]! : _pF[i]!;
    _zF[i + 1] = _zF[i]! + (_wF[i] === 0 ? 1 : 0);
    _pE[i + 1] = _wE[i]! > 0 ? _pE[i]! * _wE[i]! : _pE[i]!;
    _zE[i + 1] = _zE[i]! + (_wE[i] === 0 ? 1 : 0);
  }
  const prodF = (s: number, e: number): number => (_zF[e]! - _zF[s]! > 0 ? 0 : _pF[e]! / _pF[s]!);
  const prodE = (s: number, e: number): number => (_zE[e]! - _zE[s]! > 0 ? 0 : _pE[e]! / _pE[s]!);
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) _Fb[i] = prodE(0, i);
  // Same shared-scratch boundary rule as solveLine.
  for (let j = 1; j <= k; j++) _Fb[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = _Fb[j * W1 + i - 1]! * _wE[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const left = j === 1 ? prodE(0, s) : s >= 1 ? _Fb[(j - 1) * W1 + s - 1]! * _wE[s - 1]! : 0;
        v += left * prodF(s, i);
      }
      _Fb[j * W1 + i] = v;
    }
  }
  const Z = _Fb[k * W1 + L]!;
  if (!(Z > 0)) return null;
  for (let i = 0; i <= L; i++) _Bb[k * W1 + i] = prodE(i, L);
  for (let j = 0; j < k; j++) _Bb[j * W1 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = _Bb[j * W1 + i + 1]! * _wE[i]!;
      const e = i + len;
      if (e <= L) {
        const right = j === k - 1 ? _Bb[k * W1 + e]! : e < L ? _Bb[(j + 1) * W1 + e + 1]! * _wE[e]! : 0;
        v += prodF(i, e) * right;
      }
      _Bb[j * W1 + i] = v;
    }
  }
  for (let c = 0; c < L; c++) _marg[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const left = j === 0 ? prodE(0, s) : s >= 1 ? _Fb[j * W1 + s - 1]! * _wE[s - 1]! : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? _Bb[k * W1 + e]! : e < L ? _Bb[(j + 1) * W1 + e + 1]! * _wE[e]! : 0;
      if (right === 0) continue;
      const w = (left * prodF(s, e) * right) / Z;
      for (let c = s; c < e; c++) _marg[c]! += w;
    }
  }
  return _marg;
}

// One BP sweep over all lines, damped Jacobi updates. msgR/msgC are the
// factor-to-cell log-odds messages; fixed cells (-1 unknown, else the
// decided value) are respected by the line DP and skipped in messages.
// Returns false when some line is infeasible.
function bpSweep(
  p: Puzzle, fixed: Int8Array, msgR: Float64Array, msgC: Float64Array,
  budget: Budget, aRow: Float64Array, fxRow: Int8Array, aCol: Float64Array, fxCol: Int8Array,
): { ok: boolean; maxChange: number } {
  const { W, H, rows, cols } = p;
  const newR = new Float64Array(W * H);
  const newC = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) { aRow[x] = msgC[y * W + x]!; fxRow[x] = fixed[y * W + x]!; }
    const m = lineMarginals(W, rows[y]!, aRow, fxRow);
    if (m === null) return { ok: false, maxChange: 0 };
    for (let x = 0; x < W; x++) {
      if (fixed[y * W + x] !== -1) continue;
      const mm = Math.min(Math.max(m[x]!, 1e-9), 1 - 1e-9);
      newR[y * W + x] = Math.min(20, Math.max(-20, Math.log(mm / (1 - mm)) - aRow[x]!));
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { aCol[y] = msgR[y * W + x]!; fxCol[y] = fixed[y * W + x]!; }
    const m = lineMarginals(H, cols[x]!, aCol, fxCol);
    if (m === null) return { ok: false, maxChange: 0 };
    for (let y = 0; y < H; y++) {
      if (fixed[y * W + x] !== -1) continue;
      const mm = Math.min(Math.max(m[y]!, 1e-9), 1 - 1e-9);
      newC[y * W + x] = Math.min(20, Math.max(-20, Math.log(mm / (1 - mm)) - aCol[y]!));
    }
  }
  budget.spend(2 * (W + H));
  let maxChange = 0;
  for (let i = 0; i < W * H; i++) {
    const nr = 0.5 * msgR[i]! + 0.5 * newR[i]!;
    const nc = 0.5 * msgC[i]! + 0.5 * newC[i]!;
    maxChange = Math.max(maxChange, Math.abs(nr - msgR[i]!), Math.abs(nc - msgC[i]!));
    msgR[i] = nr;
    msgC[i] = nc;
  }
  return { ok: true, maxChange };
}

// Run BP until the messages settle (maxChange < eps) or maxSweeps.
// Returns the per-cell belief (row + column message) or null on
// infeasibility / exhausted budget.
function bpBeliefs(
  p: Puzzle, fixed: Int8Array, budget: Budget, maxSweeps: number, eps: number,
  msgR: Float64Array, msgC: Float64Array,
): Float64Array | null {
  const { W, H } = p;
  const aRow = new Float64Array(W);
  const fxRow = new Int8Array(W);
  const aCol = new Float64Array(H);
  const fxCol = new Int8Array(H);
  for (let s = 0; s < maxSweeps; s++) {
    if (budget.left <= 0) return null;
    const r = bpSweep(p, fixed, msgR, msgC, budget, aRow, fxRow, aCol, fxCol);
    if (!r.ok) return null;
    if (r.maxChange < eps) break;
  }
  const b = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) b[i] = msgR[i]! + msgC[i]!;
  return b;
}

// ---- decimation --------------------------------------------------------
// Fix cells in batches by belief strength, re-running BP after each
// batch. Stops after maxRounds batches, when no cell is believed enough
// (stall), when BP finds a line infeasible, or when the budget is spent.
//
// Note: an earlier variant committed each batch in chunks with a
// line-feasibility check and bisection on contradiction. It was tried
// and reverted (2 Des ~20:05 WIB): it did not raise the self-made-set
// score (7/10 -> 7/10 and 7/10 -> 6/10) and roughly doubled the time,
// because a wrong cell often creates no line contradiction until many
// more cells are fixed, so the check catches it too late while the
// checks themselves burn the work budget. The plain batch commit stays.
type DecResult =
  | { status: 'solved'; fixed: Int8Array }
  | { status: 'stalled' | 'contradiction'; fixed: Int8Array };

function decimate(
  p: Puzzle, budget: Budget, maxRounds: number, sweeps: number, eps: number,
  thresh: number, minBest: number, roundCap: number,
): DecResult {
  const { W, H } = p;
  const N = W * H;
  const fixed = new Int8Array(N).fill(-1);
  const msgR = new Float64Array(N);
  const msgC = new Float64Array(N);
  let rounds = 0;
  for (;;) {
    if (rounds >= maxRounds || rounds >= roundCap || budget.left <= 0) return { status: 'stalled', fixed };
    const b = bpBeliefs(p, fixed, budget, sweeps, eps, msgR, msgC);
    if (b === null) return { status: 'contradiction', fixed };
    let bestI = -1;
    let bestB = 0;
    const batch: number[] = [];
    for (let i = 0; i < N; i++) {
      if (fixed[i] !== -1) continue;
      const ab = Math.abs(b[i]!);
      if (ab > bestB) { bestB = ab; bestI = i; }
      if (ab > thresh) batch.push(i);
    }
    if (batch.length === 0) {
      if (bestI < 0) break;
      if (bestB < minBest) return { status: 'stalled', fixed };
      batch.push(bestI);
    }
    for (const i of batch) fixed[i] = b[i]! > 0 ? FILLED : EMPTY;
    rounds++;
    let done = true;
    for (let i = 0; i < N; i++) if (fixed[i] === -1) { done = false; break; }
    if (done) {
      const grid = new Int8Array(N);
      for (let i = 0; i < N; i++) grid[i] = fixed[i] === FILLED ? FILLED : EMPTY;
      return { status: verify(p, grid) ? 'solved' : 'contradiction', fixed };
    }
  }
  const grid = new Int8Array(N);
  for (let i = 0; i < N; i++) grid[i] = fixed[i] === FILLED ? FILLED : EMPTY;
  return { status: verify(p, grid) ? 'solved' : 'stalled', fixed };
}

function fixedToGrid(fixed: Int8Array): Int8Array {
  const g = new Int8Array(fixed.length);
  for (let i = 0; i < fixed.length; i++) g[i] = fixed[i] === -1 ? UNKNOWN : fixed[i]!;
  return g;
}

// ---- per-puzzle portfolio ------------------------------------------------
// Attempts run cheap-first; each is capped in work units, a per-puzzle
// cap stops a hard puzzle from starving the rest, and the shared budget
// stops new attempts when spent. Returns a grid (solved when possible)
// and whether it verified.
//
// Measured on practice (prototypes, kit line solver): probing cracks the
// 40-50 puzzles but is useless on 60-70 (leaves ~4000 unknowns), while
// BP decimation with an early stop + residual DFS solves the big ones
// (MAXR=2/60 sweeps: i007, i009; MAXR=3/60: i010) and BP-order DFS
// solves i007/i008. So small puzzles get probe+DFS first, big puzzles
// go straight to the BP portfolio.
const PUZZLE_CAP = 150000;

function solvePuzzle(p: Puzzle, budget: Budget): { grid: Int8Array; solved: boolean } {
  const { W, H } = p;
  const N = W * H;
  const spent0 = budget.used;
  const puzzleLeft = (): number => PUZZLE_CAP - (budget.used - spent0);
  let best = new Int8Array(N); // best partial grid seen (most cells decided)
  let bestKnown = -1;
  const consider = (g: Int8Array): void => {
    let known = 0;
    for (let i = 0; i < N; i++) if (g[i] !== UNKNOWN) known++;
    if (known > bestKnown) { bestKnown = known; best = g.slice(); }
  };
  const empty = new Int8Array(N);
  const big = N > 2200;

  const tryDec = (a: { maxRounds: number; sweeps: number; eps: number; thresh: number; roundCap: number }): boolean => {
    const dec = decimate(p, budget, a.maxRounds, a.sweeps, a.eps, a.thresh, 0.3, a.roundCap);
    if (dec.status === 'solved') {
      const g = fixedToGrid(dec.fixed);
      if (verify(p, g)) { best = g; return true; }
    }
    if (dec.status === 'stalled') {
      const g0 = fixedToGrid(dec.fixed);
      consider(g0);
      const d = dfs(p, g0, budget, 30000, 500, null, () => FILLED);
      if (d.grid !== null && verify(p, d.grid)) { best = d.grid; return true; }
    }
    return false;
  };

  // Small/medium only: line solving + probing + MRV DFS.
  if (!big && budget.left > 0 && puzzleLeft() > 0) {
    const g = empty.slice();
    const pr = probe(p, g, budget, 120000);
    consider(g);
    if (pr.status === 'solved' && verify(p, g)) return { grid: g, solved: true };
    if (pr.status === 'stuck') {
      const d = dfs(p, g, budget, 60000, 2000, null, () => FILLED);
      consider(g);
      if (d.grid !== null && verify(p, d.grid)) return { grid: d.grid, solved: true };
    }
  }

  // Big puzzles (and small ones probe could not finish): BP portfolio.
  // B1/B2: sharp BP, early-stop decimation + residual DFS.
  if (budget.left > 0 && puzzleLeft() > 0) {
    if (tryDec({ maxRounds: 2, sweeps: 60, eps: 0.005, thresh: 3.5, roundCap: 60 })) return { grid: best, solved: true };
  }
  if (budget.left > 0 && puzzleLeft() > 0) {
    if (tryDec({ maxRounds: 3, sweeps: 60, eps: 0.005, thresh: 3.5, roundCap: 60 })) return { grid: best, solved: true };
  }
  // B3: BP beliefs once, DFS in belief order (most certain cell first).
  if (budget.left > 0 && puzzleLeft() > 0) {
    const fixed = new Int8Array(N).fill(-1);
    const msgR = new Float64Array(N);
    const msgC = new Float64Array(N);
    const b = bpBeliefs(p, fixed, budget, 25, 0.02, msgR, msgC);
    if (b !== null) {
      const order = Array.from({ length: N }, (_, i) => i).sort((x, y) => Math.abs(b[y]!) - Math.abs(b[x]!));
      const d = dfs(p, empty, budget, 60000, 3000, order, (cell) => (b[cell]! >= 0 ? FILLED : EMPTY));
      if (d.grid !== null && verify(p, d.grid)) return { grid: d.grid, solved: true };
    }
  }
  // B4/B5: looser BP decimation, then stricter threshold.
  if (budget.left > 0 && puzzleLeft() > 0) {
    if (tryDec({ maxRounds: 2, sweeps: 25, eps: 0.02, thresh: 3.5, roundCap: 60 })) return { grid: best, solved: true };
  }
  if (budget.left > 0 && puzzleLeft() > 0) {
    if (tryDec({ maxRounds: 1000, sweeps: 25, eps: 0.02, thresh: 6, roundCap: 40 })) return { grid: best, solved: true };
  }
  // (An earlier B6, full decimation at thresh 3.5, was dropped: it never
  // won a puzzle in the practice or self-made sets and burned several
  // seconds per failing puzzle.)
  return { grid: best, solved: false };
}

// ---- main ---------------------------------------------------------------
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Global work budget for the whole set (line-solve units). Puzzles are
// answered in input order (small first), so cheap wins never starve.
const budget = new Budget(1100000);
for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(p, budget);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, grid));
}
