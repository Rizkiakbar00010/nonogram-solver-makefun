// Nonogram solver for make.fun — own TypeScript implementation.
//
// Algorithm design (inspired by the published approach of the MIT-licensed
// FastNonogramSolver by hyouv, reimplemented here from scratch in TypeScript):
//   1. a bit-parallel complete line solver (forward/backward DP over block
//      positions, whole lines as 3-word bitmasks);
//   2. propagation of forced cells to a fixpoint, with a direct-mapped cache
//      of line results;
//   3. full probing: try both values of every unknown cell, keep what both
//      branches agree on, with trail-based undo and stamp-based skipping;
//   4. DFS that probes at every node and branches on the cell with the best
//      probe-gain score, with deterministic Luby restarts and seeded noise.
//
// Deterministic by construction: no wall clock is read anywhere, no
// Math.random — all randomness comes from a fixed-seed xorshift generator,
// and every search is bounded by deterministic work counters (nodes / probes
// / line solves), so two runs of the same input write identical bytes.
// A per-puzzle work budget (scaled by puzzle size) plus a global work budget
// across the set keeps the whole run inside the 60 s wall; a puzzle whose
// budget runs out still gets a format-valid grid (its known cells, unknowns
// as '.'), so the entry always answers every instance.
//
// Scoring is all-or-nothing per puzzle (1,000 points for a grid satisfying
// every clue, 0 otherwise, no partial credit, no time term), and exact ties
// break to the smaller entry — so the entry is kept to this one file plus
// the LICENSE, and the budget is spent on exact solving, not on polishing
// near-miss grids.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// 3-word bitmasks (96 bits; lines are at most 70 cells plus 2 virtual
// positions in the line solver). A mask is three 32-bit words in an
// Int32Array at offset 3*i: word 0 = bits 0..31, word 1 = bits 32..63,
// word 2 = bits 64..95. Plain 32-bit ops are far faster than BigInt here.
// ---------------------------------------------------------------------------
const WORDS = 3;
const MAXK = 72; // max blocks in one line (n <= 70)

// 16-bit reverse / popcount tables.
const REV16 = new Uint16Array(65536);
const POP16 = new Uint8Array(65536);
for (let i = 0; i < 65536; i++) {
  let r = 0;
  let x = i;
  for (let b = 0; b < 16; b++) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  REV16[i] = r;
  POP16[i] = (i & 1) + POP16[i >> 1];
}

// One flat scratch array for the line solver. Single masks live at fixed
// offsets; the St/P/R arrays (one 3-word mask per block index) follow.
const SC = new Int32Array(64 * WORDS + 6 * (MAXK + 1) * WORDS);
const O_NB = 0;
const O_NWM = 3;
const O_LIM = 6;
const O_LIM1 = 9;
const O_CELLSN = 12;
const O_NBM = 15;
const O_CANB = 18;
const O_CANW = 21;
const O_T = 24;
const O_V = 27;
const O_G = 30;
const O_G2 = 33;
const O_H = 36;
const O_TMP = 39;
const O_TMP2 = 42;
const O_TMP3 = 45;
const O_BM = 48;
const O_WM = 51;
const O_B = 54;
const O_W = 57;
const O_OUTB = 60;
const O_OUTW = 63;
const O_ARR = 64 * WORDS;
function arrOff(a: number, j: number): number {
  return O_ARR + (a * (MAXK + 1) + j) * WORDS;
}
const A_ST = 0;
const A_P = 1;
const A_R = 2;
const A_ST2 = 3;
const A_P2 = 4;
const A_R2 = 5;

function popcount3(o: number): number {
  let c = 0;
  for (let w = 0; w < WORDS; w++) {
    const v = SC[o + w]!;
    c += POP16[v & 0xffff] + POP16[(v >>> 16) & 0xffff];
  }
  return c;
}
function isZero3(o: number): boolean {
  return SC[o] === 0 && SC[o + 1] === 0 && SC[o + 2] === 0;
}
function testBit3(o: number, i: number): boolean {
  return ((SC[o + (i >> 5)]! >>> (i & 31)) & 1) === 1;
}
function setBit3(o: number, i: number): void {
  SC[o + (i >> 5)] = SC[o + (i >> 5)]! | (1 << (i & 31));
}
function copyInto(d: number, arr: Int32Array, off: number): void {
  SC[d] = arr[off]!;
  SC[d + 1] = arr[off + 1]!;
  SC[d + 2] = arr[off + 2]!;
}
function copyOut(arr: Int32Array, off: number, s: number): void {
  arr[off] = SC[s]!;
  arr[off + 1] = SC[s + 1]!;
  arr[off + 2] = SC[s + 2]!;
}
function copy3(d: number, x: number): void {
  SC[d] = SC[x]!;
  SC[d + 1] = SC[x + 1]!;
  SC[d + 2] = SC[x + 2]!;
}
function zero3(d: number): void {
  SC[d] = 0;
  SC[d + 1] = 0;
  SC[d + 2] = 0;
}
function and3(d: number, x: number, y: number): void {
  SC[d] = SC[x]! & SC[y]!;
  SC[d + 1] = SC[x + 1]! & SC[y + 1]!;
  SC[d + 2] = SC[x + 2]! & SC[y + 2]!;
}
function or3(d: number, x: number, y: number): void {
  SC[d] = SC[x]! | SC[y]!;
  SC[d + 1] = SC[x + 1]! | SC[y + 1]!;
  SC[d + 2] = SC[x + 2]! | SC[y + 2]!;
}
function notAll3(d: number, x: number): void {
  SC[d] = ~SC[x]!;
  SC[d + 1] = ~SC[x + 1]!;
  SC[d + 2] = ~SC[x + 2]!;
}
function notMasked3(d: number, x: number, m: number): void {
  SC[d] = ~SC[x]! & SC[m]!;
  SC[d + 1] = ~SC[x + 1]! & SC[m + 1]!;
  SC[d + 2] = ~SC[x + 2]! & SC[m + 2]!;
}
function shl3(d: number, x: number, k: number): void {
  if (k === 0) {
    copy3(d, x);
    return;
  }
  const ws = k >> 5;
  const bs = k & 31;
  for (let w = WORDS - 1; w >= 0; w--) {
    let v = 0;
    const s = w - ws;
    if (s >= 0) {
      v = SC[x + s]! << bs;
      if (bs !== 0 && s - 1 >= 0) v |= SC[x + s - 1]! >>> (32 - bs);
    }
    SC[d + w] = v | 0;
  }
}
function shr3(d: number, x: number, k: number): void {
  if (k === 0) {
    copy3(d, x);
    return;
  }
  const ws = k >> 5;
  const bs = k & 31;
  for (let w = 0; w < WORDS; w++) {
    let v = 0;
    const s = w + ws;
    if (s < WORDS) {
      v = SC[x + s]! >>> bs;
      if (bs !== 0 && s + 1 < WORDS) v |= SC[x + s + 1]! << (32 - bs);
    }
    SC[d + w] = v | 0;
  }
}
function add3(d: number, x: number, y: number): void {
  let carry = 0;
  for (let w = 0; w < WORDS; w++) {
    const s = (SC[x + w]! >>> 0) + (SC[y + w]! >>> 0) + carry;
    SC[d + w] = s | 0;
    carry = s >= 4294967296 ? 1 : 0;
  }
}
// Mirror: bit t -> bit (n - t) for t in [0, n].
function mirror3(d: number, x: number, n: number): void {
  zero3(d);
  for (let o = 0; o < n; o += 16) {
    const chunk = (SC[x + (o >> 5)]! >>> (o & 31)) & 0xffff;
    const rv = REV16[chunk]!;
    // rv bit j is input bit (o + 15 - j); it belongs at n - (o + 15 - j).
    const p = n - o - 16 + 1;
    if (p >= 0) {
      const w = p >> 5;
      const b = p & 31;
      SC[d + w] = SC[d + w]! | (rv << b);
      if (b !== 0 && w + 1 < WORDS) SC[d + w + 1] = SC[d + w + 1]! | (rv >>> (32 - b));
    } else {
      SC[d] = SC[d]! | (rv >>> -p);
    }
  }
}
function forEachBit3(o: number, f: (i: number) => void): void {
  for (let w = 0; w < WORDS; w++) {
    let v = SC[o + w]!;
    while (v !== 0) {
      const low = v & -v;
      const b = 31 - Math.clz32(low);
      f(w * 32 + b);
      v ^= low;
    }
  }
}
function ones3(d: number, n: number): void {
  for (let w = 0; w < WORDS; w++) {
    const lo = w * 32;
    if (n >= lo + 32) SC[d + w] = -1;
    else if (n <= lo) SC[d + w] = 0;
    else SC[d + w] = ((1 << (n - lo)) - 1) | 0;
  }
}

// ---------------------------------------------------------------------------
// Bit-parallel complete line solver.
// For a line of length n with clue c[0..k-1] and known cells (B/W as 3-word
// masks at bOff/wOff in the caller's arrays — here always SC offsets), computes
// every cell filled in all completions (outB) and every cell empty in all
// completions (outW), or reports a conflict (returns false).
// ---------------------------------------------------------------------------
const RC = new Int32Array(MAXK); // reversed clue scratch
function fillRight(d: number, s: number, m: number): void {
  // E = S & M; ((M + E) ^ M) | S
  and3(O_TMP, s, m);
  add3(O_TMP2, m, O_TMP);
  SC[O_TMP2] ^= SC[m]!;
  SC[O_TMP2 + 1] ^= SC[m + 1]!;
  SC[O_TMP2 + 2] ^= SC[m + 2]!;
  or3(d, O_TMP2, s);
}
function runsMask(d: number, nwm: number, c: number): void {
  copy3(d, nwm);
  let len = 1;
  while (2 * len <= c) {
    shr3(O_TMP, d, len);
    and3(d, d, O_TMP);
    len *= 2;
  }
  if (len < c) {
    shr3(O_TMP, d, c - len);
    and3(d, d, O_TMP);
  }
}
function spread(d: number, v: number, c: number): void {
  copy3(d, v);
  let len = 1;
  while (2 * len <= c) {
    shl3(O_TMP, d, len);
    or3(d, d, O_TMP);
    len *= 2;
  }
  if (len < c) {
    shl3(O_TMP, d, c - len);
    or3(d, d, O_TMP);
  }
}

// The caller's B/W masks are copied into SC slots O_B/O_W first (they live
// in the engine's own state arrays). Forward reads the clue from `clues` at
// `coff + j`, and B/W from SC at bOff/wOff.
function forward(
  n: number, clues: Int32Array, coff: number, k: number,
  bOff: number, wOff: number, St: number, P: number, R: number,
): boolean {
  notAll3(O_NB, bOff);
  notMasked3(O_NWM, wOff, O_CELLSN);
  const p0 = arrOff(P, 0);
  SC[p0] = 1;
  SC[p0 + 1] = 0;
  SC[p0 + 2] = 0;
  fillRight(arrOff(R, 0), p0, O_NB);
  and3(arrOff(R, 0), arrOff(R, 0), O_LIM);
  for (let j = 0; j < k; j++) {
    const cj = clues[coff + j]!;
    // St[j] = R[j] & runs(NWm, cj) & (NB >> cj)
    runsMask(O_TMP3, O_NWM, cj);
    shr3(O_TMP2, O_NB, cj);
    and3(O_TMP, arrOff(R, j), O_TMP3);
    and3(arrOff(St, j), O_TMP, O_TMP2);
    if (isZero3(arrOff(St, j))) return false;
    // P[j+1] = St[j] << (cj + 1)
    shl3(arrOff(P, j + 1), arrOff(St, j), cj + 1);
    // R[j+1] = fillRight(P[j+1], NB) & lim
    fillRight(arrOff(R, j + 1), arrOff(P, j + 1), O_NB);
    and3(arrOff(R, j + 1), arrOff(R, j + 1), O_LIM);
  }
  return testBit3(arrOff(R, k), n + 1);
}

// B/W are 3-word masks in the caller's arrays at bOff/wOff; outB/outW are
// written to the caller's arrays at outBOff/outWOff. Returns false on conflict.
function solveLine(
  n: number, clues: Int32Array, coff: number, k: number,
  Barr: Int32Array, bOff: number, Warr: Int32Array, wOff: number,
  outB: Int32Array, outBOff: number, outW: Int32Array, outWOff: number,
): boolean {
  copyInto(O_B, Barr, bOff);
  copyInto(O_W, Warr, wOff);
  ones3(O_CELLSN, n);
  ones3(O_LIM, n + 2);
  ones3(O_LIM1, n + 1);
  if (!forward(n, clues, coff, k, O_B, O_W, A_ST, A_P, A_R)) return false;
  for (let j = 0; j < k; j++) RC[j] = clues[coff + k - 1 - j]!;
  mirror3(O_TMP, O_B, n);
  shr3(O_BM, O_TMP, 1);
  mirror3(O_TMP, O_W, n);
  shr3(O_WM, O_TMP, 1);
  if (!forward(n, RC, 0, k, O_BM, O_WM, A_ST2, A_P2, A_R2)) return false;
  notAll3(O_NBM, O_BM);
  notAll3(O_NB, O_B);
  zero3(O_CANB);
  for (let j = 0; j < k; j++) {
    // T = mirror(R2[k-1-j] & lim1, n); V = St[j] & (T >> cj); canB |= spread(V, cj)
    and3(O_TMP, arrOff(A_R2, k - 1 - j), O_LIM1);
    mirror3(O_T, O_TMP, n);
    shr3(O_TMP2, O_T, clues[coff + j]!);
    and3(O_V, arrOff(A_ST, j), O_TMP2);
    spread(O_TMP3, O_V, clues[coff + j]!);
    or3(O_CANB, O_CANB, O_TMP3);
  }
  zero3(O_CANW);
  for (let j = 0; j <= k; j++) {
    // G = (j==0 ? R[0] : ((P[j]>>1)|R[j])) & NB & cellsN
    if (j === 0) {
      copy3(O_G, arrOff(A_R, 0));
    } else {
      shr3(O_TMP, arrOff(A_P, j), 1);
      or3(O_TMP2, O_TMP, arrOff(A_R, j));
      copy3(O_G, O_TMP2);
    }
    and3(O_G, O_G, O_NB);
    and3(O_G, O_G, O_CELLSN);
    const m = k - j;
    if (m === 0) {
      copy3(O_G2, arrOff(A_R2, 0));
    } else {
      shr3(O_TMP, arrOff(A_P2, m), 1);
      or3(O_TMP2, O_TMP, arrOff(A_R2, m));
      copy3(O_G2, O_TMP2);
    }
    and3(O_G2, O_G2, O_NBM);
    and3(O_G2, O_G2, O_CELLSN);
    // H = mirror(G2, n) >> 1
    mirror3(O_TMP, O_G2, n);
    shr3(O_H, O_TMP, 1);
    // canW |= G & H
    and3(O_TMP, O_G, O_H);
    or3(O_CANW, O_CANW, O_TMP);
  }
  and3(O_CANB, O_CANB, O_CELLSN);
  and3(O_CANW, O_CANW, O_CELLSN);
  notMasked3(O_OUTB, O_CANW, O_CELLSN);
  notMasked3(O_OUTW, O_CANB, O_CELLSN);
  copyOut(outB, outBOff, O_OUTB);
  copyOut(outW, outWOff, O_OUTW);
  return true;
}

// ---------------------------------------------------------------------------
// Seeded PRNG (xorshift64, fixed seed) — deterministic noise for restarts.
// ---------------------------------------------------------------------------
let rngState = 0x2545f4914f6cdd1dn;
function urand(): number {
  rngState ^= rngState << 13n;
  rngState ^= rngState >> 7n;
  rngState ^= rngState << 17n;
  rngState &= (1n << 128n) - 1n;
  return Number(rngState >> 11n) / 9007199254740992;
}
function luby(i: number): number {
  let size = 1;
  let seq = 0;
  while (size < i + 1) {
    seq++;
    size = 2 * size + 1;
  }
  while (size - 1 !== i) {
    size = (size - 1) >> 1;
    seq--;
    i = i % size;
  }
  return 1 << seq;
}

// ---------------------------------------------------------------------------
// Engine: propagation + full probing + DFS with restarts.
// State: for every line (rows 0..H-1, then columns H..H+W-1) two 3-word masks
// of known filled (B) and known empty (W) cells, in Int32Arrays of length L*3.
// ---------------------------------------------------------------------------
const S_CONFLICT = 0;
const S_UNSOLVED = 1;
const S_SOLVED = 2;
const S_ABORT = 3;

interface ProbeInfo {
  stamp: number;
  gainB: number;
  gainW: number;
}
interface TrailEnt {
  l: number;
  b0: number;
  b1: number;
  b2: number;
  w0: number;
  w1: number;
  w2: number;
}
interface EngineState {
  B: Int32Array;
  W: Int32Array;
  known: number;
}

function forEachBitArr(a: Int32Array, o: number, f: (i: number) => void): void {
  for (let w = 0; w < WORDS; w++) {
    let v = a[o + w]!;
    while (v !== 0) {
      const low = v & -v;
      const b = 31 - Math.clz32(low);
      f(w * 32 + b);
      v ^= low;
    }
  }
}
function popcountArr(a: Int32Array, o: number): number {
  let c = 0;
  for (let w = 0; w < WORDS; w++) {
    const v = a[o + w]!;
    c += POP16[v & 0xffff] + POP16[(v >>> 16) & 0xffff];
  }
  return c;
}

class Engine {
  H: number;
  W: number;
  L: number;
  total: number;
  len: Int32Array;
  coff: Int32Array;
  ccnt: Int32Array;
  clues: Int32Array;
  // direct-mapped line cache (65536 entries)
  cLine: Int32Array;
  cB: Int32Array;
  cW: Int32Array;
  cOB: Int32Array;
  cOW: Int32Array;
  cOk: Uint8Array;
  dirty: Uint8Array;
  fifo: Int32Array;
  fh: number;
  ndirty: number;
  trackTouched: boolean;
  touched: bigint;
  trailing: boolean;
  epoch: number;
  lineEpoch: Int32Array;
  trail: TrailEnt[];
  resB: TrailEnt[];
  posB: Int32Array;
  gstamp: number;
  lineStamp: Int32Array;
  pinfo: ProbeInfo[];
  ptouched: bigint[];
  nodes: number;
  probes: number;
  lineSolves: number;
  cacheHits: number;
  probeSkips: number;
  nodeLimit: number;
  probeLimit: number;
  restartBudget: number;
  runNodes: number;
  restartHit: boolean;
  aborted: boolean;
  noise: number;
  valueOrder: number;
  solution: Uint8Array | null;
  savePinfo: ProbeInfo[][];
  savePtouched: bigint[][];
  saveStamp: Int32Array[];
  ob: Int32Array;
  ow: Int32Array;
  nbArr: Int32Array;
  nwArr: Int32Array;

  constructor(H: number, W: number, rows: number[][], cols: number[][]) {
    this.H = H;
    this.W = W;
    this.L = H + W;
    this.total = H * W;
    this.len = new Int32Array(this.L);
    this.coff = new Int32Array(this.L);
    this.ccnt = new Int32Array(this.L);
    const clueList: number[] = [];
    for (let l = 0; l < this.L; l++) {
      const c = l < H ? rows[l]! : cols[l - H]!;
      this.len[l] = l < H ? W : H;
      this.coff[l] = clueList.length;
      this.ccnt[l] = c.length;
      for (const x of c) clueList.push(x);
    }
    this.clues = Int32Array.from(clueList);
    const cacheSize = 1 << 16;
    this.cLine = new Int32Array(cacheSize).fill(-1);
    this.cB = new Int32Array(cacheSize * WORDS);
    this.cW = new Int32Array(cacheSize * WORDS);
    this.cOB = new Int32Array(cacheSize * WORDS);
    this.cOW = new Int32Array(cacheSize * WORDS);
    this.cOk = new Uint8Array(cacheSize);
    this.dirty = new Uint8Array(this.L);
    this.fifo = new Int32Array(this.L);
    this.fh = 0;
    this.ndirty = 0;
    this.trackTouched = false;
    this.touched = 0n;
    this.trailing = false;
    this.epoch = 1;
    this.lineEpoch = new Int32Array(this.L);
    this.trail = [];
    this.resB = [];
    this.posB = new Int32Array(this.L).fill(-1);
    this.gstamp = 1;
    this.lineStamp = new Int32Array(this.L);
    this.pinfo = new Array(this.total);
    for (let i = 0; i < this.total; i++) this.pinfo[i] = { stamp: 0, gainB: 0, gainW: 0 };
    this.ptouched = new Array(this.total).fill(0n);
    this.nodes = 0;
    this.probes = 0;
    this.lineSolves = 0;
    this.cacheHits = 0;
    this.probeSkips = 0;
    this.nodeLimit = -1;
    this.probeLimit = -1;
    this.restartBudget = -1;
    this.runNodes = 0;
    this.restartHit = false;
    this.aborted = false;
    this.noise = 0;
    this.valueOrder = 0;
    this.solution = null;
    this.savePinfo = [];
    this.savePtouched = [];
    this.saveStamp = [];
    this.ob = new Int32Array(WORDS);
    this.ow = new Int32Array(WORDS);
    this.nbArr = new Int32Array(WORDS);
    this.nwArr = new Int32Array(WORDS);
  }

  newState(): EngineState {
    return { B: new Int32Array(this.L * WORDS), W: new Int32Array(this.L * WORDS), known: 0 };
  }

  copyState(s: EngineState): EngineState {
    return { B: s.B.slice(), W: s.W.slice(), known: s.known };
  }

  cellState(s: EngineState, r: number, c: number): number {
    const o = r * WORDS + (c >> 5);
    const bit = 1 << (c & 31);
    if ((s.B[o]! & bit) !== 0) return 1;
    if ((s.W[o]! & bit) !== 0) return 0;
    return -1;
  }

  push(l: number): void {
    if (this.dirty[l]) return;
    this.dirty[l] = 1;
    let pos = this.fh + this.ndirty;
    if (pos >= this.L) pos -= this.L;
    this.fifo[pos] = l;
    this.ndirty++;
  }

  pop(): number {
    const l = this.fifo[this.fh]!;
    this.fh++;
    if (this.fh === this.L) this.fh = 0;
    this.dirty[l] = 0;
    this.ndirty--;
    return l;
  }

  clearQueue(): void {
    this.dirty.fill(0);
    this.ndirty = 0;
    this.fh = 0;
  }

  pushAll(): void {
    for (let l = 0; l < this.L; l++) this.push(l);
  }

  save(s: EngineState, l: number): void {
    if (this.trailing && this.lineEpoch[l] !== this.epoch) {
      this.lineEpoch[l] = this.epoch;
      const o = l * WORDS;
      this.trail.push({
        l,
        b0: s.B[o]!, b1: s.B[o + 1]!, b2: s.B[o + 2]!,
        w0: s.W[o]!, w1: s.W[o + 1]!, w2: s.W[o + 2]!,
      });
    }
  }

  undo(s: EngineState): void {
    for (const t of this.trail) {
      const o = t.l * WORDS;
      s.B[o] = t.b0;
      s.B[o + 1] = t.b1;
      s.B[o + 2] = t.b2;
      s.W[o] = t.w0;
      s.W[o + 1] = t.w1;
      s.W[o + 2] = t.w2;
    }
  }

  hashKey(l: number, B: Int32Array, bOff: number, W: Int32Array, wOff: number): number {
    let h = Math.imul(B[bOff]! ^ W[wOff]!, 0x9e3779b1) ^ Math.imul(B[bOff + 1]! ^ W[wOff + 1]!, 0x85ebca6b) ^ Math.imul(B[bOff + 2]! ^ W[wOff + 2]!, 0xc2b2ae35) ^ (l + 1);
    h ^= h >>> 15;
    h = Math.imul(h, 0x2c1b3c6d);
    h ^= h >>> 12;
    return h & 0xffff;
  }

  // Solve line l under (B, W); results into this.ob / this.ow. False on conflict.
  solveLineCached(l: number, s: EngineState): boolean {
    const bOff = l * WORDS;
    const idx = this.hashKey(l, s.B, bOff, s.W, bOff);
    const e3 = idx * WORDS;
    if (
      this.cLine[idx] === l &&
      this.cB[e3] === s.B[bOff] && this.cB[e3 + 1] === s.B[bOff + 1] && this.cB[e3 + 2] === s.B[bOff + 2] &&
      this.cW[e3] === s.W[bOff] && this.cW[e3 + 1] === s.W[bOff + 1] && this.cW[e3 + 2] === s.W[bOff + 2]
    ) {
      this.cacheHits++;
      this.ob[0] = this.cOB[e3]!;
      this.ob[1] = this.cOB[e3 + 1]!;
      this.ob[2] = this.cOB[e3 + 2]!;
      this.ow[0] = this.cOW[e3]!;
      this.ow[1] = this.cOW[e3 + 1]!;
      this.ow[2] = this.cOW[e3 + 2]!;
      return this.cOk[idx] === 1;
    }
    this.lineSolves++;
    const ok = solveLine(
      this.len[l]!, this.clues, this.coff[l]!, this.ccnt[l]!,
      s.B, bOff, s.W, bOff, this.ob, 0, this.ow, 0,
    );
    this.cLine[idx] = l;
    this.cB[e3] = s.B[bOff]!;
    this.cB[e3 + 1] = s.B[bOff + 1]!;
    this.cB[e3 + 2] = s.B[bOff + 2]!;
    this.cW[e3] = s.W[bOff]!;
    this.cW[e3 + 1] = s.W[bOff + 1]!;
    this.cW[e3 + 2] = s.W[bOff + 2]!;
    this.cOB[e3] = this.ob[0]!;
    this.cOB[e3 + 1] = this.ob[1]!;
    this.cOB[e3 + 2] = this.ob[2]!;
    this.cOW[e3] = this.ow[0]!;
    this.cOW[e3 + 1] = this.ow[1]!;
    this.cOW[e3 + 2] = this.ow[2]!;
    this.cOk[idx] = ok ? 1 : 0;
    return ok;
  }

  // Run dirty lines to a fixpoint. Returns false on conflict.
  propagate(s: EngineState): boolean {
    const nb = this.nbArr;
    const nw = this.nwArr;
    while (this.ndirty > 0) {
      const l = this.pop();
      if (this.trackTouched) this.touched |= 1n << BigInt(l);
      if (!this.solveLineCached(l, s)) {
        this.clearQueue();
        return false;
      }
      const o = l * WORDS;
      nb[0] = this.ob[0]! & ~s.B[o]!;
      nb[1] = this.ob[1]! & ~s.B[o + 1]!;
      nb[2] = this.ob[2]! & ~s.B[o + 2]!;
      nw[0] = this.ow[0]! & ~s.W[o]!;
      nw[1] = this.ow[1]! & ~s.W[o + 1]!;
      nw[2] = this.ow[2]! & ~s.W[o + 2]!;
      if (nb[0] === 0 && nb[1] === 0 && nb[2] === 0 && nw[0] === 0 && nw[1] === 0 && nw[2] === 0) continue;
      this.save(s, l);
      s.B[o] |= this.ob[0]!;
      s.B[o + 1] |= this.ob[1]!;
      s.B[o + 2] |= this.ob[2]!;
      s.W[o] |= this.ow[0]!;
      s.W[o + 1] |= this.ow[1]!;
      s.W[o + 2] |= this.ow[2]!;
      s.known += popcountArr(nb, 0) + popcountArr(nw, 0);
      if (l < this.H) {
        const row = l;
        forEachBitArr(nb, 0, (c) => {
          const co = (this.H + c) * WORDS + (row >> 5);
          this.save(s, this.H + c);
          s.B[co] = s.B[co]! | (1 << (row & 31));
          this.push(this.H + c);
        });
        forEachBitArr(nw, 0, (c) => {
          const co = (this.H + c) * WORDS + (row >> 5);
          this.save(s, this.H + c);
          s.W[co] = s.W[co]! | (1 << (row & 31));
          this.push(this.H + c);
        });
      } else {
        const col = l - this.H;
        forEachBitArr(nb, 0, (r2) => {
          const co = r2 * WORDS + (col >> 5);
          this.save(s, r2);
          s.B[co] = s.B[co]! | (1 << (col & 31));
          this.push(r2);
        });
        forEachBitArr(nw, 0, (r2) => {
          const co = r2 * WORDS + (col >> 5);
          this.save(s, r2);
          s.W[co] = s.W[co]! | (1 << (col & 31));
          this.push(r2);
        });
      }
    }
    return true;
  }

  assign(s: EngineState, r: number, c: number, v: number): void {
    this.save(s, r);
    this.save(s, this.H + c);
    const ro = r * WORDS + (c >> 5);
    const co = (this.H + c) * WORDS + (r >> 5);
    if (v === 1) {
      s.B[ro] = s.B[ro]! | (1 << (c & 31));
      s.B[co] = s.B[co]! | (1 << (r & 31));
    } else {
      s.W[ro] = s.W[ro]! | (1 << (c & 31));
      s.W[co] = s.W[co]! | (1 << (r & 31));
    }
    s.known++;
    this.push(r);
    this.push(this.H + c);
  }

  stampChanges(oldS: EngineState, cur: EngineState): void {
    this.gstamp++;
    for (let l = 0; l < this.L; l++) {
      const o = l * WORDS;
      if (
        oldS.B[o] !== cur.B[o] || oldS.B[o + 1] !== cur.B[o + 1] || oldS.B[o + 2] !== cur.B[o + 2] ||
        oldS.W[o] !== cur.W[o] || oldS.W[o + 1] !== cur.W[o + 1] || oldS.W[o + 2] !== cur.W[o + 2]
      ) {
        this.lineStamp[l] = this.gstamp;
      }
    }
  }

  probeStillValid(cell: number): boolean {
    const pi = this.pinfo[cell]!;
    if (pi.stamp === 0) return false;
    let t = this.ptouched[cell]!;
    let base = 0;
    while (t !== 0n) {
      const chunk = Number(t & 0xffffffffn);
      let c = chunk;
      while (c !== 0) {
        const low = c & -c;
        const l = base + (31 - Math.clz32(low));
        if (this.lineStamp[l] > pi.stamp) return false;
        c ^= low;
      }
      t >>= 32n;
      base += 32;
    }
    return true;
  }

  recordSolution(s: EngineState): void {
    const g = new Uint8Array(this.total);
    for (let r = 0; r < this.H; r++) {
      const o = r * WORDS;
      for (let c = 0; c < this.W; c++) {
        if ((s.B[o + (c >> 5)]! & (1 << (c & 31))) !== 0) g[r * this.W + c] = 1;
      }
    }
    this.solution = g;
  }

  timeUp(): boolean {
    if (this.probeLimit >= 0 && this.probes > this.probeLimit) this.aborted = true;
    return this.aborted;
  }

  // Probe every unknown cell until no new information.
  probeFixpoint(s: EngineState): number {
    for (;;) {
      let changed = false;
      for (let r = 0; r < this.H; r++) {
        for (let c = 0; c < this.W; c++) {
          if (this.cellState(s, r, c) !== -1) continue;
          const cell = r * this.W + c;
          if (this.probeStillValid(cell)) {
            this.probeSkips++;
            continue;
          }
          if (this.timeUp()) return S_ABORT;
          this.probes++;
          const known0 = s.known;
          this.touched = 0n;
          this.trackTouched = true;
          this.trailing = true;
          // --- filled ---
          this.epoch++;
          this.trail.length = 0;
          this.assign(s, r, c, 1);
          const okB = this.propagate(s);
          const knownB = s.known;
          this.resB.length = 0;
          if (okB) {
            for (const t of this.trail) {
              this.posB[t.l] = this.resB.length;
              const o = t.l * WORDS;
              this.resB.push({
                l: t.l,
                b0: s.B[o]!, b1: s.B[o + 1]!, b2: s.B[o + 2]!,
                w0: s.W[o]!, w1: s.W[o + 1]!, w2: s.W[o + 2]!,
              });
            }
            if (knownB === this.total) {
              this.recordSolution(s);
              this.trailing = false;
              this.trackTouched = false;
              for (const t of this.resB) this.posB[t.l] = -1;
              return S_SOLVED;
            }
          }
          this.undo(s);
          s.known = known0;
          // --- empty ---
          this.epoch++;
          this.trail.length = 0;
          this.assign(s, r, c, 0);
          const okW = this.propagate(s);
          const knownW = s.known;
          this.trailing = false;
          this.trackTouched = false;
          this.ptouched[cell] = this.touched;
          if (okW && knownW === this.total) {
            this.recordSolution(s);
            for (const t of this.resB) this.posB[t.l] = -1;
            return S_SOLVED;
          }
          if (!okB && !okW) {
            this.undo(s);
            s.known = known0;
            return S_CONFLICT;
          }
          if (!okB || !okW) {
            this.gstamp++;
            if (okW) {
              // keep the empty-branch result in place
              for (const t of this.trail) this.lineStamp[t.l] = this.gstamp;
            } else {
              // restore and re-apply the filled-branch result
              this.undo(s);
              for (const t of this.resB) {
                const o = t.l * WORDS;
                s.B[o] = t.b0;
                s.B[o + 1] = t.b1;
                s.B[o + 2] = t.b2;
                s.W[o] = t.w0;
                s.W[o + 1] = t.w1;
                s.W[o + 2] = t.w2;
                this.lineStamp[t.l] = this.gstamp;
              }
              s.known = knownB;
            }
            for (const t of this.resB) this.posB[t.l] = -1;
            this.pinfo[cell] = { stamp: 0, gainB: 0, gainW: 0 };
            changed = true;
            if (s.known === this.total) return S_SOLVED;
            continue;
          }
          this.pinfo[cell] = { stamp: this.gstamp, gainB: knownB - known0, gainW: knownW - known0 };
          // Intersection of the two fixpoints (itself a fixpoint). Only lines
          // modified by both probes can gain information.
          let any = false;
          let gain = 0;
          for (const t of this.trail) {
            const pb = this.posB[t.l];
            const o = t.l * WORDS;
            if (pb < 0) {
              s.B[o] = t.b0;
              s.B[o + 1] = t.b1;
              s.B[o + 2] = t.b2;
              s.W[o] = t.w0;
              s.W[o + 1] = t.w1;
              s.W[o + 2] = t.w2;
              continue;
            }
            const rb = this.resB[pb]!;
            const nb0 = rb.b0 & s.B[o]!;
            const nb1 = rb.b1 & s.B[o + 1]!;
            const nb2 = rb.b2 & s.B[o + 2]!;
            const nw0 = rb.w0 & s.W[o]!;
            const nw1 = rb.w1 & s.W[o + 1]!;
            const nw2 = rb.w2 & s.W[o + 2]!;
            s.B[o] = nb0;
            s.B[o + 1] = nb1;
            s.B[o + 2] = nb2;
            s.W[o] = nw0;
            s.W[o + 1] = nw1;
            s.W[o + 2] = nw2;
            if (nb0 !== t.b0 || nb1 !== t.b1 || nb2 !== t.b2 || nw0 !== t.w0 || nw1 !== t.w1 || nw2 !== t.w2) {
              if (!any) {
                this.gstamp++;
                any = true;
              }
              this.lineStamp[t.l] = this.gstamp;
              if (t.l < this.H) {
                const pc = (v: number): number => POP16[v & 0xffff] + POP16[(v >>> 16) & 0xffff];
                gain += pc(nb0 & ~t.b0) + pc(nb1 & ~t.b1) + pc(nb2 & ~t.b2);
                gain += pc(nw0 & ~t.w0) + pc(nw1 & ~t.w1) + pc(nw2 & ~t.w2);
              }
            }
          }
          s.known = known0 + gain;
          if (any) changed = true;
          for (const t of this.resB) this.posB[t.l] = -1;
        }
      }
      if (!changed) break;
    }
    return s.known === this.total ? S_SOLVED : S_UNSOLVED;
  }

  chooseCell(s: EngineState): number {
    let best = -1;
    let bestScore = -1;
    for (let r = 0; r < this.H; r++) {
      for (let c = 0; c < this.W; c++) {
        if (this.cellState(s, r, c) !== -1) continue;
        const pi = this.pinfo[r * this.W + c]!;
        const a = pi.gainB;
        const b = pi.gainW;
        let score = Math.min(a, b) + 1.85 * Math.log(1 + Math.abs(a - b));
        if (this.noise > 0) score *= 1 + this.noise * urand();
        if (score > bestScore) {
          bestScore = score;
          best = r * this.W + c;
        }
      }
    }
    return best;
  }

  firstValue(cell: number): number {
    const pi = this.pinfo[cell]!;
    switch (this.valueOrder) {
      case 1:
        return 1;
      case 2:
        return pi.gainB >= pi.gainW ? 1 : 0;
      case 3:
        return pi.gainB < pi.gainW ? 1 : 0;
      default:
        return 0;
    }
  }

  // Depth-first search with probing at every node.
  dfs(s: EngineState, depth: number): number {
    this.nodes++;
    if ((this.nodeLimit >= 0 && this.nodes > this.nodeLimit) || (this.probeLimit >= 0 && this.probes > this.probeLimit)) {
      this.aborted = true;
      return S_ABORT;
    }
    if (this.restartBudget >= 0 && ++this.runNodes > this.restartBudget) {
      this.restartHit = true;
      return S_ABORT;
    }
    const ps = this.probeFixpoint(s);
    if (ps === S_ABORT) return S_ABORT;
    if (ps === S_CONFLICT) return S_CONFLICT;
    if (ps === S_SOLVED) {
      this.recordSolution(s);
      return S_SOLVED;
    }
    const cell = this.chooseCell(s);
    const r = Math.floor(cell / this.W);
    const c = cell % this.W;
    while (this.savePinfo.length <= depth) {
      this.savePinfo.push([]);
      this.savePtouched.push([]);
      this.saveStamp.push(new Int32Array(0));
    }
    this.savePinfo[depth] = this.pinfo.slice();
    this.savePtouched[depth] = this.ptouched.slice();
    this.saveStamp[depth] = this.lineStamp.slice();
    const v0 = this.firstValue(cell);
    for (let k = 0; k < 2; k++) {
      const v = k === 0 ? v0 : 1 - v0;
      const child = this.copyState(s);
      this.assign(child, r, c, v);
      if (this.propagate(child)) {
        this.stampChanges(s, child);
        let cs: number;
        if (child.known === this.total) {
          this.recordSolution(child);
          cs = S_SOLVED;
        } else {
          cs = this.dfs(child, depth + 1);
        }
        if (cs === S_SOLVED) {
          s.B = child.B;
          s.W = child.W;
          s.known = child.known;
        }
        if (cs === S_SOLVED || cs === S_ABORT) return cs;
      }
      if (k === 0) {
        this.pinfo = this.savePinfo[depth]!.slice();
        this.ptouched = this.savePtouched[depth]!.slice();
        this.lineStamp = this.saveStamp[depth]!.slice();
      }
    }
    return S_CONFLICT;
  }

  // Root: propagate all lines, then probe + search with Luby restarts.
  solveRoot(): EngineState | null {
    const s = this.newState();
    this.pushAll();
    if (!this.propagate(s)) return null;
    if (s.known === this.total) {
      this.recordSolution(s);
      return s;
    }
    const ps = this.probeFixpoint(s);
    if (ps === S_CONFLICT) return null;
    if (ps === S_SOLVED) return s;
    if (ps === S_ABORT) return s;
    const root = this.copyState(s);
    const rootInfo = this.pinfo.slice();
    const rootTouched = this.ptouched.slice();
    const rootStamp = this.lineStamp.slice();
    const restartBase = 300;
    let run = 0;
    for (;;) {
      this.restartBudget = restartBase * luby(run);
      this.runNodes = 0;
      this.restartHit = false;
      this.noise = run < 2 ? 0 : 0.5;
      this.valueOrder = run % 2 === 0 ? 0 : 1;
      this.pinfo = rootInfo.slice();
      this.ptouched = rootTouched.slice();
      this.lineStamp = rootStamp.slice();
      const s2 = this.copyState(root);
      const r = this.dfs(s2, 0);
      if (r === S_SOLVED) return s2;
      if (r === S_ABORT && this.restartHit && !this.aborted) {
        run++;
        continue;
      }
      // Exhausted (CONFLICT) or aborted by a global budget: keep the best
      // known state (the root-probed one) as the partial answer.
      return root;
    }
  }
}

// ---------------------------------------------------------------------------
// Puzzle I/O and driver.
// ---------------------------------------------------------------------------
interface Puzzle {
  id: string;
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [W, H] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < H!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < W!; x++) cols.push(clue(lines[1 + H! + x]!));
  return { id, W: W!, H: H!, rows, cols };
}

function gridToLines(p: Puzzle, state: EngineState | null, solution: Uint8Array | null): string[] {
  const out: string[] = [];
  for (let y = 0; y < p.H; y++) {
    let line = '';
    for (let x = 0; x < p.W; x++) {
      if (solution !== null) {
        line += solution[y * p.W + x] === 1 ? '#' : '.';
      } else if (state !== null && state.B[y * WORDS + (x >> 5)]! & (1 << (x & 31))) {
        line += '#';
      } else {
        line += '.';
      }
    }
    out.push(line);
  }
  return out;
}

// Per-puzzle probe budget, scaled by size: small puzzles need few probes,
// big ones get the bulk. Deterministic work units, never wall time.
function perPuzzleProbeLimit(p: Puzzle): number {
  return 2000 + 15 * p.W * p.H;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const globalLimit = 250000;
  let globalProbes = 0;
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    let probeLimit = perPuzzleProbeLimit(p);
    if (globalProbes >= globalLimit) {
      probeLimit = 0; // budget spent: propagate only, still emit a valid grid
    } else if (probeLimit > globalLimit - globalProbes) {
      probeLimit = globalLimit - globalProbes;
    }
    const engine = new Engine(p.H, p.W, p.rows, p.cols);
    engine.probeLimit = probeLimit;
    engine.nodeLimit = -1;
    const state = engine.solveRoot();
    globalProbes += engine.probes;
    const lines = gridToLines(p, state, engine.solution);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
