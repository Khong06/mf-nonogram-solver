// Copyright (c) 2026 Khong06. MIT license.
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Each path advances along the minimum-length clue pattern. A self-loop
// permits extra white cells before, between, and after the runs.
function lineModel(runs, cells) {
  const step = [0], wait = [1];
  for (let r = 0; r < runs.length; r++) {
    if (r) { step.push(1); wait.push(1); }
    for (let j = 0; j < runs[r]; j++) { step.push(2); wait.push(0); }
  }
  wait[wait.length - 1] = 1;
  return {cells, step: Uint8Array.from(step), wait: Uint8Array.from(wait)};
}

function solve(text) {
  const [size, ...clues] = text.trim().split(/\r?\n/).map(s => s.trim().split(/\s+/).map(Number));
  const [w, h] = size, count = w * h;
  const lines = clues.map((runs, k) => lineModel(runs.filter(Boolean),
    Int32Array.from({length: k < h ? w : h}, (_, j) => k < h ? k * w + j : j * w + k - h)));
  const cross = lines.map((line, k) => line.cells.map(i => k < h ? h + i % w : Math.floor(i / w)));
  const side = Math.max(w, h) + 2;
  const forward = new Float64Array(side * side), back = new Float64Array(side * 2);
  const white = new Float64Array(side), black = new Float64Array(side);
  let budget = 0, answer;

  function visit(grid, messages, dirty, sweeps, depth = 0) {
    const queued = new Uint8Array(lines.length), queue = [];
    function push(k) { if (!queued[k]) { queued[k] = 1; queue.push(k); } }
    for (const k of dirty) push(k);

    // Forward/backward sums give both exact support and a likelihood for
    // each color. Incoming weights come only from the crossing line.
    function update(k, weighted) {
      const {cells, step, wait} = lines[k];
      const n = cells.length, last = step.length - 1, slack = n - last, stride = last + 2;
      const incoming = messages[k < h ? 1 : 0], outgoing = messages[k < h ? 0 : 1];
      budget -= n * (Math.min(slack + 1, last + 1) + 4);
      forward[0] = 1;
      for (let i = 0; i < n; i++) {
        const cell = cells[i], known = grid[cell];
        const odds = weighted ? incoming[cell] : 0;
        const e = Math.exp(-Math.abs(odds));
        const a = white[i] = known === 2 ? 0 : odds > 0 ? e : 1;
        const b = black[i] = known === 1 ? 0 : odds < 0 ? e : 1;
        const off = i * stride, dest = off + stride;
        const lo = Math.max(0, i + 1 - slack), hi = Math.min(last, i + 1);
        for (let s = lo; s <= hi; s++) {
          const stay = wait[s] && s <= i ? forward[off + s] * a : 0;
          const next = s && s - 1 >= i - slack ? forward[off + s - 1] * (step[s] === 2 ? b : a) : 0;
          forward[dest + s] = stay + next;
        }
      }
      if (!forward[n * stride + last]) return false;
      let p = 0, q = stride;
      back[last] = 1;
      for (let i = n - 1; i >= 0; i--) {
        const cell = cells[i], off = i * stride, a = white[i], b = black[i];
        const lo = Math.max(0, i - slack), hi = Math.min(last, i);
        let empty = 0, full = 0;
        for (let s = lo; s <= hi; s++) {
          let ew = wait[s] && s > i - slack ? back[p + s] : 0, eb = 0;
          if (s < last) {
            if (step[s + 1] === 2) eb = back[p + s + 1];
            else ew += back[p + s + 1];
          }
          back[q + s] = ew * a + eb * b;
          const prefix = forward[off + s];
          empty += prefix * ew;
          full += prefix * eb;
        }
        if (!grid[cell]) {
          if (!empty || !full) {
            grid[cell] = full ? 2 : 1;
            push(cross[k][i]);
          } else if (weighted) {
            const target = Math.max(-7, Math.min(7, Math.log(full / empty)));
            outgoing[cell] += 0.55 * (target - outgoing[cell]);
          }
        }
        const tmp = p; p = q; q = tmp;
      }
      return true;
    }

    function propagate() {
      for (let i = 0; i < queue.length; i++) {
        const k = queue[i]; queued[k] = 0;
        if (!update(k, false)) return false;
      }
      queue.length = 0;
      return true;
    }

    if (!propagate()) return false;
    if (!grid.includes(0)) { answer = grid; return true; }
    for (let pass = 0; pass < sweeps && budget > 0; pass++) {
      for (let k = 0; k < lines.length; k++) if (!update(k, true)) return false;
      if (!propagate()) return false;
    }
    if (sweeps) {
      const votes = messages[0].map((v, i) => v + messages[1][i]);
      const prediction = grid.map((v, i) => v || (votes[i] > 0 ? 2 : 1));
      const bad = lines.map(({cells}, k) => {
        const found = [];
        let run = 0;
        for (const i of cells) {
          if (prediction[i] === 2) run++;
          else if (run) { found.push(run); run = 0; }
        }
        if (run) found.push(run);
        return found.join() !== clues[k].filter(Boolean).join();
      });
      if (!bad.some(Boolean)) { answer = prediction; return true; }
      const reserve = budget;
      for (const [threshold, avoidBroken] of [[4, false], [7, true], [11, true]]) {
        const patch = grid.slice();
        for (let i = 0; i < count; i++) {
          if (Math.abs(votes[i]) < threshold) continue;
          if (avoidBroken && (bad[Math.floor(i / w)] || bad[h + i % w])) continue;
          patch[i] = prediction[i];
        }
        const allowance = Math.min(3_000_000, Math.floor(reserve / 8));
        if (allowance <= 0) break;
        const saved = budget - allowance;
        budget = allowance;
        const solved = visit(patch, messages, lines.keys(), 0);
        budget += saved;
        if (solved) return true;
      }
    }
    let best = -1, cell = -1, color = 1;
    for (let i = 0; i < count; i++) {
      if (grid[i]) continue;
      const vote = messages[0][i] + messages[1][i];
      if (Math.abs(vote) > best) { best = Math.abs(vote); cell = i; color = vote > 0 ? 2 : 1; }
    }
    if (cell < 0) { answer = grid; return true; }
    if (depth >= 320) return false;
    const next = [Math.floor(cell / w), h + cell % w];
    for (const value of [color, 3 - color]) {
      if (budget <= 0) return false;
      const child = grid.slice(); child[cell] = value;
      if (visit(child, messages, next, 0, depth + 1)) return true;
    }
    return false;
  }
  budget = 68_000_000;
  visit(new Uint8Array(count), [new Float64Array(count), new Float64Array(count)], lines.keys(), 90);
  return Array.from({length: h}, (_, y) => Array.from({length: w}, (_, x) =>
    answer?.[y * w + x] === 2 ? '#' : '.').join('')).join('\n') + '\n';
}

const src = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const dst = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(src).sort()) {
  const grid = solve(readFileSync(join(src, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(dst, id), {recursive: true});
  writeFileSync(join(dst, id, 'solution.txt'), grid);
}
