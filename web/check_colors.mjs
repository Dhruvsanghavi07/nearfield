// Build step: compares color search by label alone with label + photo, over every color and category.
// Also lists examples, so a person reading the build log can judge them.
import { readFileSync } from 'node:fs';
import { COLORS, CATEGORIES, allowed, colorFit, emptyState, phrase, rank } from './chat.js';

const dir = process.argv[2], D = JSON.parse(readFileSync(`${dir}/catalog.json`)), N = D.items.length;
const items = D.items.map(([n, c, k, p]) => ({ n, c: D.categories[c], k,
  p: Object.fromEntries(p.flatMap((x, i) => i % 2 ? [] : [[D.colors[x], p[i + 1] / 100]])) }));
const raw = readFileSync(`${dir}/check.bin`), all = new Int32Array(raw.buffer, raw.byteOffset, raw.length / 4);
const judge = all.subarray(0, N), order = i => Array.from(all.subarray(N + i * N, N + (i + 1) * N));
const byLabel = (it, c) => COLORS[c].some(w => new RegExp(`(^|[^a-z])${w}(?=$|[^a-z])`).test(`${it.n} ${it.k}`.toLowerCase()));
const CLOSE = { black: ['grey'], white: ['beige', 'grey'], grey: ['white', 'black'], red: ['pink', 'orange'], orange: ['red', 'yellow', 'brown'], yellow: ['orange', 'beige'],
  green: [], blue: [], purple: ['pink'], pink: ['red', 'purple'], brown: ['orange', 'beige'], beige: ['white', 'brown', 'yellow'] };

const t = { searches: 0, old: [0, 0, 0], now: [0, 0, 0] }, per = {}, dropped = {};
for (const c of Object.keys(CATEGORIES)) for (const color of Object.keys(CLOSE)) {
  const s = { ...emptyState(), category: c, colors: [color] }, ids = order(D.phrases.indexOf(phrase(s)));
  const old = ids.filter(i => allowed(items[i], s) && byLabel(items[i], color)), now = rank(ids, items, s);
  if (old.length < 6) continue;
  t.searches++;
  for (const [k, list] of [['old', old], ['now', now]]) for (const i of list.slice(0, 12)) {
    const seen = D.colors[judge[i]], ok = seen === color || CLOSE[color].includes(seen);
    t[k][0]++; t[k][1] += ok; per[color] ??= { old: [0, 0], now: [0, 0] };
    per[color][k][0]++; per[color][k][1] += ok;
  }
  for (const i of old) if (!colorFit(items[i], color)) (dropped[color] ??= []).push(i);
}
const pct = ([n, ok]) => `${(100 * ok / n).toFixed(1)}%`;
console.log(`color check over ${t.searches} searches, top 12, judged by CLIP: label only ${pct(t.old)}, label + photo ${pct(t.now)}`);
for (const [c, v] of Object.entries(per)) console.log(`  ${c}: ${pct(v.old)} -> ${pct(v.now)}`);
for (const [c, ids] of Object.entries(dropped)) {
  console.log(`dropped from ${c}: ${ids.length}`);
  for (const i of ids.filter((_, j) => j % Math.ceil(ids.length / 7) === 0)) console.log(`    #${i} [${items[i].k}] ${items[i].n.slice(0, 70)} | ${JSON.stringify(items[i].p)} clip=${D.colors[judge[i]]}`);
}
const s = { ...emptyState(), category: 'handbags', colors: ['black'] };
for (const i of rank(order(D.phrases.indexOf(phrase(s))), items, s).slice(0, 24)) console.log(`  black handbags: #${i} fit ${colorFit(items[i], 'black')} [${items[i].k}] ${items[i].n.slice(0, 60)} ${JSON.stringify(items[i].p)}`);
