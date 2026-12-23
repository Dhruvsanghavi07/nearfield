import { colorsOf, describe, emptyState, mentions, phrase, rank, understand } from './chat.js';

const $ = id => document.getElementById(id);
const PAGE = 12, ENOUGH = 48, WIDTHS = [128, 512, 2048];  // widen only while too few results pass the filter
const CLIP = 'Xenova/clip-vit-base-patch32';
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
let nf, D, items, vocabulary, ready, qptr, state = emptyState(), shown = [], view = null, model = null;

// ---- loading
async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const parts = [], reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onProgress?.(got);
  }
  const all = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}
// The module needs almost nothing from the host, so any system call just reports "not supported".
async function engine(bytes) {
  const mod = await WebAssembly.compile(bytes), env = {};
  for (const { module, name } of WebAssembly.Module.imports(mod)) (env[module] ??= {})[name] = () => 52;
  const { exports } = await WebAssembly.instantiate(mod, env);
  exports._initialize?.();
  return exports;
}

// ---- search
const hits = n => {
  const v = new DataView(nf.memory.buffer, nf.nf_hits(), n * 8);
  return Array.from({ length: n }, (_, i) => v.getUint32(i * 8, true));
};
// Browsers round their clocks, so repeat for a few milliseconds and take the average.
function timed(fn, ms) {
  const t = performance.now();
  let n = 0;
  do { fn(); n++; } while (performance.now() - t < ms);
  return (performance.now() - t) / n;
}
function nearest(vec, s, skip = -1) {
  new Float32Array(nf.memory.buffer, qptr, D.dim).set(vec);
  let out;
  for (const k of WIDTHS) {
    const ids = hits(nf.nf_search(qptr, k, k)), measured = nf.nf_evaluated();
    out = { ids: rank(ids.filter(i => i !== skip), items, s), k, first: ids.slice(0, 24), measured };
    if (out.ids.length >= ENOUGH) break;
  }
  if (out.ids.length < ENOUGH) {  // rare: rank the whole catalogue rather than miss items that do exist
    out.ids = rank(hits(nf.nf_exact(qptr, items.length)).filter(i => i !== skip), items, s);
  }
  const truth = new Set(hits(nf.nf_exact(qptr, 24)));
  return { ...out, right: out.first.filter(i => truth.has(i)).length, total: truth.size,
    ms: timed(() => nf.nf_search(qptr, out.k, out.k), 8), slow: timed(() => nf.nf_exact(qptr, out.k), 16) };
}

// Common phrases ship with their vectors. Anything else needs CLIP's text half, fetched once on first use.
async function loadModel(note) {
  const { AutoTokenizer, CLIPTextModelWithProjection } = await import(LIB);
  const progress_callback = p => {
    if (p.status === 'progress' && p.file?.endsWith('.onnx') && p.total)
      note.textContent = `Downloading the language model, once only: ${Math.round(p.loaded / 1e6)} of ${Math.round(p.total / 1e6)} MB`;
  };
  const [tok, net] = await Promise.all([AutoTokenizer.from_pretrained(CLIP),
    CLIPTextModelWithProjection.from_pretrained(CLIP, { dtype: 'q8', progress_callback })]);
  note.textContent = 'The language model is ready, so you can describe anything now.';
  return { tok, net };
}
async function vectorFor(text) {
  const i = D.phrases.indexOf(text);
  if (i >= 0) return Array.from(D.phraseVectors.subarray(i * D.dim, (i + 1) * D.dim));
  if (!model) {
    const note = say('bot', 'That needs the language model. Downloading it once, about 65 MB…');
    model = loadModel(note).catch(e => { model = null; note.remove(); throw e; });
  }
  const { tok, net } = await model;
  const { text_embeds } = await net(tok([text], { padding: true, truncation: true }));
  const v = Array.from(text_embeds.data), size = Math.hypot(...v);
  return v.map((x, d) => x / size - D.textMean[d]);  // centred like the photos (see build.py)
}

// ---- page
function say(who, text, pic) {
  const el = document.createElement('div');
  el.className = `msg ${who}`;
  if (pic != null) { const im = new Image(); im.src = `p/${pic}.webp`; im.alt = ''; el.append(im); }
  el.append(text);
  $('log').append(el);
  $('log').scrollTop = $('log').scrollHeight;
  return el;
}
function draw(title, result, list, page) {
  view = { title, result, list, page };
  shown = list.slice(0, (page + 1) * PAGE);
  $('title').textContent = title;
  // Bring new results into view, but leave the page alone on "show more" or while someone types on a phone.
  const wide = matchMedia('(min-width: 861px)').matches, top = $('title').getBoundingClientRect().top;
  if (page === 0 && (wide ? top < 0 : document.activeElement !== $('say') && $('log').childElementCount > 2)) $('title').scrollIntoView();
  const b = t => Object.assign(document.createElement('b'), { textContent: t });
  $('stats').replaceChildren('Searched ', b(items.length.toLocaleString()), ' products in ', b(`${result.ms.toFixed(2)} ms`),
    ` by measuring ${result.measured.toLocaleString()} of them, and found `, b(`${result.right} of the ${result.total}`),
    ` closest. Checking every one took ${result.slow.toFixed(2)} ms.`);
  $('grid').replaceChildren(...shown.map((id, i) => {
    const it = items[id], el = document.createElement('button'), pic = document.createElement('span'), im = new Image(),
      num = document.createElement('span'), name = document.createElement('span');
    el.type = 'button'; el.className = 'item'; el.title = `Find items like this: ${it.n}`;
    pic.className = 'pic'; im.loading = i < 12 ? 'eager' : 'lazy'; im.src = `p/${id}.webp`; im.alt = '';
    num.className = 'num'; num.textContent = i + 1;
    name.className = 'name'; name.textContent = it.n;
    pic.append(im, num); el.append(pic, name);
    el.onclick = () => ask(null, id);
    return el;
  }));
  $('more').hidden = shown.length >= list.length;
}
function chips(list) {
  $('chips').replaceChildren(...list.map(t => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = t; b.onclick = () => ask(t);
    return b;
  }));
}

const HELP = 'Tell me what you want, such as "a green velvet sofa" or "black boots". Then narrow it: "in brown", "not leather", "more like the second one". You can also click any photo.';

function missing(thing) {
  say('bot', `Sorry, this catalogue has no ${thing}. It covers shoes, bags, hats, jewelry, furniture, lighting, rugs and home decor.`);
  chips(['Black handbags', 'Gold rings', 'A green sofa']);
}
async function search(s, fixes = []) {
  if (s.category && !D.categories.includes(s.category)) {
    return missing(s.category);
  }
  const f = nearest(await vectorFor(phrase(s)), s);
  state = s;
  if (!f.ids.length) {
    const have = s.category && s.colors.length ? colorsOf(items, s.category).slice(0, 4) : [];
    say('bot', have.length ? `I couldn't find any ${describe(s)}. This catalogue has ${s.category} in ${have.join(', ')}.`
      : `I couldn't find any ${describe(s)}. Try fewer details or another color.`);
    chips(have.length ? have.slice(0, 3).map(c => `${c[0].toUpperCase()}${c.slice(1)} ${s.category}`) : ['Green sofas', 'Black boots', 'Gold rings']);
    return;
  }
  draw(describe(s), f, f.ids, 0);
  const read = fixes.length ? `I read "${fixes.map(x => x[0]).join(', ')}" as "${fixes.map(x => x[1]).join(', ')}". ` : '';
  const what = describe(s);
  say('bot', read + (f.ids.length > PAGE ? `Here are the best matches for ${what}.` : f.ids.length === 1 ? `I found just one match for ${what}.`
    : `I found just ${f.ids.length} matches for ${what}.`) + (s.without.length ? ' I can only check product names for that, so look at the photos too.' : ' Want to narrow it down?'));
  const next = ['black', 'brown', 'blue', 'white'].filter(c => !s.colors.includes(c)).slice(0, 2).map(c => `In ${c}`);
  chips([...next, 'More like the first one']);
}
async function similar(id, colors = []) {
  const it = items[id];
  const vec = Array.from(new Float32Array(nf.memory.buffer, nf.nf_get(id), D.dim));
  const s = { ...emptyState(), category: it.c, colors };
  const f = nearest(vec, s, id);
  state = s;
  if (!f.ids.length) return say('bot', colors.length ? `I couldn't find similar ${it.c} in ${colors.join(' or ')}.` : 'I couldn\'t find anything close to that one.');
  draw(`Like: ${it.n}`, f, f.ids, 0);
  say('bot', `These ${it.c} look most like it${colors.length ? `, in ${colors.join(' or ')}` : ''}.`);
  chips(['In black', 'In brown', 'More like the first one']);
}

let busy = false;
async function ask(text, id = null) {
  if (busy || !ready) return;
  busy = true; $('send').disabled = true;
  try {
    if (id != null) { say('me', 'More like this', id); await similar(id); return; }
    say('me', text);
    const u = understand(text, state, vocabulary);
    if (u.kind === 'help') { say('bot', HELP); chips(['Red shoes', 'A green sofa', 'Gold rings']); }
    else if (u.kind === 'thanks') say('bot', 'You\'re welcome. Tell me if you want to look for something else.');
    else if (u.kind === 'unclear') { say('bot', 'I only help with finding products, and I didn\'t catch one there. Try something like "blue rug" or "leather backpack".'); chips(['Blue rugs', 'Brown backpacks', 'What can you do?']); }
    else if (u.kind === 'shop') say('bot', 'I can\'t help with prices, sizes or orders: this is a photo search demo, and nothing is for sale. I can search by product, color and style.');
    else if (u.kind === 'more') more();
    else if (u.kind === 'like') {
      const target = shown[u.position === -1 ? shown.length - 1 : u.position - 1];
      if (target == null) say('bot', shown.length ? `I'm showing ${shown.length} items, so pick a number from 1 to ${shown.length}.` : 'Search for something first, then pick one.');
      else await similar(target, u.colors);
    } else if (u.kind === 'absent') missing(u.thing);
    // An unknown product that hardly any name mentions is not here, so say so instead of showing lookalikes.
    else if (u.thing && u.state.words.length <= 3 && mentions(items, u.thing) < 3) missing(u.thing);
    else await search(u.state, u.fixes);
  } catch (e) {
    console.error(e);
    say('bot', 'The language model didn\'t load, so I can only search by plain product and color for now, such as "black boots".');
  } finally { busy = false; $('send').disabled = false; }
}
function more() {
  if (!view || shown.length >= view.list.length) return say('bot', 'That\'s everything I found for this one.');
  draw(view.title, view.result, view.list, view.page + 1);
  say('bot', `Now showing ${shown.length}.`);
}

function charts(bench) {
  const names = { fashion: 'Product photos', words: 'Word embeddings' };
  const show = { 'nearfield u8': 'Nearfield 8-bit', 'faiss HNSWSQ 8-bit': 'FAISS 8-bit', nearfield: 'Nearfield', 'faiss HNSWFlat': 'FAISS', hnswlib: 'hnswlib' };
  $('charts').replaceChildren(...Object.entries(bench.datasets).map(([key, d]) => {
    const box = document.createElement('div'), h = document.createElement('h3'), s = document.createElement('small');
    h.textContent = names[key];
    s.textContent = `${d.n.toLocaleString()} vectors, ${d.dim} dimensions`;
    box.append(h, s);
    const top = Math.max(...Object.keys(show).map(e => d.engines[e]['qps_at_0.95'] ?? 0));
    for (const [e, label] of Object.entries(show)) {
      const q = d.engines[e]['qps_at_0.95'], row = document.createElement('div');
      row.className = 'eng' + (e.startsWith('nearfield') ? ' top' : '');
      const a = document.createElement('span'), t = document.createElement('div'), i = document.createElement('i'), u = document.createElement('u');
      a.textContent = label; i.style.width = `${(q ?? 0) / top * 100}%`; t.append(i);
      u.textContent = q ? Math.round(q).toLocaleString() : 'n/a';
      row.append(a, t, u); box.append(row);
    }
    return box;
  }));
  $('bench').hidden = false;
}

$('form').onsubmit = e => {
  e.preventDefault();
  const t = $('say').value.trim();
  if (!t || busy || !ready) return;
  $('say').value = '';
  ask(t);
};
$('more').onclick = more;

try {
  const [cat, ph, wasm, index] = await Promise.all([
    download('catalog.json').then(b => JSON.parse(new TextDecoder().decode(b))), download('phrases.bin'), download('nearfield.wasm'),
    download('index.bin', n => { $('title').textContent = `Loading the catalogue… ${(n / 1e6).toFixed(1)} MB`; })]);
  D = { ...cat, phraseVectors: new Int8Array(ph.buffer) };
  // p holds [color, percent, color, percent, ...] measured from the photo.
  items = cat.items.map(([n, c, k, p]) => ({ n, c: cat.categories[c], k,
    p: Object.fromEntries(p.flatMap((x, i) => i % 2 ? [] : [[cat.colors[x], p[i + 1] / 100]])) }));
  const seen = new Map();
  for (const it of items) for (const w of new Set(it.n.toLowerCase().match(/[a-z]{4,}/g))) seen.set(w, (seen.get(w) ?? 0) + 1);
  vocabulary = new Set([...seen].filter(([, n]) => n > 2).map(([w]) => w));  // rarer ones are often typos themselves
  nf = await engine(wasm);
  const p = nf.nf_alloc(index.length);
  new Uint8Array(nf.memory.buffer, p, index.length).set(index);
  nf.nf_load(p, index.length);
  nf.nf_free(p);
  qptr = nf.nf_alloc(D.dim * 4);
  ready = true; $('send').disabled = false;
  $('intro').textContent = `${items.length.toLocaleString()} real product photos, searched by what they show.`;
  const r = cat.report;
  $('quality').textContent = `Checked on this catalogue: in text searches for each kind of product, ${Math.round(r.category_precision_at_12 * 100)}% of the top 12 photos were the right kind, against ${Math.round(r.category_precision_by_chance * 100)}% for picking at random. That is CLIP on its own, before the assistant filters by product label. Storing one byte per number instead of four keeps ${Math.round(r.text_recall_ef128 * 100)}% of the full-precision top 24.`;
  say('bot', `Hi! ${HELP}`);
  await search({ ...emptyState(), category: 'shoes', colors: ['red'] });
  chips(['A green sofa', 'Gold rings', 'In black']);
  download('bench.json').then(b => charts(JSON.parse(new TextDecoder().decode(b)))).catch(() => {});
} catch (e) {
  console.error(e);
  $('title').textContent = 'The search engine could not load in this browser. Try a current version of Chrome, Firefox or Safari.';
}
