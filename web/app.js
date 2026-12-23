const $ = id => document.getElementById(id);
const EFS = [24, 32, 48, 64, 128, 256, 512], K = 24;
const CLASSES = ['T-shirt', 'trousers', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot'];
let nf, D, current, page = 0;

// Shows one photo out of a sprite sheet.
function paint(el, sheet, i) {
  const c = i % D.cols, r = Math.floor(i / D.cols);
  el.style.backgroundImage = `url(sheets/${sheet}.webp)`;
  el.style.backgroundSize = `${D.cols * 100}% ${D.rows * 100}%`;
  el.style.backgroundPosition = `${c / (D.cols - 1) * 100}% ${r / (D.rows - 1) * 100}%`;
}
const paintItem = (el, id) => paint(el, Math.floor(id / (D.cols * D.rows)), id % (D.cols * D.rows));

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

// The module needs almost nothing from the host, so any other system call just reports "not supported".
async function engine(bytes) {
  const mod = await WebAssembly.compile(bytes);
  const env = {};
  for (const { module, name } of WebAssembly.Module.imports(mod)) (env[module] ??= {})[name] = () => 52;
  const { exports } = await WebAssembly.instantiate(mod, env);
  exports._initialize?.();
  return exports;
}

const hits = n => {
  const v = new DataView(nf.memory.buffer, nf.nf_hits(), n * 8);
  return Array.from({ length: n }, (_, i) => v.getUint32(i * 8, true));
};
// Browsers round their clocks, so repeat until enough time has passed and take the average.
function timed(fn, ms) {
  const t = performance.now();
  let n = 0;
  do { fn(); n++; } while (performance.now() - t < ms);
  return (performance.now() - t) / n;
}

function run() {
  const ef = EFS[$('ef').value];
  $('efv').textContent = ef;
  const self = current.item, k = K + (self == null ? 0 : 1);
  new Float32Array(nf.memory.buffer, current.ptr, D.dim).set(current.vec);
  const fast = timed(() => nf.nf_search(current.ptr, k, ef), 12);
  const found = hits(nf.nf_search(current.ptr, k, ef)).filter(i => i !== self).slice(0, K);
  const seen = nf.nf_evaluated();
  const slow = timed(() => nf.nf_exact(current.ptr, k), 25);
  const truth = new Set(hits(nf.nf_exact(current.ptr, k)).filter(i => i !== self).slice(0, K));
  const right = found.filter(i => truth.has(i)).length;

  $('status').textContent = `Found ${right} of the ${K} closest matches, ${Math.round(slow / fast)} times faster than checking everything.`;
  $('race').hidden = false;
  $('t1').textContent = `${fast.toFixed(3)} ms`;
  $('n1').textContent = `Nearfield, ${seen.toLocaleString()} items measured`;
  $('b1').style.width = `${fast / slow * 100}%`;
  $('t2').textContent = `${slow.toFixed(2)} ms`;
  $('n2').textContent = `checking all ${D.count.toLocaleString()}`;
  $('b2').style.width = '100%';
  $('grid').replaceChildren(...found.map(id => {
    const b = document.createElement('button');
    b.className = 'photo'; b.type = 'button';
    b.setAttribute('aria-label', `Search with this ${CLASSES[D.classes[id]]}`);
    paintItem(b, id);
    b.onclick = () => choose({ item: id });
    return b;
  }));
}

function choose({ query, item }) {
  const ptr = current?.ptr ?? nf.nf_alloc(D.dim * 4);
  let vec;
  if (item == null) { vec = D.queries[query]; paint($('big'), 'q', query); }
  else {
    vec = Array.from(new Float32Array(nf.memory.buffer, nf.nf_get(item), D.dim));
    paintItem($('big'), item);
  }
  $('big').setAttribute('aria-label', `Selected ${CLASSES[item == null ? D.queryClass[query] : D.classes[item]]}`);
  current = { ptr, vec, item, query };
  for (const b of $('strip').children) b.setAttribute('aria-pressed', String(Number(b.dataset.q) === query));
  run();
}

function strip() {
  const per = 18, start = page * per;
  $('strip').replaceChildren(...Array.from({ length: per }, (_, j) => {
    const q = (start + j) % D.queries.length, b = document.createElement('button');
    b.className = 'photo'; b.type = 'button'; b.dataset.q = q;
    b.setAttribute('aria-label', `Search with this ${CLASSES[D.queryClass[q]]}`);
    b.setAttribute('aria-pressed', String(current?.query === q));
    paint(b, 'q', q);
    b.onclick = () => choose({ query: q });
    return b;
  }));
}

function charts() {
  if (!D.bench) return;
  const names = { fashion: 'Product photos', words: 'Word embeddings' };
  const show = { 'nearfield u8': 'Nearfield 8-bit', 'faiss HNSWSQ 8-bit': 'FAISS 8-bit', nearfield: 'Nearfield', 'faiss HNSWFlat': 'FAISS', hnswlib: 'hnswlib' };
  $('charts').replaceChildren(...Object.entries(D.bench.datasets).map(([key, d]) => {
    const box = document.createElement('div'), h = document.createElement('h3'), s = document.createElement('small');
    h.textContent = names[key];
    s.textContent = `${d.n.toLocaleString()} vectors, ${d.dim} dimensions`;
    box.append(h, s);
    const top = Math.max(...Object.keys(show).map(e => d.engines[e]['qps_at_0.95'] ?? 0));
    for (const [e, label] of Object.entries(show)) {
      const q = d.engines[e]['qps_at_0.95'], row = document.createElement('div');
      row.className = 'eng' + (e.startsWith('nearfield') ? ' me' : '');
      const a = document.createElement('span'), t = document.createElement('div'), i = document.createElement('i'), u = document.createElement('u');
      a.textContent = label; i.style.width = `${(q ?? 0) / top * 100}%`; t.append(i);
      u.textContent = q ? Math.round(q).toLocaleString() : 'n/a';
      row.append(a, t, u); box.append(row);
    }
    return box;
  }));
  $('bench').hidden = false;
}

try {
  const meta = download('data.json').then(b => JSON.parse(new TextDecoder().decode(b)));
  const [m, wasm, index] = await Promise.all([meta, download('nearfield.wasm'),
    download('index.bin', n => { $('status').textContent = `Loading 60,000 items… ${(n / 1e6).toFixed(1)} MB`; })]);
  D = m;
  nf = await engine(wasm);
  const p = nf.nf_alloc(index.length);
  new Uint8Array(nf.memory.buffer, p, index.length).set(index);
  nf.nf_load(p, index.length);
  nf.nf_free(p);
  strip(); charts();
  choose({ query: 19 });
  let wait;
  $('ef').oninput = () => { $('efv').textContent = EFS[$('ef').value]; clearTimeout(wait); wait = setTimeout(run, 60); };
  $('more').onclick = () => { page = (page + 1) % Math.ceil(D.queries.length / 18); strip(); };
} catch (e) {
  console.error(e);
  $('status').textContent = 'The search engine could not load in this browser. Try a current version of Chrome, Firefox or Safari.';
}
