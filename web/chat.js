// The shop assistant's understanding: turns a message plus the conversation so far into a search.
// It is rules only, with no page or network access, so tests/chat.test.mjs can check it directly.

export const COLORS = {
  black: ['black'], white: ['white', 'ivory', 'off-white'], grey: ['grey', 'gray', 'silver', 'charcoal'],
  red: ['red', 'maroon', 'burgundy', 'crimson'], orange: ['orange', 'rust', 'terracotta'],
  yellow: ['yellow', 'mustard'], green: ['green', 'olive', 'teal', 'emerald'],
  blue: ['blue', 'navy', 'turquoise', 'denim'], purple: ['purple', 'violet', 'lavender'], pink: ['pink', 'rose'],
  brown: ['brown', 'tan', 'chestnut', 'espresso', 'walnut'], beige: ['beige', 'cream', 'neutral', 'natural'],
  gold: ['gold', 'golden', 'brass'],
};
const COLOR_OF = Object.fromEntries(Object.entries(COLORS).flatMap(([c, ws]) => ws.map(w => [w, c])));

// category -> words people use for it (the build script reads the same table)
export const CATEGORIES = {
  shoes: ['shoe', 'sneaker', 'trainer', 'loafer', 'heel', 'flat', 'pump', 'footwear'],
  boots: ['boot'], sandals: ['sandal', 'flip flop', 'slipper'], hats: ['hat', 'cap', 'beanie'],
  handbags: ['handbag', 'purse', 'tote', 'clutch', 'crossbody', 'bag'], backpacks: ['backpack', 'rucksack'],
  wallets: ['wallet'], luggage: ['luggage', 'suitcase', 'carry-on'], rings: ['ring'],
  necklaces: ['necklace', 'pendant', 'bracelet'], earrings: ['earring'], watches: ['watch'],
  sofas: ['sofa', 'couch', 'loveseat', 'sectional'], chairs: ['chair', 'armchair', 'recliner'],
  stools: ['stool', 'barstool'], ottomans: ['ottoman', 'pouf', 'footstool'], benches: ['bench'],
  tables: ['table', 'nightstand'], desks: ['desk'], beds: ['bed', 'bed frame', 'headboard'],
  dressers: ['dresser', 'chest of drawers'], cabinets: ['cabinet', 'sideboard'], shelves: ['shelf', 'bookcase', 'bookshelf'],
  lamps: ['lamp', 'light', 'lighting', 'chandelier', 'sconce'], mirrors: ['mirror'], rugs: ['rug', 'carpet', 'mat'],
  pillows: ['pillow', 'cushion'], vases: ['vase'], planters: ['planter', 'plant pot'],
  'wall art': ['wall art', 'painting', 'artwork', 'poster'], clocks: ['clock'], mugs: ['mug', 'cup'],
};
const plural = w => /(s|x|sh|ch)$/.test(w) ? w + 'es' : /shelf$/.test(w) ? w.replace(/f$/, 'ves') : w + 's';
const WORDS = Object.entries(CATEGORIES).flatMap(([c, ws]) => ws.flatMap(w => [[w, c], [plural(w), c]]))
  .concat(Object.keys(CATEGORIES).map(c => [c, c])).sort((a, b) => b[0].length - a[0].length);

// Things people ask shops for that this catalogue does not carry. Without this list, "red dress" would
// find dress shoes. Anything else unknown is checked against the product names by the page.
const ABSENT = ['sunglasses', 'glasses', 'eyeglasses', 'dress', 'skirt', 'shirt', 't-shirt', 'tshirt', 'tee', 'top', 'blouse', 'sweater',
  'hoodie', 'jumper', 'jeans', 'pants', 'trousers', 'shorts', 'leggings', 'jacket', 'coat', 'suit', 'sock', 'belt', 'tie', 'scarf', 'glove',
  'underwear', 'bra', 'swimsuit', 'bikini', 'saree', 'kurta', 'phone', 'iphone', 'laptop', 'computer', 'tablet', 'tv', 'television', 'camera',
  'headphone', 'earbud', 'charger', 'speaker', 'keyboard', 'car', 'bike', 'bicycle', 'book', 'toy', 'game', 'doll', 'food', 'snack',
  'perfume', 'makeup', 'lipstick', 'shampoo', 'knife', 'pan', 'plate', 'bottle', 'towel', 'blanket', 'curtain', 'umbrella', 'pen', 'notebook', 'case', 'mouse', 'rack'];
const ABSENT_WORDS = new Set(ABSENT.flatMap(w => [w, plural(w)]));

// Words that describe a product rather than name one, so they can refine the current search.
const STYLE = new Set(('leather suede velvet linen cotton wool canvas denim silk satin mesh rubber wooden wood oak pine metal steel iron glass ' +
  'marble ceramic plastic wicker rattan bamboo fur faux knit quilted woven modern contemporary vintage retro classic traditional rustic ' +
  'industrial bohemian boho minimalist minimal elegant fancy formal casual sporty cosy cozy comfy comfortable soft warm simple plain ' +
  'floral striped stripes checked plaid patterned geometric abstract colorful colourful bright dark light shiny glossy matte ' +
  'big bigger large larger small smaller tiny mini long longer short shorter tall taller high low wide narrow slim round square ' +
  'oval rectangular curved flat heeled pointed open closed ankle knee running walking hiking training office outdoor indoor kids ' +
  'mens womens men women men\'s women\'s kid\'s unisex lace laces zip buckle strap straps wheels storage drawers arms cushioned tufted ' +
  'upholstered folding adjustable luxury beautiful pretty cute stylish diamond pearl sapphire ruby emerald ' +
  'heart chain corner winter summer beach party wedding').split(' '));

const ORDINALS = { first: 1, second: 2, third: 3, fourth: 4, fifth: 5, sixth: 6, last: -1 };
const FILLER = new Set(('a an the some any i im i\'m me my you we it is are am be do does can could would should will please ' +
  'show find get give want wanted need looking look search for of to and or have has got something anything ones one that this ' +
  'these those there what which hey hi hello ok okay yes maybe really just like make them instead now but in with try ' +
  'gift present mom dad mum wife husband friend girlfriend boyfriend sister brother birthday much many about let lets let\'s see buy think lookin how\'s how kind sort type stuff thing things only').split(' '));

const has = (text, w) => new RegExp(`(^|[^a-z])${w.replace(/[-]/g, '\\-')}(?=$|[^a-z])`).exec(text);

function findCategory(text) {
  // English puts the thing itself last ("desk lamp"), except before "for" ("a lamp for my desk").
  const head = text.split(/\bfor\b/)[0];
  for (const part of [head, text]) {
    let best = null;
    for (const [w, c] of WORDS) {
      for (const m of part.matchAll(new RegExp(`(?<![a-z])${w}(?![a-z])`, 'g'))) {
        const end = m.index + w.length;
        if (!best || end > best.end || (end === best.end && w.length > best.w.length)) best = { c, w, end };
      }
    }
    if (best) return best.c;
  }
  return null;
}
const findColors = text => [...new Set((text.match(/[a-z-]+/g) ?? []).map(w => COLOR_OF[w]).filter(Boolean))];

export const emptyState = () => ({ category: null, colors: [], words: [], without: [], page: 0 });

// ---- typos. Sound-alike letters cost half as much, so "blag" is closer to "black" than it looks.
const SOUNDS = ['ckgq', 'sz', 'fv', 'bp', 'dt', 'mn', 'eiy', 'aoue'];
const alike = (a, b) => SOUNDS.some(g => g.includes(a) && g.includes(b));
function distance(a, b) {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) {
    const x = a[i - 1], y = b[j - 1];
    const add = y === 'h' || (j > 1 && (y === b[j - 2] || alike(y, b[j - 2]))) ? 0.5 : 1;  // "wite", "blak", "yelow"
    const drop = i > 1 && x === a[i - 2] ? 0.5 : 1;                             // an extra double: "soffa"
    d[i][j] = Math.min(d[i - 1][j] + drop, d[i][j - 1] + add, d[i - 1][j - 1] + (x === y ? 0 : alike(x, y) ? 0.5 : 1));
    if (i > 1 && j > 1 && x === b[j - 2] && y === a[i - 2]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 0.75);
  }
  return d[a.length][b.length];
}
const TARGETS = [...new Set([...Object.keys(COLOR_OF), ...WORDS.flatMap(([w]) => w.split(' ')), ...STYLE, ...ABSENT_WORDS])]
  .filter(w => w.length > 2 && !FILLER.has(w));
const COMMON = new Set(('with without from under over than then also very more less most least other others another same different next back ' +
  'here where when who why will can could have been were was not no yes good best nice great love size price cost work home house ' +
  'room living bedroom kitchen bathroom gift someone person people time day night year old new used first second third fourth fifth sixth last boat boats chest mattress').split(' '));
const isWord = w => FILLER.has(w) || COMMON.has(w) || COLOR_OF[w] || TARGETS.includes(w);

const HEARD = { neckless: 'necklace', necklesses: 'necklaces', cushon: 'cushion', cusion: 'cushion', coach: 'couch', dinning: 'dining' };

// Corrects words that are not in the vocabulary or in any product name (known).
export function correct(text, known = new Set()) {
  const fixes = [], present = new Set(text.match(/[a-z]+/g) ?? []);
  const out = text.replace(/[a-z]{4,}/g, w => {
    if (isWord(w) || known.has(w)) return w;
    if (HEARD[w]) { fixes.push([w, HEARD[w]]); return HEARD[w]; }
    const limit = w.length <= 5 ? 1 : 1.5;
    let best = null;
    for (const t of TARGETS) {
      if (present.has(t) || Math.abs(t.length - w.length) > 2 || (t[0] !== w[0] && !alike(t[0], w[0]))) continue;
      const cost = distance(w, t) - (COLOR_OF[t] ? 0.1 : 0);  // colors matter most, so they win ties
      let same = 0;
      while (same < w.length && w[same] === t[same]) same++;
      if (cost <= limit && (!best || cost < best.cost || (cost === best.cost && same > best.same))) best = { t, cost, same };
    }
    if (!best) return w;
    fixes.push([w, best.t]);
    return best.t;
  });
  return { text: out, fixes };
}

// Returns { kind, state, ... } where kind is help | thanks | more | like | search | unclear.
export function understand(message, state = emptyState(), known = new Set()) {
  const { text, fixes } = correct(message.toLowerCase().replace(/[’]/g, "'").trim(), known);
  return { ...read(text, state), fixes };
}
function read(text, state) {
  const active = Boolean(state.category || state.colors.length || state.words.length);
  if (/^(thanks?|thank you|thx|great|perfect|cool|nice)\b[\s!.]*$/.test(text)) return { kind: 'thanks', state };
  if (/^(help|hi|hey|hello|yo)\b[\s!.]*$/.test(text) || /what can you do|who are you|how do(es)? (you|this|it) work/.test(text))
    return { kind: 'help', state };
  if (/^(show |see |any |give )?(me )?(some )?(more|others?|next)( options| results| ones| please)?[\s!.?]*$/.test(text))
    return active ? { kind: 'more', state: { ...state, page: state.page + 1 } } : { kind: 'unclear', state };

  if (/\b(prices?|priced|cost|costs|cheap|cheaper|cheapest|expensive|budget|discount|sale|size|sizes|stock|deliver|delivery|shipping|buy it|order|checkout)\b|how much|[$£€₹]\s*\d|\bunder \d/.test(text) && !findCategory(text))
    return { kind: 'shop', state };

  const like = /(?:like|similar to|closer to|as)\s+(?:the\s+|that\s+|this\s+)?(?:(first|second|third|fourth|fifth|sixth|last)|(?:number|no\.?|#)\s*(\d+))/.exec(text)
    ?? /^(?:the\s+)?(?:(first|second|third|fourth|fifth|sixth|last)|(?:number|no\.?|#)\s*(\d+))(?:\s+one)?[\s!.]*$/.exec(text);
  if (like) return { kind: 'like', position: like[1] ? ORDINALS[like[1]] : Number(like[2]), colors: findColors(text), state };

  // Pull out what the person does not want, then read the rest as what they do want.
  const without = [];
  // "Shoe rack" is not a shoe.
  const accessory = /\b(?:shoe|boot|hat|bag|ring|rug|wine) (?:rack|cleaner|polish|box|stand|holder|pad)s?\b/.exec(text);
  if (accessory) return { kind: 'absent', thing: accessory[0], state };
  const wanted = text.replace(/\b(?:not|no|without|except|isn't|aren't|don't want|avoid)\s+(?:any\s+|a\s+|the\s+|in\s+|made of\s+)?([a-z-]+)/g, (_, w) => {
    if (!FILLER.has(w)) without.push(w);
    return ' ';
  });
  const category = findCategory(wanted), colors = findColors(wanted);
  const named = new Set(category ? WORDS.filter(([, c]) => c === category).flatMap(([w]) => w.split(' ')) : []);
  // Keep style words ("leather", "running", "sneakers") because the model understands them.
  const words = (wanted.match(/[a-z][a-z'-]+/g) ?? []).filter(w => !FILLER.has(w) && !COLOR_OF[w] && !(category && named.has(w) &&
    (w === category || plural(w) === category)));
  if (!category && !colors.length && !words.length && !without.length) return { kind: 'unclear', state };

  // The thing asked for is the last word before "for", "with" or "in": "black sunglasses with gold frames".
  const head = (wanted.split(/\b(?:for|with|in|from|on)\b/)[0].match(/[a-z][a-z'-]+/g) ?? []).filter(w => words.includes(w)).at(-1);
  if (!category && head && ABSENT_WORDS.has(head)) return { kind: 'absent', thing: head, state };

  // Without a product named, only describing words change the current search. A new noun starts a new one.
  const unknown = words.filter(w => !STYLE.has(w));
  const cue = /^(in|with|but|make|more|less|and|only|not|no|without)\b/.test(text);
  const refining = active && !category && (cue || !unknown.length);
  if (!refining) return { kind: 'search', refined: false, thing: !category && unknown.includes(head) ? head : null, state: { category, colors, words, without, page: 0 } };
  return {
    kind: 'search', refined: true, thing: null,
    state: {
      category: state.category,
      colors: colors.length ? colors : state.colors.filter(c => !without.some(w => COLOR_OF[w] === c)),
      words: [...new Set([...state.words, ...words])].slice(-6),
      without: [...new Set([...state.without, ...without])].filter(w => !colors.includes(COLOR_OF[w])),
      page: 0,
    },
  };
}

const SINGULAR = { shelves: 'shelf', watches: 'watch', benches: 'bench', luggage: 'suitcase' };
const PAIRS = new Set(['shoes', 'boots', 'sandals', 'earrings', 'wall art']);  // read naturally without "a"
export const one = c => PAIRS.has(c) ? c : SINGULAR[c] ?? c.replace(/s$/, '');
const named = s => s.words.some(w => WORDS.some(([x, c]) => x === w && c === s.category));

// The sentence given to the image-text model. The build script precomputes the plain color + category ones.
export const phrase = s => {
  const what = [s.colors.join(' and '), s.words.join(' '),
    s.category ? (named(s) ? '' : one(s.category)) : s.words.length ? '' : 'product'].filter(Boolean).join(' ');
  return `a photo of ${PAIRS.has(s.category) ? '' : /^[aeiou]/.test(what) ? 'an ' : 'a '}${what}`;
};

export const describe = s => [s.colors.join(' and '), s.words.join(' '),
  s.category ? (named(s) ? '' : s.category) : s.words.length ? '' : 'products'].filter(Boolean).join(' ') +
  (s.without.length ? `, no ${s.without.join(' or ')}` : '');

// How many product names mention a word, in singular or plural.
export const mentions = (items, w) => {
  const forms = [w, plural(w), w.replace(/s$/, '')];
  return items.reduce((n, it) => n + (forms.some(f => has(it.n.toLowerCase(), f)) ? 1 : 0), 0);
};

// ---- checking results. Items: { n: name, c: category, k: color label, p: { color: share of the photo } }.
export function allowed(item, s) {
  if (s.category && item.c !== s.category) return false;
  const text = `${item.n} ${item.k}`.toLowerCase();
  return !s.without.some(w => has(text, w) || has(text, w.replace(/s$/, '')) ||
    (COLOR_OF[w] && (labels(item).has(COLOR_OF[w]) || (item.p?.[COLOR_OF[w]] ?? 0) > 0.35)));
}

// Colors a camera or a lamp easily turns into each other.
const NEAR = {
  black: ['grey'], white: ['beige', 'grey'], grey: ['black', 'white', 'blue'], red: ['pink', 'orange', 'brown'], orange: ['red', 'brown', 'yellow'],
  yellow: ['orange', 'beige', 'green'], green: ['yellow', 'grey', 'blue', 'black'], blue: ['purple', 'grey', 'black'], purple: ['pink', 'blue', 'red', 'black'],
  pink: ['red', 'purple', 'beige', 'orange', 'white'], brown: ['orange', 'beige', 'red', 'black'], beige: ['white', 'yellow', 'brown', 'grey', 'pink'],
  gold: ['yellow', 'orange', 'brown', 'beige'],
};
// "Yellow gold" is gold and "white gold" looks silver.
const familiesIn = text => new Set((text.toLowerCase().replace(/\b(yellow|rose|pink)[ -]gold/g, 'gold').replace(/\bwhite[ -]gold/g, 'silver').match(/[a-z-]+/g) ?? []).map(w => COLOR_OF[w]).filter(Boolean));
// The color field if it names a color, otherwise the product name.
function labels(item) {
  const field = familiesIn(item.k);
  return field.size ? field : familiesIn(item.n);
}

// How well an item fits a color, using both its label and its photo:
// 3 = both clearly agree, 2 = label with some support, 1 = only partly or only by photo, 0 = not that color.
export function colorFit(item, color) {
  const label = labels(item), photo = item.p ?? {};
  const share = photo[color] ?? 0, near = NEAR[color].reduce((t, n) => t + (photo[n] ?? 0), 0);
  if (color === 'gold') return label.has('gold') ? (near > 0.2 ? 3 : 2) : 0;  // no pixel is "gold", so trust the label
  if (label.has(color)) {
    if (share + near < 0.2) return 0;                      // the label says so, but the photo plainly does not
    if (share >= 0.4) return label.size > 1 ? 2 : 3;
    return label.size > 1 ? (share >= 0.15 ? 1 : 0) : share >= 0.12 ? 2 : 1;
  }
  if (!label.size && /\b(clear|transparent)\b/i.test(`${item.k} ${item.n}`)) return 0;
  if (!label.size) return share >= 0.55 ? 2 : 0;           // no color stated: go by the photo
  return share >= 0.75 && [...label].some(l => NEAR[color].includes(l)) ? 1 : 0;
}

// Keeps items that meet the request, closest first, with poor color fits moved down.
export function rank(ids, items, s) {
  const ok = ids.filter(i => allowed(items[i], s));
  if (!s.colors.length) return ok;
  return ok.map((id, place) => {
    const fits = s.colors.map(c => colorFit(items[id], c));
    return { id, best: Math.max(...fits), at: place + fits.reduce((t, f) => t + [40, 25, 8, 0][f], 0) };
  }).filter(x => x.best > 0).sort((a, b) => a.at - b.at).map(x => x.id);
}

// Colors this catalogue does have for a category, most common first.
export function colorsOf(items, category) {
  const n = {};
  for (const it of items) if (it.c === category) for (const c of Object.keys(COLORS)) if (colorFit(it, c) >= 2) n[c] = (n[c] ?? 0) + 1;
  return Object.entries(n).filter(([, k]) => k >= 3).sort((a, b) => b[1] - a[1]).map(([c]) => c);
}
