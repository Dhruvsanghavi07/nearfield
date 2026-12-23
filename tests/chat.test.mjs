// Run with: node --test tests/chat.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { allowed, colorFit, colorsOf, correct, describe, emptyState, mentions, phrase, rank, understand } from '../web/chat.js';

const talk = (...msgs) => msgs.reduce((r, m) => understand(m, r.state), { state: emptyState() });

test('reads color, category and style', () => {
  const { kind, state } = talk('show me red running shoes');
  assert.equal(kind, 'search');
  assert.deepEqual([state.category, state.colors, state.words], ['shoes', ['red'], ['running']]);
  assert.equal(phrase(state), 'a photo of red running shoes');
});
test('plain color and category give the precomputed phrase', () => {
  assert.equal(phrase(talk('I am looking for a blue sofa').state), 'a photo of a blue sofa');
  assert.equal(phrase(talk('lamps').state), 'a photo of a lamp');
  assert.equal(phrase(talk('orange ottoman').state), 'a photo of an orange ottoman');
});
test('refines the current search', () => {
  const s = talk('leather handbags', 'in black', 'not leather').state;
  assert.deepEqual([s.category, s.colors, s.without], ['handbags', ['black'], ['leather']]);
  assert.deepEqual(talk('a red sofa', 'make it green').state.colors, ['green']);
  assert.deepEqual(talk('a red sofa', 'not red').state.colors, []);
});
test('a new category starts a new search', () => {
  const s = talk('red leather sofa', 'show me wooden desks').state;
  assert.deepEqual([s.category, s.colors, s.words], ['desks', [], ['wooden']]);
});
test('handles purpose, more, likes and small talk', () => {
  assert.equal(talk('a lamp for my desk').state.category, 'lamps');
  assert.equal(talk('desk lamp').state.category, 'lamps');
  const more = talk('rugs', 'show me more');
  assert.deepEqual([more.kind, more.state.page], ['more', 1]);
  const like = talk('rugs', 'something like the second one but blue');
  assert.deepEqual([like.kind, like.position, like.colors], ['like', 2, ['blue']]);
  assert.equal(talk('chairs', '#3').position, 3);
  assert.equal(talk('hello!').kind, 'help');
  assert.equal(talk('thanks').kind, 'thanks');
  assert.equal(talk('more').kind, 'unclear');
  assert.equal(talk('???').kind, 'unclear');
});
test('a product it does not know is never mixed into the last search', () => {
  for (const m of ['A black sunglasses', 'sunglasses', 'show me red dresses', 'a blue t-shirt', 'headphones for running', 'black jeans with gold buttons']) {
    const r = talk('red shoes', m);
    assert.equal(r.kind, 'absent', m);
    assert.equal(r.state.category, 'shoes', 'the old search stays available');
  }
  const r = talk('red shoes', 'a black trampoline');
  assert.deepEqual([r.kind, r.refined, r.thing, r.state.category], ['search', false, 'trampoline', null]);
  assert.equal(mentions([{ n: 'Garden Trampolines' }, { n: 'Red Shoe' }], 'trampoline'), 1);
});
test('describing words still refine, and near-misses still work', () => {
  for (const m of ['leather', 'more formal', 'something vintage', 'with laces', 'blue ones', 'bigger'])
    assert.equal(talk('red shoes', m).state.category, 'shoes', m);
  assert.equal(talk('dress shoes').state.category, 'shoes');
  assert.equal(talk('a belt bag').state.category, 'handbags');
  assert.equal(talk('glass table').state.category, 'tables');
  assert.equal(talk('a table lamp').state.category, 'lamps');
  assert.equal(talk('red shoes', 'something for a beach holiday').kind, 'search');
});
test('is honest about prices, sizes and lookalike names', () => {
  for (const m of ['how much is the first one', 'size 10', 'more expensive', 'under $50']) assert.equal(talk('red shoes', m).kind, 'shop', m);
  assert.equal(talk('red shoes', 'shoe rack').kind, 'absent');
  assert.equal(talk('i need a gift for my mom').kind, 'unclear');
  assert.equal(talk('cheap red heels').state.category, 'shoes');
});
test('checks labels without matching inside words', () => {
  const item = { n: 'Tapered Leather Boot', c: 'boots', k: 'Navy', p: { blue: 0.8 } };
  assert.ok(allowed(item, { ...emptyState(), category: 'boots' }));
  assert.equal(colorFit(item, 'blue'), 3);
  assert.equal(colorFit(item, 'red'), 0, '"Tapered" is not red');
  assert.ok(!allowed(item, { ...emptyState(), without: ['leather'] }));
  assert.ok(!allowed(item, { ...emptyState(), without: ['blue'] }));
});
test('a color search needs the label and the photo to agree', () => {
  const bag = (k, p, n = 'Tote Bag') => ({ n, c: 'handbags', k, p });
  assert.equal(colorFit(bag('Black', { black: 0.9 }), 'black'), 3);
  assert.equal(colorFit(bag('Black', { brown: 0.9 }), 'black'), 0, 'labelled black, photo is brown');
  assert.equal(colorFit(bag('Tan', { brown: 0.9 }), 'black'), 0);
  assert.equal(colorFit(bag('Tan', { black: 0.9 }), 'black'), 0, 'labelled tan');
  assert.equal(colorFit(bag('', { black: 0.9 }), 'black'), 2, 'no label, so the photo decides');
  assert.equal(colorFit(bag('Navy', { black: 0.7, blue: 0.2 }), 'blue'), 2, 'dark navy');
  assert.equal(colorFit(bag('Clear', { black: 0.6 }), 'black'), 0, 'see-through');
  assert.equal(colorFit(bag('Yellow Gold', { yellow: 0.9 }), 'yellow'), 0);
  assert.ok(colorFit(bag('Yellow Gold', { yellow: 0.9 }), 'gold') > 0);
  assert.ok(colorFit(bag('Hunter Green', { black: 0.79, green: 0.11 }), 'green') > 0, 'very dark green');
  const items = [bag('Tan', { brown: 0.9 }), bag('Black/White', { black: 0.5, white: 0.4 }), bag('Black', { black: 0.9 }), bag('Black', { brown: 1 })];
  assert.deepEqual(rank([0, 1, 2, 3], items, { ...emptyState(), category: 'handbags', colors: ['black'] }), [2, 1]);
  assert.deepEqual(colorsOf([...items, ...items, ...items], 'handbags'), ['black', 'brown', 'white'].filter(c => c !== 'white' || colorFit(items[1], 'white') >= 2));
});
test('understands typos and leaves real words alone', () => {
  const s = m => understand(m).state;
  for (const [m, c, k] of [['a blag bag', 'handbags', 'black'], ['blak shose', 'shoes', 'black'], ['balck boots', 'boots', 'black'], ['yelow sofa', 'sofas', 'yellow'],
    ['bleu rug', 'rugs', 'blue'], ['grean chiar', 'chairs', 'green'], ['purpel pilow', 'pillows', 'purple'], ['broun wallett', 'wallets', 'brown'], ['wite snekers', 'shoes', 'white'],
    ['red soffa', 'sofas', 'red'], ['pinck hadnbag', 'handbags', 'pink'], ['gold neckless', 'necklaces', 'gold'], ['orenge lampp', 'lamps', 'orange']])
    assert.deepEqual([s(m).category, s(m).colors], [c, [k]], m);
  assert.equal(understand('blag bag').fixes[0].join(), 'blag,black');
  assert.equal(understand('black sunglases').kind, 'absent');
  assert.deepEqual(correct('nike shoes', new Set(['nike'])).fixes, []);
  for (const m of ['show me something nice for the living room', 'black leather boots with laces', 'what about a round wooden table']) assert.deepEqual(correct(m).fixes, [], m);
});
test('describes the search', () => {
  assert.equal(describe(talk('black boots without laces').state), 'black boots, no laces');
});
