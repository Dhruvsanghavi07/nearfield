// Run with: node --test tests/chat.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { describe, emptyState, matches, mentions, phrase, understand } from '../web/chat.js';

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
  const item = { n: 'Tapered Leather Boot', c: 'boots', k: 'Navy' };
  assert.ok(matches(item, { ...emptyState(), category: 'boots', colors: ['blue'] }));
  assert.ok(!matches(item, { ...emptyState(), colors: ['red'] }), '"Tapered" is not red');
  assert.ok(!matches(item, { ...emptyState(), without: ['leather'] }));
});
test('describes the search', () => {
  assert.equal(describe(talk('black boots without laces').state), 'black boots, no laces');
});
