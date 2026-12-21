import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {runInNewContext} from 'node:vm';

const html = readFileSync(new URL('../web/studio.html', import.meta.url), 'utf8');
const script = html.match(/<script id="metalDraftScript">([\s\S]+?)<\/script>/)[1];
const {metalWorkflow, openMetalDraft} = runInNewContext(script + '\n({metalWorkflow, openMetalDraft})');

test('export a fixed-seed MLX canvas with a fresh image picker and one saver', () => {
  const graph = metalWorkflow(2, 'Wind in the trees.', '768 x 448', 5, 0);
  const [image, video, save] = graph.nodes;
  assert.equal(image.type, 'LoadImage');
  assert.equal(image.widgets_values[0], '');
  assert.equal(video.type, 'CraftyMetalLTX25');
  assert.deepEqual([...video.widgets_values],
    ['Wind in the trees.', 0, 'fixed', '768 x 448', 5, true, 'Crafty MLX (preview)']);
  assert.equal(save.type, 'SaveVideo');
  assert.equal(save.widgets_values[0], 'Crafty/Showrunner/MLX/Take02');
  for (const [id, from, slot, to, target, kind] of graph.links) {
    const output = graph.nodes.find(n => n.id === from).outputs[slot];
    const input = graph.nodes.find(n => n.id === to).inputs[target];
    assert.equal(input.link, id);
    assert.ok(output.links.includes(id));
    assert.equal(output.type, kind);
    assert.equal(input.type, kind);
  }
});

test('reject H3-only inputs and invalid values without clamping or truncation', () => {
  for (const patch of [{index:0}, {seed:-1}, {seed:2**32}, {seconds:6}, {seconds:2.5},
    {seconds:0}, {size:'1376 x 768'}, {motion:' '}, {motion:'<Picture 1> turns.'},
    {motion:'Look at <RefMod 1:Sailor>.'}]) {
    const data = {index:1, motion:'Wave', size:'576 x 1024', seconds:1, seed:2**32-1, ...patch};
    assert.throws(() => metalWorkflow(...Object.values(data)));
  }
  assert.doesNotThrow(() => metalWorkflow(1, 'Wave', '576 x 1024', 1, 2**32-1));
  assert.equal(openMetalDraft({transition:'continue'}), undefined);
});

test('editing the draft leaves the H3 seed, duration and prompt intact', () => {
  const fields = {motion:{}, canvas:{replaceChildren() {}}, seconds:{}, draftSeed:{}};
  const form = {dataset:{}, elements:fields};
  const controls = {metalForm:form, metalDraft:{showModal() {}}, metalNote:{}, metalTitle:{}, metalError:{}};
  const open = runInNewContext(script + '\nopenMetalDraft', {
    document:{getElementById: id => controls[id]}, Option:class {}
  });
  const take = Object.freeze({transition:'cut', index:3, seed:2**40, duration:6, prompt:'At sea.'});
  open(take);
  assert.equal(fields.draftSeed.value, '');
  assert.equal(fields.seconds.value, '');
  fields.motion.value = 'Wind.';
  fields.draftSeed.value = 0;
  fields.seconds.value = 1;
  assert.deepEqual([take.prompt, take.seed, take.duration], ['At sea.', 2**40, 6]);
});
