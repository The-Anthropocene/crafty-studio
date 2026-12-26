import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const page = readFileSync(new URL('../web/studio.html', import.meta.url), 'utf8');
const core = page.match(/<script id="studioCore">([\s\S]*?)<\/script>/)[1];
const names = [...core.matchAll(/^(?:const|function|class) (\w+)/gm)].map(m => m[1]);
const ui = new Function(`${core}; return {${names}}`)();

const picture = (label, more) => ({type: 'image', filename: `${label}.png`, label, enabled: true, ...more});
const video = (label, more) => ({type: 'video', filename: `${label}.mp4`, label, enabled: true, ...more});
const refmod = (label, inside, more) => ({name: `${label}.safetensors`, label, enabled: true, inside, ...more});
const named = refs => [...refs].map(r => r.name);

test('the page loads nothing from outside and opens no native dialog', () => {
  // ComfyUI runs offline for many people, and ComfyUI Desktop silently blocks prompt().
  for (const banned of [
    /(?:src|href|action)\s*=\s*["'](?:https?:)?\/\/.*/i, /@import.*|url\(\s*["']?(?:https?:)?\/\/.*|\bimport\s*\(.*|<link\b[^>]*stylesheet.*/i,
    /(?<![\w.$-])(?:window\.)?(?:alert|confirm|prompt)\s*\(.*/,
  ]) assert.equal(page.match(banned)?.[0], undefined);
});

test('names are only ever text', () => {
  const {html} = ui;
  assert.equal(`${html`<b title="${'"x"'}">${'<img onerror=1>'}</b>`}`, '<b title="&#34;x&#34;">&#60;img onerror=1&#62;</b>');
  assert.equal(`${html`<p>${[html`<i>${1}</i>`, false, null, 0]}</p>`}`, '<p><i>1</i>0</p>');
});

test('tags count what H3 receives, one kind at a time', () => {
  const scene = {
    cast_items: [picture('Off', {enabled: false}), picture('Keeper'), video('Beam'), picture('Empty', {filename: ''}), picture('Light')],
    refmods: [refmod('Coat', {picture: 2}, {enabled: false}), refmod('Lamplight', {picture: 3, video: 0, audio: 1})],
  };
  const refs = ui.references(scene);
  assert.deepEqual(refs.map(r => r.tag), ['', '<Picture 1>', '<Video 1>', '', '<Picture 2>', '', '<Picture 3-5> and <Audio 1>']);
  // Where the server puts the tags of those that are not sent: after the rest, rows without a file first.
  assert.deepEqual(refs.map(r => r.numbers.Picture), [[7, 7], [1, 1], undefined, [6, 6], [2, 2], [8, 9], [3, 5]]);
  assert.deepEqual([ui.tagAndName(refs[1]), ui.tagAndName(refs[6])], ['<Picture 1>(Keeper)', '<Picture 3-5> and <Audio 1>(Lampli)']);
  assert.equal(ui.places(refs.filter(r => r.sent), true), '5 of 9 pictures, 1 of 3 clips, 1 of 3 sounds');
});

test('a voice sample is tied to the only speaker of a prompt', () => {
  const prompt = `subject_definitions:
<Subject 1> is the keeper in <Picture 2> and <Picture 3-4>, with a grey beard.
<Subject 2> is the lamp room in <Picture 1>.

summary:
[reference generation] <Subject 1> lights the lamp.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the face is kept.

detailed_description:
[Shot 1] <Subject 1> (S1) says in a low voice, <d>[English] There you are.</d> <Subject 1> (S1) closes his lips.`;
  assert.deepEqual(ui.speaker(prompt), {who: '<Subject 1> (S1)', subject: '<Subject 1>', seen: '<Picture 2>,<Picture 3-4>'});
  assert.equal(ui.withVoice(prompt, '<Audio 1>'), prompt
    .replace('<Picture 1>.\n', '<Picture 1>.\n<Audio 1> is the voice-timbre reference for <Subject 1> (S1).\n').replace('[reference generation]', '[reference generation + audio reference]')
    .replace('face is kept.\n', 'face is kept.\n<Audio 1>: reference - its vocal timbre guides the dialogue delivery of <Subject 1> without copying the original signal.\n'));
  for (const other of ['', 'A man (S1) speaks.', '<Subject 1> (S1) speaks.', `${prompt} <Subject 2> (S2) answers.`, `${prompt} <Audio 1>`]) assert.equal(ui.withVoice(other, '<Audio 1>'), '');
});

test('a close-up joins the photo it was cut from', () => {
  assert.deepEqual(ui.faceSeen(300, {orig_h: 3000, eff_h: 1248}), {now: 125, closeUp: 300});
  assert.deepEqual(ui.faceSeen(900, {orig_h: 1200, eff_h: 1184}), {now: 888, closeUp: 420});
  assert.equal(ui.withPicture('<Subject 1> is the keeper in <Picture 1>, with a beard. Kept as in <Picture 1>.', '<Picture 1>', '<Picture 2>'),
    '<Subject 1> is the keeper in <Picture 1> and <Picture 2>, with a beard. Kept as in <Picture 1>.');
  for (const prompt of ['', '<Picture 3>', '<Picture 1> and <Picture 2>']) assert.equal(ui.withPicture(prompt, '<Picture 1>', '<Picture 2>'), '');
});

test('what a prompt mentions', () => {
  const refs = ui.references({
    cast_items: [picture('Keeper'), picture('Light'), video('Beam'), picture('Boat', {enabled: false})],
    refmods: [refmod('Coat', {picture: 1}, {enabled: false}), refmod('Lamp', {picture: 2}), refmod('sub\\Squall', {video: 1}, {label: ''})],
  });
  for (const [prompt, used, unsent = [], unknown = []] of [
    ['Nobody here', []],
    ['<Picture 2> and < image 1 >', ['Light', 'Keeper']],
    ['<Picture 1:Keeper> under <Video>', ['Keeper', 'Beam']],
    ['<Audio: waves on rocks>', []],
    ['<Picture 3-4> glows, <Video 2>', ['Lamp', 'Squall']],
    ['<Picture 4>', ['Lamp']],
    ['<Picture 5> rows', [], ['Boat']],
    ['<Picture 9>, <Video 3>', [], [], ['<Picture 9>', '<Video 3>']],
    ['<RefMod 2:Lamp>', ['Lamp']],  // its name says more than its number, which moves
    ['<RefMod 1:Coat>', [], ['Coat']],
    ['<RefMod:squall> <RefMod 2:sub/squall.safetensors>', ['Squall']],
    ['<RefMod 2:Renamed since>', ['Squall']],
  ]) {
    const got = ui.mentions(prompt, refs);
    assert.deepEqual([named(got.used), named(got.unsent), got.unknown], [used, unsent, unknown], prompt);
  }
});

test('a take says what it is shot without', () => {
  const refs = ui.references({cast_items: [picture('Keeper', {enabled: false}), picture('Boat', {filename: ''}), ...[1, 2, 3, 4, 5].map(i => video(`clip ${i}`))]});
  const says = (prompt, smart = true) => ui.shotWithout(prompt, refs, smart);
  assert.deepEqual(says('<Video 1> rolls in'), []);
  assert.deepEqual(says('<Picture 2> on <Picture 1>, <Video 1>'), [
    'Keeper is switched off, so this take is shot without it.', 'Boat has no file yet, so this take is shot without it.',
  ]);
  assert.deepEqual(says('<Video 1>, <Video 9> and <Audio>'), ['<Video 9> and <Audio> are not in the cast, so this take is shot without them.']);
  assert.deepEqual(says('<Video 1>', false), ['clip 4 and clip 5 are too many: H3 reads 3 clips per take, so this take is shot without them.']);
  const many = ui.references({cast_items: [picture('Keeper')], refmods: [refmod('Mara', {picture: 6}), refmod('Yula', {picture: 5})]});
  assert.deepEqual(ui.shotWithout('', many, true), ['H3 reads 9 pictures per take and this one has 12, so Mara and Yula send fewer photos.']);
  assert.deepEqual(ui.shotWithout('<Picture 1> and <Picture 2-7>', many, true), []);
});

test('a tag goes in at the cursor with a space only where one is missing', () => {
  assert.deepEqual(ui.insertTag('She turns.', 3, '<Picture 1>'), {text: 'She <Picture 1> turns.', at: 15});
  assert.deepEqual(ui.insertTag('She .', 4, '<Picture 1>'), {text: 'She <Picture 1>.', at: 15});
  assert.deepEqual(ui.insertTag('', 0, '<Picture 1>'), {text: '<Picture 1>', at: 11});
});

test('takes that no longer match their video, and the ones that continue from them', () => {
  const take = (index, more) => ({
    index, transition: 'continue', prompt: `p${index}`, duration: 6, video_path: `${index}.mp4`, checkpoint_id: `c${index}`, continued_from: index > 1 ? `c${index - 1}` : '',
    history: [{video_path: `${index}.mp4`, prompt: `p${index}`, duration: 6}], ...more,
  });
  const takes = [take(1, {transition: 'new'}), take(2), take(3), take(4, {transition: 'cut'})];
  assert.deepEqual(ui.worthReshooting(takes), []);
  assert.deepEqual(ui.worthReshooting(takes.with(1, take(2, {prompt: 'other words'}))), [2, 3]);  // 3 joins on to 2
  assert.equal(ui.outOfDate(take(2, {duration: 8}), take(1)), 'duration');
  assert.equal(ui.outOfDate(take(2), take(1, {checkpoint_id: 'shot again'})), 'join');
  assert.equal(ui.outOfDate(take(2, {continued_from: undefined}), take(1, {checkpoint_id: 'x'})), '', 'older renders do not say what they joined on to');
  assert.equal(ui.outOfDate(take(2, {continued_from: ''}), take(1, {checkpoint_id: ''})), 'join', 'a clip of your own is only known by its file, and this was shot as a cut');
  // Shot again with the ending it had, take 2 still fits before take 3, which goes on from the clip c2.
  const again = take(2, {checkpoint_id: 'new', video_path: 'new.mp4', keep_ending: true, history: [{video_path: 'new.mp4', prompt: 'p2', duration: 6, ending: 'c2'}]});
  assert.deepEqual([ui.endingToKeep(takes[1], takes[2]), ui.endingToKeep(again, takes[2]), ui.endingToKeep(takes[2], takes[3])], ['c2', 'c2', '']);
  assert.deepEqual([ui.outOfDate(takes[2], again), ui.worthReshooting(takes.with(1, {...again, prompt: 'other words'}))], ['', [2]]);
  // A clip of your own is known by its file, also when its faces were fixed. What goes on from it has the old faces then.
  const own = take(1, {checkpoint_id: '', video_path: 'fixed.mp4', history: [{video_path: 'fixed.mp4', fixed: {faces: 1, of: 'own.mp4', at: 5}}]});
  assert.deepEqual([take(2, {continued_from: 'own.mp4'}), takes[1]].map(t => [ui.outOfDate(t, own), ui.facesDiffer(own, t)]), [['', true], ['join', false]]);
  // ComfyUI uses a file name again once the old file is gone, so the newest attempt with that name is the one on screen.
  assert.equal(ui.outOfDate(take(1, {history: [{video_path: '1.mp4', prompt: 'long gone'}, {video_path: '1.mp4', prompt: 'p1'}]})), '');
});

test('a model is told by what differs, and the one you chose for a take is not out of date', () => {
  assert.equal(ui.recipeInWords({model: 'h3\\plain.safetensors', loras: [], engine: {steps: 16, sampler_name: 'res_multistep', spark_mode: 'Off'}}), 'plain, no LoRA, 16 steps, res_multistep, Spark Off');
  assert.equal(ui.recipeInWords({model: 'sensenova.safetensors', engine: {steps: 6, sampler_name: 'lcm', scheduler: 'beta57', video_shift: 5}}), 'sensenova, 6 steps, lcm, beta57, shift 5');
  assert.equal(ui.recipeInWords({text_encoder: 'qwen_32b.safetensors', loras: [{name: 'turbo.safetensors', strength: 1}], engine: {}}), 'qwen_32b, turbo 1');
  assert.equal(ui.recipeInWords({loras: [{name: 'turbo.safetensors', strength: 1}], engine: {}}), 'turbo 1');
  assert.deepEqual([{regen_refiner_lora: 'h3\\fine.safetensors', regen_lora_strength: 0.8, regen_target: 'Original'}, {enable_hires_regen: true, regen_target: '2K', spark_mode: 'Both Passes'}, {regen_target: 'Original'}].map(ui.engineSummary), ['Hi-Res with fine, strength 0.8, size of the draft', 'Spark Both Passes', '']);
  assert.equal(ui.comparedInWords({model: 'plain.safetensors', loras: [], engine: {steps: 8, regen_refiner_lora: 'ic.safetensors', regen_lora_strength: 1, regen_clean_finish: true, regen_target: '2K'}}), 'ic, strength 1, without your LoRAs, 2K');
  const shot = more => ({index: 1, video_path: '1.mp4', prompt: 'p', duration: 6, history: [{video_path: '1.mp4', prompt: 'p', duration: 6, model: 'plain.safetensors', ...more}]});
  assert.equal(ui.outOfDate(shot({}), null, [], 'merge.safetensors'), 'model');
  assert.equal(ui.outOfDate(shot({text_encoder: 'qwen_9b.safetensors'}), null, [], 'plain.safetensors', 'qwen_32b.safetensors'), 'encoder');
  assert.equal(ui.outOfDate(shot({compared: 1}), null, [], 'merge.safetensors'), '');
  const finished = shot({checkpoint_id: 'c'});
  finished.history.unshift({video_path: 'draft.mp4', model: 'plain.safetensors', compared: 1, checkpoint_id: 'c'});
  assert.equal(ui.outOfDate(finished, null, [], 'merge.safetensors'), '', 'the Hi-Res pass of the one you chose');
  assert.equal(ui.outOfDate(shot({model: undefined}), null, [], 'merge.safetensors'), '', 'older renders do not say which model it was');
});

test('how long a shoot will take, from takes already shot or else from what each one costs', () => {
  const takes = [{index: 1, duration: 8, render_seconds: 800}, {index: 2, duration: 4}, {index: 3, duration: 6}];
  assert.equal(ui.secondsToShoot(takes, [2, 3], () => 1), 1000);
  assert.equal(ui.secondsToShoot(takes.slice(1), [2, 3], t => t.duration * 10), 100);
  const shot = attempt => ({index: 1, duration: 8, video_path: 'a.mp4', render_seconds: attempt.render_seconds, history: [{video_path: 'a.mp4', ...attempt}]});
  assert.deepEqual([{render_seconds: 900, draft_seconds: 400}, {render_seconds: 400, hires: false}, {render_seconds: 900}].map(a => ui.draftTime(shot(a))), [400, 400, 0]);
  assert.equal(Math.round(ui.guessSeconds(43, 8, 0) / 60), 9);  // 8 s in 1376x768: 392 s of steps, measured on a 5060 Ti, and two minutes around them
});

test('a film is out of date when the takes in it change', () => {
  const takes = ['a', 'b', 'c'].map(f => ({video_path: f, selected: f !== 'c'})), film = {stitched_path: 'film.mp4', stitched_from: ['a', 'b'], takes};
  assert.equal(ui.cutIsStale(film), false);
  assert.equal(ui.cutIsStale({...film, takes: takes.toReversed()}), true);
  assert.equal(ui.cutIsStale({...film, stitched_from: undefined}), false);
});

test('typing is never lost: unsaved edits go on top of fresh data, and failed ones underneath newer ones', () => {
  const fresh = {brief: 'server', name: 'n', takes: [{uid: 'a', prompt: 'server', status: 'done'}, {uid: 'b', prompt: 'b'}]};
  const failed = {scene: {brief: 'first'}, takes: {a: {prompt: 'first', title: 't'}}}, since = {scene: {}, takes: {a: {prompt: 'second'}}};
  assert.deepEqual(ui.withEdits(fresh, ui.stackEdits(failed, since)), {
    brief: 'first', name: 'n', takes: [{uid: 'a', prompt: 'second', title: 't', status: 'done'}, {uid: 'b', prompt: 'b'}],
  });
  assert.equal(fresh.takes[0].prompt, 'server');
});

test('canvas: sizes snap to 32, and only real differences are copied', () => {
  assert.deepEqual([1080, 1, 9999].map(ui.snap32), [1088, 128, 4096]);
  assert.deepEqual([[0, 0], [768, 1376], [640, 640]].map(([w, h]) => ui.canvasPreset({width_override: w, height_override: h}, ['1376x768'])), ['', '1376x768', null]);
  const live = {width: 1376, height: 768, duration: 6, overlap_frames: 22, engine_overrides: {steps: 8, spark_mode: 'Off'}};
  const scene = {width_override: 1376, height_override: 768, default_duration: 6, overlap_frames: 22, engine_overrides: {spark_mode: 'Off', steps: 8}};
  assert.deepEqual(ui.canvasChanges(live, scene), {});
  assert.deepEqual(ui.canvasDifferences(ui.canvasChanges(live, {...scene, overlap_frames: 39, engine_overrides: {steps: 6}})), ['a different overlap', 'other engine settings']);
  const workflow = {canvas: [1376, 768], engine: {steps: 8, spark_mode: 'Off'}, files: [], loras: []}, open = {default_duration: 6, overlap_frames: 22, engine_overrides: {}};
  assert.deepEqual(ui.canvasChanges(live, open, workflow), {}, 'what a scene leaves open is as in its workflow');
  assert.deepEqual(ui.canvasDifferences(ui.canvasChanges({...live, width: 1024}, {...open, engine_overrides: {steps: 6}}, workflow)), ['a different size', 'other engine settings']);
});

test('live charts: a value nobody measured is unknown, not zero', () => {
  const none = ui.noiseogram({step: 0, total: 8});
  assert.deepEqual([none.sigmaNow, none.deltaNow, none.delta, none.sigma, none.steps], [null, null, [], [], 8]);
  const some = ui.noiseogram({step: 2, total: 4, sigma: 0.5, sigmas: [1, .8, .5, .2, 0], delta_history: [{step: 1, delta: .3}, {step: 2, delta: .1}, {step: 3, delta: null}]});
  assert.deepEqual([some.sigmaNow, some.deltaNow, some.delta], [0.5, 0.1, [[0.25, 0.3], [0.5, 0.1]]]);
  assert.equal(ui.linePath([[0, 1], [1, 0]], 1), 'M0.00 0.00L100.00 40.00');
});
