import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {runInNewContext} from 'node:vm';

const src = readFileSync(new URL('../web/showrunner_ext.js', import.meta.url), 'utf8');
const attach = src.slice(src.indexOf('function attachRefineDeskUI('), src.indexOf('function attachRefNormalizerUI('));
const relay = 'RelayVSR 2x (Zero-RAM 4K/5K)';
const vsr = 'RTX VSR (10-bit)';
const native = 'RTX Denoise (1.0x)';

function desk(mode) {
  const fields = [];
  const noop = () => {};
  const document = {createElement: tag => {
    const el = {
      tag, style: {}, children: [], classList: {toggle: noop}, addEventListener: noop, setAttribute: noop,
      append(...items) { this.children.push(...items); },
      appendChild(child) { this.append(child); },
      get firstChild() { return this.children[0]; },
      set innerHTML(text) { assert.equal(text, ''); this.children = []; },
    };
    fields.push(el);
    return el;
  }};
  const controls = {
    upscaler: mode, upscale_factor: 1.5, rtx_strength: 0.85, rtx_quality: 'HIGHBITRATE_ULTRA',
    rtx_denoise: 0, rtx_deblur: 0, flat_field_strength: 0.35,
    saturation: 1, stream_quality: 10, sharpen: 0.25, deflicker_window: 5, seed: 42,
  };
  const widgets = Object.entries(controls).map(([name, value]) => ({name, value}));
  const bind = runInNewContext(attach + '\nattachRefineDeskUI', {
    document, ensureStyles: noop, keepKeys: noop, hideLoraUnderlyingWidget: noop, fillInDates: noop, addPanel: () => noop, fetchJson: async () => ({}),
  });
  bind({widgets});
  const field = label => fields.find(el => el.firstChild?.textContent === label).children[1];
  return {
    field,
    change(label, value) { const input = field(label); input.value = value; input.onchange(); },
    saved(name) { return widgets.find(w => w.name === name).value; },
  };
}

test('RelayVSR repairs a stale scale on load and restores a custom scale on return to RTX', () => {
  const ui = desk(relay);
  assert.equal(ui.field('Scale ×').value, '2');
  assert.equal(ui.field('Scale ×').disabled, true);
  assert.equal(ui.saved('upscale_factor'), 2);
  assert.equal(ui.field('Relay detail').value, '0.85');
  ui.change('Upscaler', vsr);
  assert.equal(ui.field('Scale ×').disabled, false);
  assert.equal(ui.field('Scale ×').value, '1.5');
  ui.change('Scale ×', '1.75');
  ui.change('Upscaler', relay);
  assert.equal(ui.saved('upscale_factor'), 2);
  ui.change('Upscaler', 'Lanczos');
  assert.equal(ui.saved('upscale_factor'), 1.75);
});

test('cleanup strengths stay independent and native presets cannot cancel VSR', () => {
  const ui = desk(vsr);
  ui.change('RTX Denoise · 0 off', '0.20');
  ui.change('RTX Deblur · 0 off', '0.15');
  ui.change('Upscaler', native);
  assert.equal(ui.field('Scale ×').value, '1');
  assert.equal(ui.field('RTX Denoise · 0 off').disabled, true);
  assert.equal(ui.saved('rtx_quality'), 'DENOISE_ULTRA');
  ui.change('Upscaler', vsr);
  assert.equal(ui.saved('rtx_quality'), 'HIGHBITRATE_ULTRA');
  assert.equal(ui.saved('rtx_denoise'), 0.20);
  assert.equal(ui.saved('rtx_deblur'), 0.15);
  assert.equal(ui.field('RTX Denoise · 0 off').disabled, false);
  ui.change('Str', '1.25');
  assert.equal(ui.saved('flat_field_strength'), 1.25);
});

test('zero is a setting, and a box shows what the node got', () => {
  const ui = desk(vsr);
  for (const [label, name, typed, saved] of [
    ['Saturation', 'saturation', '0', 0], ['QP', 'stream_quality', '0', 0], ['Seed', 'seed', '0', 0],
    ['Sharpen', 'sharpen', '9', 1.5], ['Window (f)', 'deflicker_window', '6', 7], ['Saturation', 'saturation', '', 1],
  ]) {
    ui.change(label, typed);
    assert.equal(ui.saved(name), saved, label);
    assert.equal(ui.field(label).value, String(saved), label);
  }
});
