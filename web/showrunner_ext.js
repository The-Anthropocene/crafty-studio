/**
 * Crafty LLM Showrunner: Native ComfyUI Frontend Extension (ES module, zero build step)
 *
 * Provides:
 *   1. Left-Sidebar Studio Tab ("Showrunner") with Full-Screen Studio modal popout
 *      (plus a safe floating button fallback for older ComfyUI builds).
 *   2. Large-format interactive Director panel DOM widget on CraftyShowrunnerDirector
 *      (Canvas & Scaling presets, Cast & Refs local file picker + input/ browser + lightbox,
 *       RefMods picker + strength sliders, Continuity Vault bar, and live H3 Token Meter pill).
 *   3. Compact 1-row-per-LoRA DOM UI on CraftyLoraStacker.
 *   4. Inline video preview player on CraftyVideoCombine.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXT_NAME = "Crafty.LLMShowrunner";
const API_PREFIX = "/crafty_showrunner";

function apiUrl(path) {
  const full = path.startsWith(API_PREFIX) ? path : API_PREFIX + path;
  if (api && typeof api.apiURL === "function") {
    return api.apiURL(full);
  }
  return full;
}

async function fetchJson(path, opts = {}) {
  const res = await fetch(apiUrl(path), opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function refMediaUrl(item) {
  if (!item) return "";
  if (item.abs_path) {
    return `${apiUrl("/media")}?path=${encodeURIComponent(item.abs_path)}`;
  }
  if (item.filename) {
    const clean = String(item.filename).replace(/\\/g, "/");
    const slash = clean.lastIndexOf("/");
    const subfolder = slash >= 0 ? clean.slice(0, slash) : "";
    const fname = slash >= 0 ? clean.slice(slash + 1) : clean;
    const qs = new URLSearchParams({ filename: fname, type: "input" });
    if (subfolder) qs.set("subfolder", subfolder);
    const viewPath = `/view?${qs.toString()}`;
    return api && typeof api.apiURL === "function" ? api.apiURL(viewPath) : viewPath;
  }
  return "";
}

// ---------------------------------------------------------------------------
// Shared Stylesheet Injection
// ---------------------------------------------------------------------------
function ensureStyles() {
  if (document.getElementById("crafty-showrunner-ext-css")) return;
  const style = document.createElement("style");
  style.id = "crafty-showrunner-ext-css";
  style.textContent = `
    /* The Showrunner page, in the sidebar and in the full-screen window. The page draws its own header. */
    .crafty-sr-studio { position: relative; width: 100%; height: 100%; background: #10171f; }
    .crafty-sr-iframe { display: block; width: 100%; height: 100%; border: 0; }
    .crafty-sr-wait {
      position: absolute; inset: 0 0 auto; display: flex; align-items: center; gap: 10px; min-height: 48px; padding: 0 14px;
      background: #131d26; border-bottom: 1px solid #2b3a47; color: #ccd7e3; font: 14px/1.4 Inter, system-ui, sans-serif;
    }
    .crafty-sr-wait button { margin-left: auto; }
    .crafty-sr-studio.ready .crafty-sr-wait { display: none; }
    .crafty-sr-window {
      width: 97vw; height: 95vh; max-width: none; max-height: none; margin: auto; padding: 0; overflow: hidden;
      background: #10171f; border: 1px solid #344454; border-radius: 14px; box-shadow: 0 24px 70px rgba(0, 0, 0, 0.72);
    }
    .crafty-sr-window::backdrop { background: rgba(4, 7, 13, 0.8); }
    .crafty-sr-mark {
      display: inline-block; flex: none; width: 24px; height: 24px; background: currentColor;
      -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath transform='rotate(-10 3.6 12.2)' d='M3.6 12.2 6.4 6.9h6l-2.8 5.3Zm8 0 2.8-5.3h6l-2.8 5.3Zm8 0 2.8-5.3h6l-2.8 5.3Z'/%3E%3Cpath fill-rule='evenodd' d='M6.4 14.6h19.2a2.8 2.8 0 0 1 2.8 2.8v7.8a2.8 2.8 0 0 1-2.8 2.8H6.4a2.8 2.8 0 0 1-2.8-2.8v-7.8a2.8 2.8 0 0 1 2.8-2.8Zm1 5.9a.95.95 0 0 0 0 1.9h2.4c.33 0 .63-.17.8-.45l.86-1.38 1.63 3.98c.32.8 1.45.8 1.76-.02L16 20.4l1.15 4.13c.23.83 1.4.88 1.77.02l1.62-3.98.87 1.38c.17.28.47.45.8.45h2.39a.95.95 0 0 0 0-1.9h-1.87l-1.57-2.5a.95.95 0 0 0-1.68.14l-1.2 2.93-1.36-4.2a.95.95 0 0 0-1.83 0l-1.36 4.2-1.2-2.93a.95.95 0 0 0-1.68-.14L9.28 20.5Z'/%3E%3C/svg%3E") center / contain no-repeat;
      mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath transform='rotate(-10 3.6 12.2)' d='M3.6 12.2 6.4 6.9h6l-2.8 5.3Zm8 0 2.8-5.3h6l-2.8 5.3Zm8 0 2.8-5.3h6l-2.8 5.3Z'/%3E%3Cpath fill-rule='evenodd' d='M6.4 14.6h19.2a2.8 2.8 0 0 1 2.8 2.8v7.8a2.8 2.8 0 0 1-2.8 2.8H6.4a2.8 2.8 0 0 1-2.8-2.8v-7.8a2.8 2.8 0 0 1 2.8-2.8Zm1 5.9a.95.95 0 0 0 0 1.9h2.4c.33 0 .63-.17.8-.45l.86-1.38 1.63 3.98c.32.8 1.45.8 1.76-.02L16 20.4l1.15 4.13c.23.83 1.4.88 1.77.02l1.62-3.98.87 1.38c.17.28.47.45.8.45h2.39a.95.95 0 0 0 0-1.9h-1.87l-1.57-2.5a.95.95 0 0 0-1.68.14l-1.2 2.93-1.36-4.2a.95.95 0 0 0-1.83 0l-1.36 4.2-1.2-2.93a.95.95 0 0 0-1.68-.14L9.28 20.5Z'/%3E%3C/svg%3E") center / contain no-repeat;
    }
    .crafty-sr-wait .crafty-sr-mark { color: #70e5cf; }
    .side-bar-button-icon.crafty-sr-mark { width: 22px; height: 22px; }
    .crafty-sr-btn {
      background: #171e2c; color: #e6ecf8; border: 1px solid #253046; border-radius: 6px;
      padding: 4px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
      display: inline-flex; align-items: center; gap: 4px; transition: border-color .15s;
    }
    .crafty-sr-btn:hover { border-color: #38bdf8; }
    .crafty-sr-btn.primary {
      background: linear-gradient(135deg, #0284c7, #6366f1); border-color: transparent; color: #fff;
    }
    .crafty-sr-btn.danger { background: #7f1d1d; border-color: #ef4444; color: #fef2f2; }
    .crafty-sr-btn.active { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }

    /* Input folder browser */
    .crafty-sr-modal-backdrop {
      position: fixed; inset: 0; z-index: 99990; background: rgba(4, 7, 13, 0.84);
      backdrop-filter: blur(4px); display: flex; align-items: center; justify-content: center;
      padding: 18px;
    }
    .crafty-sr-modal {
      width: 96vw; height: 94vh; background: #0b0e14; border: 1px solid #253046;
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      box-shadow: 0 24px 70px rgba(0, 0, 0, 0.72);
    }
    .crafty-sr-modal-bar {
      display: flex; align-items: center; justify-content: space-between;
      padding: 9px 14px; background: #121722; border-bottom: 1px solid #253046;
      color: #e6ecf8; font-family: Inter, system-ui, sans-serif; font-size: 13px; font-weight: 700;
    }

    /* Lightbox Overlay */
    .crafty-sr-lightbox {
      position: fixed; inset: 0; z-index: 99995; background: rgba(4, 7, 13, 0.88);
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      padding: 24px; gap: 12px;
    }
    .crafty-sr-lightbox img, .crafty-sr-lightbox video {
      max-width: 88vw; max-height: 80vh; border-radius: 10px; border: 1px solid #334155;
      background: #000;
    }
    .crafty-sr-lightbox-bar {
      display: flex; align-items: center; gap: 14px; color: #cbd5e1;
      font-family: Inter, system-ui, sans-serif; font-size: 12px;
    }

    /* Fallback floating launcher */
    .crafty-sr-fab {
      position: fixed; right: 18px; bottom: 18px; z-index: 99980;
      display: flex; align-items: center; gap: 8px; background: #70e5cf; color: #072521;
      border: 0; border-radius: 999px;
      padding: 8px 16px 8px 12px; font-family: Inter, system-ui, sans-serif; font-size: 13px; font-weight: 650;
      cursor: pointer; box-shadow: 0 8px 26px rgba(0,0,0,0.45);
    }

    /* The classic canvas and Nodes 2.0 pass on different line heights. */
    .crafty-dir-root, .crafty-lora-root, .crafty-eng-root, .crafty-prev-root, .crafty-save-root { line-height: 1.5; }

    /* Interactive Director Canvas Node Panel */
    .crafty-dir-root {
      width: 100%; height: 100%; box-sizing: border-box; overflow-y: auto;
      background: #0d121c; color: #e6ecf8; border: 1px solid #253046; border-radius: 8px;
      padding: 8px; font-family: Inter, system-ui, sans-serif; font-size: 11px;
      display: flex; flex-direction: column; gap: 8px; user-select: none;
    }
    .crafty-dir-hdr {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      padding-bottom: 6px; border-bottom: 1px solid #253046; flex-wrap: wrap;
    }
    .crafty-dir-title { font-weight: 700; font-size: 12px; color: #f8fafc; display: flex; align-items: center; gap: 5px; }
    .crafty-tok-pill {
      font-family: ui-monospace, Consolas, monospace; font-size: 10px; font-weight: 700;
      padding: 2px 7px; border-radius: 999px; border: 1px solid #10b981;
      background: #064e3b; color: #a7f3d0; white-space: nowrap;
    }
    .crafty-tok-pill.moderate { border-color: #f59e0b; background: #451a03; color: #fde68a; }
    .crafty-tok-pill.heavy { border-color: #f97316; background: #431407; color: #fed7aa; }
    .crafty-tok-pill.danger { border-color: #ef4444; background: #450a0a; color: #fecaca; }

    .crafty-dir-sec {
      background: #121722; border: 1px solid #232d42; border-radius: 7px; padding: 7px;
      display: flex; flex-direction: column; gap: 6px;
    }
    .crafty-dir-sec-hdr {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: #94a3b8;
    }
    .crafty-dir-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .crafty-dir-input, .crafty-dir-select {
      background: #090d14; color: #e6ecf8; border: 1px solid #253046; border-radius: 5px;
      padding: 3px 6px; font-size: 11px; font-family: inherit; box-sizing: border-box;
    }
    .crafty-dir-input:focus, .crafty-dir-select:focus { outline: none; border-color: #38bdf8; }
    .crafty-dir-list { display: flex; flex-direction: column; gap: 5px; max-height: 145px; overflow-y: auto; }
    .crafty-ref-card {
      display: grid; grid-template-columns: 44px 1fr auto; gap: 6px; align-items: center;
      background: #171e2c; border: 1px solid #253046; border-radius: 6px; padding: 4px 6px;
    }
    .crafty-ref-card.disabled { opacity: 0.5; }
    .crafty-ref-thumb {
      width: 44px; height: 34px; border-radius: 4px; object-fit: cover;
      background: #080b10; border: 1px solid #334155; cursor: zoom-in;
      display: flex; align-items: center; justify-content: center; font-size: 14px;
    }
    .crafty-ref-meta { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
    .crafty-ref-sub {
      font-size: 10px; color: #8b9bb8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .crafty-rm-card {
      display: grid; grid-template-columns: auto 1fr 78px auto; gap: 6px; align-items: center;
      background: #171e2c; border: 1px solid #253046; border-radius: 6px; padding: 4px 6px;
    }
    .crafty-rm-card.disabled { opacity: 0.5; }
    .crafty-seg { display: inline-flex; border: 1px solid #253046; border-radius: 6px; overflow: hidden; }
    .crafty-seg button {
      border: 0; border-radius: 0; padding: 3px 8px; font-size: 10px; font-weight: 700;
      background: #0d121c; color: #94a3b8; cursor: pointer;
    }
    .crafty-seg button.active { background: #0284c7; color: #fff; }
    .crafty-dir-empty { font-size: 10px; color: #64748b; padding: 3px 2px; }

    /* Canvas & Scaling compact presets */
    .crafty-scale-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap;
    }
    .crafty-scale-group {
      display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap;
    }
    .crafty-scale-lbl {
      font-size: 10px; font-weight: 700; color: #8b9bb8; text-transform: uppercase; letter-spacing: .04em;
    }
    .crafty-dim-badge {
      font-family: ui-monospace, Consolas, monospace; font-size: 10px; font-weight: 700;
      padding: 2px 6px; border-radius: 5px; background: #090d14; border: 1px solid #253046; color: #38bdf8;
    }

    .crafty-dir-prompt {
      width: 100%; min-height: 160px; flex: 1; resize: vertical; box-sizing: border-box;
      background: #090d14; color: #e6ecf8; border: 1px solid #253046; border-radius: 6px;
      padding: 8px; font-size: 12px; line-height: 1.45; font-family: Inter, system-ui, sans-serif;
    }
    .crafty-dir-prompt:focus { outline: none; border-color: #38bdf8; }
    .crafty-dim-input {
      width: 56px; padding: 2px 5px; font-size: 11px; font-family: ui-monospace, Consolas, monospace;
      text-align: center; background: #090d14; color: #38bdf8; border: 1px solid #253046; border-radius: 5px;
    }
    .crafty-dim-input:focus { outline: none; border-color: #38bdf8; }

    /* Input/ Directory Picker Modal */
    .crafty-picker-modal {
      width: min(760px, 92vw); max-height: 84vh; background: #0d121c; border: 1px solid #253046;
      border-radius: 12px; overflow: hidden; display: flex; flex-direction: column;
      box-shadow: 0 24px 64px rgba(0, 0, 0, 0.72); color: #e6ecf8; font-family: Inter, system-ui, sans-serif;
    }
    .crafty-picker-toolbar {
      display: flex; align-items: center; gap: 8px; padding: 10px 14px;
      background: #121722; border-bottom: 1px solid #253046; flex-wrap: wrap;
    }
    .crafty-picker-grid {
      padding: 12px 14px; overflow-y: auto; flex: 1;
      display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px;
    }
    .crafty-picker-item {
      background: #171e2c; border: 1px solid #253046; border-radius: 8px; padding: 6px;
      cursor: pointer; display: flex; flex-direction: column; gap: 5px; transition: border-color .15s, transform .12s;
    }
    .crafty-picker-item:hover { border-color: #38bdf8; transform: translateY(-1px); }
    .crafty-picker-item.added { border-color: #10b981; background: #0f2422; }
    .crafty-picker-thumb {
      width: 100%; height: 92px; border-radius: 5px; object-fit: cover;
      background: #080b10; border: 1px solid #232d42;
      display: flex; align-items: center; justify-content: center; font-size: 24px; color: #94a3b8;
    }
    .crafty-picker-name {
      font-size: 11px; font-weight: 600; color: #e6ecf8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .crafty-picker-meta {
      display: flex; align-items: center; justify-content: space-between; gap: 4px; font-size: 10px; color: #8b9bb8;
    }
    .crafty-type-badge {
      font-family: ui-monospace, Consolas, monospace; font-size: 9px; font-weight: 700;
      text-transform: uppercase; padding: 1px 5px; border-radius: 4px;
      background: #1e293b; color: #38bdf8; border: 1px solid #334155;
    }

    /* Compact 1-Row-Per-LoRA Stacker UI */
    .crafty-lora-root {
      width: 100%; box-sizing: border-box; background: #0d121c; color: #e6ecf8;
      border: 1px solid #253046; border-radius: 7px; padding: 6px;
      font-family: Inter, system-ui, sans-serif; font-size: 11px;
      display: flex; flex-direction: column; gap: 5px; user-select: none;
    }
    .crafty-lora-row {
      display: grid; grid-template-columns: auto 1fr 112px auto; gap: 5px; align-items: center;
      background: #141b28; border: 1px solid #253046; border-radius: 6px; padding: 3px 5px;
    }
    .crafty-lora-row.off { opacity: 0.52; }
    .crafty-lora-pill {
      border: 1px solid #334155; border-radius: 999px; padding: 2px 7px;
      font-size: 9px; font-weight: 800; letter-spacing: .04em; cursor: pointer;
      min-width: 36px; text-align: center; transition: .12s;
    }
    .crafty-lora-pill.on { background: #065f46; border-color: #10b981; color: #d1fae5; }
    .crafty-lora-pill.off { background: #1e293b; border-color: #475569; color: #94a3b8; }
    .crafty-lora-str {
      display: flex; align-items: center; gap: 4px;
    }
    .crafty-lora-str input[type="range"] {
      width: 58px; margin: 0; accent-color: #38bdf8; cursor: pointer;
    }
    .crafty-lora-str input[type="number"] {
      width: 48px; padding: 2px 4px; font-size: 10px; font-family: ui-monospace, Consolas, monospace;
      text-align: right;
    }
    .crafty-lora-foot {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
    }

    /* Name and links under a saved film */
    .crafty-vid-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
    }
    .crafty-vid-fname {
      font-size: 10px; color: #94a3b8; font-family: ui-monospace, Consolas, monospace;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1; min-width: 0;
    }
    .crafty-vid-link {
      color: #38bdf8; text-decoration: none; font-size: 10px; font-weight: 700;
      padding: 2px 6px; border: 1px solid #253046; border-radius: 5px; background: #171e2c;
      white-space: nowrap;
    }
    .crafty-vid-link:hover { border-color: #38bdf8; }

    /* Compact Collapsible Engine Panel on CraftyH3SamplerEngine */
    .crafty-eng-root {
      width: 100%; height: 100%; box-sizing: border-box; background: #0d121c; color: #e6ecf8;
      border: 1px solid #253046; border-radius: 8px; padding: 5px;
      font-family: Inter, system-ui, sans-serif; font-size: 11px;
      display: flex; flex-direction: column; gap: 4px; user-select: none;
      overflow-y: auto;
    }
    .crafty-eng-root .crafty-dir-sec {
      padding: 5px 6px; gap: 4px;
    }
    .crafty-eng-grid3 {
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 5px;
    }
    .crafty-eng-grid2 {
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 5px;
    }
    .crafty-eng-field {
      display: flex; flex-direction: column; gap: 2px; min-width: 0;
    }
    .crafty-eng-field label {
      font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
      color: #8b9bb8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .crafty-eng-field input, .crafty-eng-field select {
      width: 100%; box-sizing: border-box;
    }
    .crafty-eng-drawer-hdr {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      cursor: pointer; font-size: 10px; font-weight: 700; text-transform: uppercase;
      letter-spacing: .04em; color: #cbd5e1; flex-wrap: nowrap;
    }
    .crafty-eng-drawer-left {
      display: inline-flex; align-items: center; gap: 5px; flex-wrap: nowrap;
      white-space: nowrap; min-width: 0; overflow: hidden; text-overflow: ellipsis;
    }
    .crafty-eng-drawer-right {
      display: inline-flex; align-items: center; gap: 5px; flex-wrap: nowrap; flex-shrink: 0;
    }
    .crafty-eng-badge {
      font-family: ui-monospace, Consolas, monospace; font-size: 9px; font-weight: 600;
      color: #94a3b8; background: #090d14; border: 1px solid #232d42; border-radius: 4px;
      padding: 1px 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      text-transform: none; letter-spacing: 0;
    }
    .crafty-eng-dimmed { opacity: 0.48; }

    /* House-Style Live Preview Stage (CraftyLivePreview) */
    .crafty-prev-root {
      width: 100%; height: 100%; box-sizing: border-box; background: #0d121c; color: #e6ecf8;
      border: 1px solid #253046; border-radius: 8px; padding: 6px;
      font-family: Inter, system-ui, sans-serif; font-size: 11px;
      display: flex; flex-direction: column; gap: 5px; user-select: none; overflow: hidden;
    }
    .crafty-prev-stage {
      flex: 1 1 0; min-height: 90px; background: #05080f; border: 1px solid #1e293b; border-radius: 6px;
      display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative;
      cursor: zoom-in;
    }
    .crafty-prev-stage video, .crafty-prev-stage img {
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block;
    }
    .crafty-prev-placeholder {
      color: #64748b; font-size: 11px; text-align: center; padding: 14px; line-height: 1.45;
    }
    .crafty-prev-telem {
      display: flex; flex-direction: column; gap: 3px; flex: 0 0 auto;
    }
    .crafty-prev-graph {
      width: 100%; height: 34px; display: block; background: #090d14;
      border: 1px solid #1e293b; border-radius: 5px; flex-shrink: 0;
    }
    .crafty-prev-spec-wrap {
      width: 100%; height: 36px; position: relative; background: #090d14;
      border: 1px solid #1e293b; border-radius: 5px; overflow: hidden; flex-shrink: 0;
      display: flex; align-items: center; justify-content: center;
    }
    .crafty-prev-spec-lbl {
      color: #475569; font-size: 9px; font-family: ui-monospace, Consolas, monospace; pointer-events: none;
    }
    .crafty-prev-spec {
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; display: none;
    }
    .crafty-save-root {
      width: 100%; height: 100%; box-sizing: border-box; background: #0d121c; color: #e6ecf8;
      border: 1px solid #253046; border-radius: 8px; padding: 6px;
      font-family: Inter, system-ui, sans-serif; font-size: 11px;
      display: flex; flex-direction: column; gap: 6px; user-select: none; overflow: hidden;
    }
    .crafty-save-stage {
      flex: 1; min-height: 180px; background: #05080f; border: 1px solid #1e293b; border-radius: 6px;
      display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative;
    }
    .crafty-save-stage video, .crafty-save-stage img {
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block;
    }
  `;
  document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Showrunner page: sidebar frame & full-screen window
// ---------------------------------------------------------------------------
/** The Showrunner page in a frame. A plain bar stands in for the page's own header until the page says it is
    ready, so a page that cannot load never leaves you without a way to close it. */
function studioFrame(place, sceneId) {
  ensureStyles();
  const box = document.createElement("div");
  box.className = "crafty-sr-studio";

  const frame = document.createElement("iframe");
  frame.className = "crafty-sr-iframe";
  frame.title = "Crafty Showrunner";
  frame.src = apiUrl(`/ui?in=${place}${sceneId ? `&scene=${encodeURIComponent(sceneId)}` : ""}`);

  const wait = document.createElement("div");
  wait.className = "crafty-sr-wait";
  wait.innerHTML = `<i class="crafty-sr-mark"></i><span>Opening Showrunner…</span>`;
  if (place === "window") {
    const closeBtn = document.createElement("button");
    closeBtn.className = "crafty-sr-btn";
    closeBtn.textContent = "Close";
    closeBtn.onclick = () => box.closest("dialog").close();
    wait.appendChild(closeBtn);
  }

  box.append(frame, wait);
  return box;
}

/** What the Showrunner page asks of the window around it. */
function onStudioMessage({ data, origin, source }) {
  if (origin !== window.location.origin || !data || !data.crafty) return;
  const frame = [...document.querySelectorAll(".crafty-sr-iframe")].find((f) => f.contentWindow === source);
  if (!frame) return;
  if (data.crafty === "ready") frame.parentElement.classList.add("ready");
  if (data.crafty === "fullscreen") openFullScreenStudio(data.scene);
  if (data.crafty === "close") frame.closest("dialog")?.close();
}

function openFullScreenStudio(sceneId = null) {
  document.querySelector(".crafty-sr-window")?.close();
  const studio = studioFrame("window", sceneId);
  const dialog = document.createElement("dialog");
  dialog.className = "crafty-sr-window";
  dialog.setAttribute("aria-label", "Crafty Showrunner");
  dialog.append(studio);
  dialog.onclose = () => dialog.remove();
  dialog.onclick = (e) => {
    if (e.target === dialog) dialog.close();  // a click beside the window
  };
  document.body.appendChild(dialog);
  dialog.showModal();
  studio.querySelector("iframe").focus();  // so keys go to the page, not to the graph behind it
}

function openMediaLightbox(url, mediaType, caption) {
  ensureStyles();
  const overlay = document.createElement("div");
  overlay.className = "crafty-sr-lightbox";

  let mediaEl;
  if (mediaType === "video") {
    mediaEl = document.createElement("video");
    mediaEl.src = url;
    mediaEl.controls = true;
    mediaEl.autoplay = true;
    mediaEl.loop = true;
  } else if (mediaType === "audio") {
    mediaEl = document.createElement("audio");
    mediaEl.src = url;
    mediaEl.controls = true;
    mediaEl.autoplay = true;
  } else {
    mediaEl = document.createElement("img");
    mediaEl.src = url;
  }

  const bar = document.createElement("div");
  bar.className = "crafty-sr-lightbox-bar";
  const capSpan = document.createElement("span");
  capSpan.textContent = caption || "";
  const closeBtn = document.createElement("button");
  closeBtn.className = "crafty-sr-btn";
  closeBtn.textContent = "Close (Esc)";

  const close = () => {
    window.removeEventListener("keydown", onKey);
    overlay.remove();
  };
  const onKey = (e) => {
    if (e.key === "Escape") close();
  };
  closeBtn.onclick = close;
  overlay.onclick = (e) => {
    if (e.target === overlay) close();
  };
  window.addEventListener("keydown", onKey);

  bar.append(capSpan, closeBtn);
  overlay.append(mediaEl, bar);
  document.body.appendChild(overlay);
}

function formatSizeKb(kb) {
  const n = Number(kb || 0);
  if (!Number.isFinite(n) || n <= 0) return "";
  return n >= 1024 ? `${(n / 1024).toFixed(1)} MB` : `${Math.round(n)} KB`;
}

function openInputFilePicker({ existingPaths = new Set(), onPick }) {
  ensureStyles();
  const backdrop = document.createElement("div");
  backdrop.className = "crafty-sr-modal-backdrop";

  const modal = document.createElement("div");
  modal.className = "crafty-picker-modal";

  const bar = document.createElement("div");
  bar.className = "crafty-sr-modal-bar";
  bar.innerHTML = `<span>📂 Pick from ComfyUI input/</span>`;

  const barRight = document.createElement("div");
  barRight.style.cssText = "display:flex; align-items:center; gap:6px;";

  const refreshBtn = document.createElement("button");
  refreshBtn.type = "button";
  refreshBtn.className = "crafty-sr-btn";
  refreshBtn.textContent = "↻ Refresh";

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "crafty-sr-btn danger";
  closeBtn.textContent = "✕ Close (Esc)";

  barRight.append(refreshBtn, closeBtn);
  bar.appendChild(barRight);

  const toolbar = document.createElement("div");
  toolbar.className = "crafty-picker-toolbar";

  const searchInput = document.createElement("input");
  searchInput.type = "text";
  searchInput.className = "crafty-dir-input";
  searchInput.placeholder = "Filter files in input/ by name...";
  searchInput.style.flex = "1";

  const typeSeg = document.createElement("div");
  typeSeg.className = "crafty-seg";
  let activeType = "all";
  const typeBtns = {};
  for (const [val, lbl] of [["all", "All"], ["image", "Images"], ["video", "Video"], ["audio", "Audio"]]) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = lbl;
    b.className = val === "all" ? "active" : "";
    b.onclick = () => {
      activeType = val;
      for (const [k, btn] of Object.entries(typeBtns)) btn.classList.toggle("active", k === val);
      renderGrid();
    };
    typeBtns[val] = b;
    typeSeg.appendChild(b);
  }

  const statusLbl = document.createElement("span");
  statusLbl.style.cssText = "font-size:11px; color:#8b9bb8;";
  statusLbl.textContent = "Loading...";

  toolbar.append(searchInput, typeSeg, statusLbl);

  const grid = document.createElement("div");
  grid.className = "crafty-picker-grid";

  let allFiles = [];

  const close = () => {
    window.removeEventListener("keydown", onKey);
    backdrop.remove();
  };
  const onKey = (e) => {
    if (e.key === "Escape") close();
  };
  closeBtn.onclick = close;
  backdrop.onclick = (e) => {
    if (e.target === backdrop) close();
  };
  window.addEventListener("keydown", onKey);

  function renderGrid() {
    const q = searchInput.value.trim().toLowerCase();
    const filtered = allFiles.filter((f) => {
      if (activeType !== "all" && f.type !== activeType) return false;
      if (q && !String(f.filename || "").toLowerCase().includes(q)) return false;
      return true;
    });
    statusLbl.textContent = `${filtered.length} / ${allFiles.length} files`;
    grid.innerHTML = "";
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "crafty-dir-empty";
      empty.style.gridColumn = "1 / -1";
      empty.textContent = allFiles.length ? "No matching files." : "No image/video/audio files found in ComfyUI input/.";
      grid.appendChild(empty);
      return;
    }
    for (const f of filtered) {
      const isAdded = existingPaths.has(f.abs_path) || existingPaths.has(f.filename);
      const card = document.createElement("div");
      card.className = `crafty-picker-item${isAdded ? " added" : ""}`;
      card.title = `${f.filename}${f.size_kb ? ` (${formatSizeKb(f.size_kb)})` : ""}`;

      const url = refMediaUrl(f);
      let thumb;
      if (f.type === "image" && url) {
        thumb = document.createElement("img");
        thumb.className = "crafty-picker-thumb";
        thumb.loading = "lazy";
        thumb.src = url;
      } else if (f.type === "video") {
        thumb = document.createElement("div");
        thumb.className = "crafty-picker-thumb";
        thumb.textContent = "🎞️";
      } else if (f.type === "audio") {
        thumb = document.createElement("div");
        thumb.className = "crafty-picker-thumb";
        thumb.textContent = "🔊";
      } else {
        thumb = document.createElement("div");
        thumb.className = "crafty-picker-thumb";
        thumb.textContent = "📄";
      }

      const nameEl = document.createElement("div");
      nameEl.className = "crafty-picker-name";
      nameEl.textContent = f.filename;

      const meta = document.createElement("div");
      meta.className = "crafty-picker-meta";
      const badge = document.createElement("span");
      badge.className = "crafty-type-badge";
      badge.textContent = isAdded ? "✓ Added" : (f.type || "file");
      const sizeEl = document.createElement("span");
      sizeEl.textContent = formatSizeKb(f.size_kb);
      meta.append(badge, sizeEl);

      card.append(thumb, nameEl, meta);

      card.onclick = async () => {
        if (card.dataset.loading === "1") return;
        card.dataset.loading = "1";
        badge.textContent = "Probing...";
        try {
          const probed = await fetchJson("/probe-input", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: f.filename }),
          });
          if (typeof onPick === "function") onPick(probed);
          existingPaths.add(probed.abs_path || f.abs_path);
          existingPaths.add(probed.filename || f.filename);
          card.classList.add("added");
          badge.textContent = "✓ Added";
        } catch (err) {
          badge.textContent = "Error";
          sayError("That file could not be read", err);
        } finally {
          card.dataset.loading = "0";
        }
      };

      grid.appendChild(card);
    }
  }

  async function loadFiles() {
    statusLbl.textContent = "Scanning input/...";
    grid.innerHTML = "";
    try {
      const data = await fetchJson("/input-files");
      allFiles = Array.isArray(data.files) ? data.files : [];
      renderGrid();
    } catch (err) {
      statusLbl.textContent = "Scan failed";
      const empty = document.createElement("div");
      empty.className = "crafty-dir-empty";
      empty.style.gridColumn = "1 / -1";
      empty.textContent = `Could not list input/: ${err.message}`;
      grid.appendChild(empty);
    }
  }

  searchInput.oninput = renderGrid;
  refreshBtn.onclick = loadFiles;

  modal.append(bar, toolbar, grid);
  backdrop.appendChild(modal);
  document.body.appendChild(backdrop);
  searchInput.focus();
  loadFiles();
}

// ---------------------------------------------------------------------------
// Sidebar Tab Registration (+ Safe Fallback Floating Button)
// ---------------------------------------------------------------------------
function registerStudioSidebarTab() {
  ensureStyles();
  const extMgr = app && app.extensionManager;
  if (extMgr && typeof extMgr.registerSidebarTab === "function") {
    try {
      extMgr.registerSidebarTab({
        id: "crafty.showrunner",
        icon: "crafty-sr-mark",
        title: "Show\u00ADrunner",  // a soft hyphen, because ComfyUI breaks this label over two lines
        tooltip: "Crafty Showrunner",
        type: "custom",
        render(el) {
          el.style.height = "100%";
          el.replaceChildren(studioFrame("sidebar"));
        },
      });
      return;
    } catch (err) {
      console.warn("[CraftyShowrunner] registerSidebarTab failed, using floating fallback:", err);
    }
  }

  // Fallback floating button for older ComfyUI builds without registerSidebarTab
  if (!document.getElementById("crafty-sr-fab")) {
    const fab = document.createElement("button");
    fab.id = "crafty-sr-fab";
    fab.className = "crafty-sr-fab";
    fab.innerHTML = `<i class="crafty-sr-mark"></i>Showrunner`;
    fab.title = "Open Crafty Showrunner";
    fab.onclick = () => openFullScreenStudio();
    document.body.appendChild(fab);
  }
}

// ---------------------------------------------------------------------------
// Interactive Canvas Node UI on CraftyShowrunnerDirector
// ---------------------------------------------------------------------------
function hideDirectorUnderlyingWidget(widget) {
  if (!widget || widget._craftyHidden) return;
  widget._craftyHidden = true;
  widget.type = "hidden";
  widget.hidden = true;
  widget.options = { ...(widget.options || {}), hidden: true };
  widget.serialize = true;
  widget.computedHeight = 0;
  widget.computeSize = () => [0, 0];
  widget.draw = () => {};
  if (widget.inputEl) {
    widget.inputEl.style.display = "none";
  }
}

function defaultDirectorState() {
  return {
    cast_items: [],
    refmods: [],
    continuity: {
      session_id: "default",
      operation: "new",
      source_clip_id: "",
      overlap_frames: 22,
      save_checkpoint: true,
    },
  };
}

const waiting = new Map();  // node -> what to do when a run has ended

/** For every run of this page, also while another workflow tab is open. ComfyUI only tells the nodes of the open tab. */
function whenRunEnds(node, then) {
  waiting.set(node, then);
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    waiting.delete(node);
    onRemoved?.apply(this, arguments);
  };
}
api?.addEventListener?.("executing", ({ detail }) => { if (!detail) for (const then of waiting.values()) then(); });

/** What you type in a panel stays there, or Delete would remove the node. Shortcuts go on to ComfyUI, which leaves
    copy, paste and undo to the text box itself. Ctrl+Enter queues, so a number you are still typing is taken over first. */
function keepKeys(root) {
  root.addEventListener("keydown", (e) => {
    if (!e.ctrlKey && !e.metaKey) return e.stopPropagation();
    if (e.key !== "Enter") return;
    e.target.blur();
    e.target.focus({ preventScroll: true });
  });
}

/** The number in a box, and 0 is one too. Without a number it is `fallback`.
    The node may take another one than you typed, so a panel draws itself again after every change. */
function typed(box, fallback) {
  const n = parseFloat(box.value);
  return Number.isFinite(n) ? n : fallback;
}

/** Say what went wrong without a blocking alert box. Frontends from before the toast still get the box. */
function sayError(summary, err) {
  const toast = app.extensionManager?.toast;
  if (toast) toast.add({ severity: "error", summary, detail: err.message, life: 10000 });
  else alert(`${summary}. ${err.message}`);
}

/** The tag a prompt uses for each reference. H3 counts pictures, videos and sounds from 1 and skips what is switched
    off. What is inside a RefMod counts on after the cast: each of its photos is a picture of its own. */
function refTags(cast, refmods) {
  const last = { Picture: 0, Video: 0, Audio: 0 };
  const tag = (word, many) => {
    const first = last[word] + 1;
    last[word] += many;
    return `<${word} ${first}${many > 1 ? `-${last[word]}` : ""}>`;
  };
  return {
    cast: cast.map(({ type, enabled }) => (enabled === false ? "" : tag({ video: "Video", audio: "Audio" }[type] || "Picture", 1))),
    refmods: refmods.map(({ inside, enabled }) => (enabled === false || !inside ? "" : [["picture", "Picture"], ["video", "Video"], ["audio", "Audio"]]
      .filter(([kind]) => inside[kind]).map(([kind, word]) => tag(word, inside[kind])).join(" and "))),
  };
}

function parseDirectorState(raw) {
  const base = defaultDirectorState();
  if (!raw || typeof raw !== "string") return base;
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return base;
    const cast = Array.isArray(parsed.cast_items)
      ? parsed.cast_items
      : Array.isArray(parsed.refs)
        ? parsed.refs
        : [];
    const refmods = Array.isArray(parsed.refmods) ? parsed.refmods : [];
    const cont = parsed.continuity && typeof parsed.continuity === "object" ? parsed.continuity : {};
    return {
      // Notes and size limits stay as they are. A row without them must not say "no notes": the ones written in
      // Showrunner would be wiped the next time the node is opened there.
      cast_items: cast.map((ci) => ({
        ...ci,
        type: ci.type || "image",
        filename: ci.filename || "",
        abs_path: ci.abs_path || "",
        label: ci.label || ci.filename || "",
        width: ci.width || 0,
        height: ci.height || 0,
        h3_tokens: ci.h3_tokens || 0,
        enabled: ci.enabled !== false,
      })),
      refmods: refmods.map((rm, idx) => ({
        ...rm,
        slot: rm.slot || idx + 1,
        name: rm.name || "",
        label: rm.label || rm.name || "",
        strength: Number.isFinite(Number(rm.strength)) ? Math.min(1, Math.max(0, Number(rm.strength))) : 1.0,
        enabled: rm.enabled !== false,
      })),
      continuity: {
        session_id: String(cont.session_id || cont.session || "default"),
        operation: String(cont.operation || "new").toLowerCase() === "continue" ? "continue" : "new",
        source_clip_id: String(cont.source_clip_id || cont.source_id || ""),
        overlap_frames: [5, 22, 39, 56, 73].includes(Number(cont.overlap_frames)) ? Number(cont.overlap_frames) : 22,
        save_checkpoint: cont.save_checkpoint !== false,
      },
    };
  } catch {
    return base;
  }
}

/** A saved take in a list: when it was made, its length and its size. */
function clipInWords(clip) {
  const made = new Date(clip.created_at * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return [made, clip.frame_count && `${(clip.frame_count / (clip.fps || 24)).toFixed(1)} s`, clip.width && `${clip.width}x${clip.height}`].filter(Boolean).join(" · ");
}

function attachDirectorPanel(node) {
  ensureStyles();
  const stateWidget = (node.widgets || []).find((w) => w.name === "state_json");
  if (!stateWidget) return;
  const HIDDEN_DIR_WIDGETS = [
    "model_adapter", "mode", "width", "height", "duration", "fps", "ref_image_size", "prompt", "state_json",
  ];
  function hideAllDirectorWidgets() {
    for (const wn of HIDDEN_DIR_WIDGETS) {
      hideDirectorUnderlyingWidget((node.widgets || []).find((w) => w.name === wn));
    }
  }
  hideAllDirectorWidgets();

  let state = parseDirectorState(stateWidget.value);
  let shownRefmodTags = ""; // to draw the RefMod list again when their picture numbers change
  let availableRefmods = [];
  let availableClips = [];
  let tokenTimer = null;

  const root = document.createElement("div");
  root.className = "crafty-dir-root";

  keepKeys(root);
  root.addEventListener("wheel", (e) => {
    if (root.scrollHeight > root.clientHeight) e.stopPropagation();
  }, { passive: true });

  // ── Header Bar ──────────────────────────────────────────────────────────
  const hdr = document.createElement("div");
  hdr.className = "crafty-dir-hdr";

  const titleEl = document.createElement("div");
  titleEl.className = "crafty-dir-title";
  titleEl.textContent = "🎬 Crafty Showrunner Director";

  const hdrRight = document.createElement("div");
  hdrRight.className = "crafty-dir-row";

  const tokPill = document.createElement("span");
  tokPill.className = "crafty-tok-pill";
  tokPill.textContent = "H3: calculating...";
  tokPill.title = "Live MiniMax H3 token budget estimate";

  const presetFileInput = document.createElement("input");
  presetFileInput.type = "file";
  presetFileInput.accept = ".json,application/json";
  presetFileInput.style.display = "none";

  const exportPresetBtn = document.createElement("button");
  exportPresetBtn.type = "button";
  exportPresetBtn.className = "crafty-sr-btn";
  exportPresetBtn.textContent = "💾";
  exportPresetBtn.title = "Export this Director node's prompt, cast refs, RefMods, canvas size & continuity as a reusable .json preset";
  exportPresetBtn.onclick = (e) => {
    e.stopPropagation();
    const cleanCast = state.cast_items.map(({ _eff_w, _eff_h, _eff_tok, ...rest }) => rest);
    const preset = {
      version: 1,
      model_adapter: String(getNodeWidgetVal("model_adapter", "minimax_h3")),
      mode: String(getNodeWidgetVal("mode", "REF2VA")),
      width: Number(getNodeWidgetVal("width", 1376)) || 1376,
      height: Number(getNodeWidgetVal("height", 768)) || 768,
      duration: Number(getNodeWidgetVal("duration", 6.0)) || 6.0,
      fps: Number(getNodeWidgetVal("fps", 24.0)) || 24.0,
      ref_image_size: String(getNodeWidgetVal("ref_image_size", "match")),
      prompt: String(getNodeWidgetVal("prompt", "")),
      cast_items: cleanCast,
      refmods: state.refmods,
      continuity: state.continuity,
    };
    const blob = new Blob([JSON.stringify(preset, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    const sid = String(state.continuity?.session_id || "director").replace(/[^a-zA-Z0-9_-]+/g, "_");
    a.download = `crafty_director_${sid}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  };

  const importPresetBtn = document.createElement("button");
  importPresetBtn.type = "button";
  importPresetBtn.className = "crafty-sr-btn";
  importPresetBtn.textContent = "📂";
  importPresetBtn.title = "Import a saved Director .json preset (restores prompt, cast refs, RefMods, canvas dims & continuity)";
  importPresetBtn.onclick = (e) => {
    e.stopPropagation();
    presetFileInput.click();
  };
  presetFileInput.onchange = async () => {
    const f = presetFileInput.files && presetFileInput.files[0];
    presetFileInput.value = "";
    if (!f) return;
    try {
      const obj = JSON.parse(await f.text());
      if (obj.model_adapter) setNodeWidgetVal("model_adapter", String(obj.model_adapter));
      if (obj.mode) setNodeWidgetVal("mode", String(obj.mode));
      if (obj.width) setNodeWidgetVal("width", snap32(obj.width));
      if (obj.height) setNodeWidgetVal("height", snap32(obj.height));
      if (obj.duration) setNodeWidgetVal("duration", Number(obj.duration));
      if (obj.fps) setNodeWidgetVal("fps", Number(obj.fps));
      if (obj.ref_image_size) setNodeWidgetVal("ref_image_size", String(obj.ref_image_size));
      if (typeof obj.prompt === "string") setNodeWidgetVal("prompt", obj.prompt);
      state = parseDirectorState(JSON.stringify({
        cast_items: Array.isArray(obj.cast_items) ? obj.cast_items : state.cast_items,
        refmods: Array.isArray(obj.refmods) ? obj.refmods : state.refmods,
        continuity: obj.continuity || state.continuity,
      }));
      syncStateToWidget();
      renderAll();
      loadContinuityClips();
    } catch (err) {
      sayError("That preset could not be loaded", err);
    }
  };

  const openStudioBtn = document.createElement("button");
  openStudioBtn.type = "button";
  openStudioBtn.className = "crafty-sr-btn primary";
  openStudioBtn.textContent = "Open Full Studio ↗";
  openStudioBtn.title = "Open the Studio with the scene you worked on last";
  openStudioBtn.onclick = async (e) => {
    e.stopPropagation();
    try {
      // Only the very first time there is nothing to reopen. Then the Studio starts with what is on this node.
      const { scenes } = await fetchJson("/scenes");
      if (scenes?.length) openFullScreenStudio();
      else await syncFromCanvas();
    } catch (err) {
      sayError("Showrunner could not be opened", err);
    }
  };

  const syncBtn = document.createElement("button");
  syncBtn.type = "button";
  syncBtn.className = "crafty-sr-btn";
  syncBtn.textContent = "Sync from Canvas";
  syncBtn.title = "Copy this node's prompt, cast, RefMods, size and length into the scene “Canvas Director Sync” and open that";
  syncBtn.onclick = (e) => {
    e.stopPropagation();
    syncFromCanvas();
  };

  const syncFromCanvas = async () => {
    try {
      const cleanCast = state.cast_items.map(({ _eff_w, _eff_h, _eff_tok, ...rest }) => rest);
      // Also capture live CraftyH3SamplerEngine settings (Hi-Res Regen, target, steps, etc.) from canvas
      let engineOverrides = null;
      try {
        const gNodes = app && app.graph && (app.graph._nodes || app.graph.nodes);
        const eng = Array.isArray(gNodes)
          ? gNodes.find((n) => n && (n.type === "CraftyH3SamplerEngine" || n.comfyClass === "CraftyH3SamplerEngine"))
          : null;
        if (eng && Array.isArray(eng.widgets)) {
          const getEW = (k) => {
            const w = eng.widgets.find((x) => x && x.name === k);
            return w ? w.value : undefined;
          };
          engineOverrides = {};
          for (const k of [
            "enable_hires_regen", "regen_target", "regen_clean_finish", "regen_refiner_lora",
            "regen_lora_strength", "regen_refine_start", "regen_refine_strength",
            "steps", "sampler_name", "scheduler", "denoise", "video_shift", "audio_shift",
            "spark_mode", "spark_keep_percent", "spark_start_percent",
            "pure_clean_finish", "pure_finish_steps",
            "attention_backend", "headgroup_tuning", "head_groups", "block_input",
            "chunk_feed_forward", "chunk_tokens", "final_layer",
            "context_windows", "context_length", "context_overlap", "evict_te_from_ram", "regen_pieces", "small_first_steps",
          ]) {
            const v = getEW(k);
            if (v !== undefined) engineOverrides[k] = v;
          }
        }
      } catch {}
      const res = await fetchJson("/sync-canvas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.continuity?.session_id || "default",
          prompt: String(getNodeWidgetVal("prompt", "")),
          width: Number(getNodeWidgetVal("width", 1376)) || 1376,
          height: Number(getNodeWidgetVal("height", 768)) || 768,
          duration: Number(getNodeWidgetVal("duration", 6.0)) || 6.0,
          overlap_frames: Number(state.continuity?.overlap_frames || 22),
          cast_items: cleanCast,
          refmods: state.refmods,
          engine_overrides: engineOverrides,
        }),
      });
      openFullScreenStudio(res.scene_id);
    } catch (err) {
      sayError("This node could not be opened in Showrunner", err);
    }
  };

  hdrRight.append(tokPill, exportPresetBtn, importPresetBtn, presetFileInput, syncBtn, openStudioBtn);
  hdr.append(titleEl, hdrRight);

  // ── Core Settings Bar (Adapter · Mode · Duration · FPS) ─────────────────
  const coreSec = document.createElement("div");
  coreSec.className = "crafty-dir-sec";

  const coreRow = document.createElement("div");
  coreRow.className = "crafty-scale-bar";

  const adapterGroup = document.createElement("div");
  adapterGroup.className = "crafty-scale-group";
  const adapterLbl = document.createElement("span");
  adapterLbl.className = "crafty-scale-lbl";
  adapterLbl.textContent = "Adapter";
  const adapterSelect = document.createElement("select");
  adapterSelect.className = "crafty-dir-select";
  adapterSelect.title = "Target video model adapter. Keep MiniMax H3 for native H3 workflows; switch to Generic I2V for other video models.";
  adapterSelect.innerHTML = `<option value="minimax_h3">MiniMax H3</option><option value="generic_i2v">Generic I2V</option>`;
  adapterGroup.append(adapterLbl, adapterSelect);

  const modeGroup = document.createElement("div");
  modeGroup.className = "crafty-scale-group";
  const modeLbl = document.createElement("span");
  modeLbl.className = "crafty-scale-lbl";
  modeLbl.textContent = "Mode";
  const modeSeg = document.createElement("div");
  modeSeg.className = "crafty-seg";
  const modeTips = {
    T2VA: "Text-to-Video+Audio (automatically upgrades to REF2VA if Cast Refs or RefMods are attached).",
    REF2VA: "Reference-to-Video+Audio using your attached Cast images, videos, and RefMods.",
    FL2VA: "First/Last Frame anchored video generation.",
  };
  const modeBtns = {};
  for (const m of ["T2VA", "REF2VA", "FL2VA"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = m;
    b.title = modeTips[m];
    modeBtns[m] = b;
    modeSeg.appendChild(b);
  }
  modeGroup.append(modeLbl, modeSeg);

  const durGroup = document.createElement("div");
  durGroup.className = "crafty-scale-group";
  const durLbl = document.createElement("span");
  durLbl.className = "crafty-scale-lbl";
  durLbl.textContent = "Dur";
  const durInput = document.createElement("input");
  durInput.type = "number";
  durInput.className = "crafty-dim-input";
  durInput.style.width = "48px";
  durInput.min = "0.5";
  durInput.max = "60";
  durInput.step = "0.5";
  durInput.value = "6.0";
  durInput.title = "Clip duration in seconds (auto-snaps to H3's 17k + 5 frame grid). 5–8s is the speed/coherence sweet spot.";
  const durUnit = document.createElement("span");
  durUnit.className = "crafty-scale-lbl";
  durUnit.textContent = "s";
  durGroup.append(durLbl, durInput, durUnit);

  const fpsGroup = document.createElement("div");
  fpsGroup.className = "crafty-scale-group";
  const fpsLbl = document.createElement("span");
  fpsLbl.className = "crafty-scale-lbl";
  fpsLbl.textContent = "FPS";
  const fpsInput = document.createElement("input");
  fpsInput.type = "number";
  fpsInput.className = "crafty-dim-input";
  fpsInput.style.width = "48px";
  fpsInput.min = "1";
  fpsInput.max = "120";
  fpsInput.step = "0.5";
  fpsInput.value = "24";
  fpsInput.title = "Frame rate (MiniMax H3 is trained natively at 24 FPS for best motion & lip-sync). Syncs directly into Save Video.";
  fpsGroup.append(fpsLbl, fpsInput);

  coreRow.append(adapterGroup, modeGroup, durGroup, fpsGroup);
  coreSec.appendChild(coreRow);

  // ── Canvas & Scaling Presets Section ────────────────────────────────────
  const snap32 = (v) => Math.max(32, Math.round(Number(v) / 32) * 32);
  const ASPECT_RATIOS = {
    "16:9": [16, 9],
    "9:16": [9, 16],
    "4:3": [4, 3],
    "3:4": [3, 4],
    "1:1": [1, 1],
  };
  const SHORT_EDGES = [544, 768, 1024];

  const scaleSec = document.createElement("div");
  scaleSec.className = "crafty-dir-sec";

  const scaleHdr = document.createElement("div");
  scaleHdr.className = "crafty-dir-sec-hdr";
  const scaleTitle = document.createElement("span");
  scaleTitle.textContent = "📐 Canvas & Scaling (32× Snap)";

  const dimInputsWrap = document.createElement("div");
  dimInputsWrap.className = "crafty-scale-group";
  const widthInput = document.createElement("input");
  widthInput.type = "number";
  widthInput.className = "crafty-dim-input";
  widthInput.step = "32";
  widthInput.min = "64";
  widthInput.max = "4096";
  widthInput.title = "Canvas Width (auto-snaps to 32×)";
  const dimX = document.createElement("span");
  dimX.className = "crafty-scale-lbl";
  dimX.textContent = "×";
  const heightInput = document.createElement("input");
  heightInput.type = "number";
  heightInput.className = "crafty-dim-input";
  heightInput.step = "32";
  heightInput.min = "64";
  heightInput.max = "4096";
  heightInput.title = "Canvas Height (auto-snaps to 32×)";
  dimInputsWrap.append(widthInput, dimX, heightInput);
  scaleHdr.append(scaleTitle, dimInputsWrap);

  const scaleRow1 = document.createElement("div");
  scaleRow1.className = "crafty-scale-bar";

  const aspectGroup = document.createElement("div");
  aspectGroup.className = "crafty-scale-group";
  const aspectLbl = document.createElement("span");
  aspectLbl.className = "crafty-scale-lbl";
  aspectLbl.textContent = "Aspect";
  const aspectSeg = document.createElement("div");
  aspectSeg.className = "crafty-seg";
  const aspectBtns = {};
  for (const key of ["16:9", "9:16", "4:3", "3:4", "1:1", "Custom"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = key;
    b.title = key === "Custom"
      ? "Type any custom Width x Height above (auto-snaps to 32px multiples)."
      : `Set ${key} aspect ratio at the selected Short Edge (auto-snapped to exact 32px multiples).`;
    aspectBtns[key] = b;
    aspectSeg.appendChild(b);
  }
  aspectGroup.append(aspectLbl, aspectSeg);
  scaleRow1.appendChild(aspectGroup);

  const scaleRow2 = document.createElement("div");
  scaleRow2.className = "crafty-scale-bar";

  const edgeGroup = document.createElement("div");
  edgeGroup.className = "crafty-scale-group";
  const edgeLbl = document.createElement("span");
  edgeLbl.className = "crafty-scale-lbl";
  edgeLbl.textContent = "Short Edge";
  const edgeSeg = document.createElement("div");
  edgeSeg.className = "crafty-seg";
  const edgeBtns = {};
  const edgeTips = {
    544: "Fast draft resolution (544px short edge). Ultra-quick previews & prompt testing.",
    768: "Golden sweet spot (768px short edge = 1376x768 on 16:9). Crisp quality & fast attention.",
    1024: "High-res native canvas (1024px short edge). Heavier token cost, so pair it with Spark-Attn.",
  };
  for (const se of SHORT_EDGES) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${se}px`;
    b.title = edgeTips[se] || `${se}px short edge`;
    edgeBtns[se] = b;
    edgeSeg.appendChild(b);
  }
  edgeGroup.append(edgeLbl, edgeSeg);

  const refScaleGroup = document.createElement("div");
  refScaleGroup.className = "crafty-scale-group";
  const refScaleLbl = document.createElement("span");
  refScaleLbl.className = "crafty-scale-lbl";
  refScaleLbl.textContent = "Ref Scaling";
  const refScaleSeg = document.createElement("div");
  refScaleSeg.className = "crafty-seg";
  const btnRefMatch = document.createElement("button");
  btnRefMatch.type = "button";
  btnRefMatch.textContent = "Match Canvas";
  btnRefMatch.title = "Scale reference images to match canvas (ref_image_size = match)";
  const btnRefMax = document.createElement("button");
  btnRefMax.type = "button";
  btnRefMax.textContent = "Max 2048px";
  btnRefMax.title = "Keep reference images up to 2048px (ref_image_size = max)";
  refScaleSeg.append(btnRefMatch, btnRefMax);
  refScaleGroup.append(refScaleLbl, refScaleSeg);

  scaleRow2.append(edgeGroup, refScaleGroup);
  scaleSec.append(scaleHdr, scaleRow1, scaleRow2);

  // ── Cast & Refs Section ─────────────────────────────────────────────────
  const castSec = document.createElement("div");
  castSec.className = "crafty-dir-sec";

  const castHdr = document.createElement("div");
  castHdr.className = "crafty-dir-sec-hdr";
  const castTitle = document.createElement("span");
  castTitle.textContent = "🎭 Cast & Visual Refs";

  const castActions = document.createElement("div");
  castActions.className = "crafty-dir-row";

  const localFileInput = document.createElement("input");
  localFileInput.type = "file";
  localFileInput.accept = "image/*,video/*,audio/*";
  localFileInput.multiple = true;
  localFileInput.style.display = "none";

  const addFileBtn = document.createElement("button");
  addFileBtn.type = "button";
  addFileBtn.className = "crafty-sr-btn primary";
  addFileBtn.textContent = "+ Add Local File";
  addFileBtn.title = "Add local image, video, or audio file (stays 100% local at full original resolution, shrink non-destructively per-ref below)";
  addFileBtn.onclick = (e) => {
    e.stopPropagation();
    localFileInput.click();
  };

  const pickInputBtn = document.createElement("button");
  pickInputBtn.type = "button";
  pickInputBtn.className = "crafty-sr-btn";
  pickInputBtn.textContent = "📂 Pick from input/";
  pickInputBtn.title = "Pick an existing file directly from ComfyUI input/ with zero duplication";

  castActions.append(addFileBtn, pickInputBtn, localFileInput);
  castHdr.append(castTitle, castActions);

  const castList = document.createElement("div");
  castList.className = "crafty-dir-list";
  castSec.append(castHdr, castList);

  // ── RefMods Section ─────────────────────────────────────────────────────
  const rmSec = document.createElement("div");
  rmSec.className = "crafty-dir-sec";

  const rmHdr = document.createElement("div");
  rmHdr.className = "crafty-dir-sec-hdr";
  rmHdr.innerHTML = `<span>🧩 RefMods (live header token check)</span>`;

  const rmRefreshBtn = document.createElement("button");
  rmRefreshBtn.type = "button";
  rmRefreshBtn.className = "crafty-sr-btn";
  rmRefreshBtn.textContent = "↻";
  rmRefreshBtn.title = "Refresh RefMod list";
  rmHdr.appendChild(rmRefreshBtn);

  const rmPickRow = document.createElement("div");
  rmPickRow.className = "crafty-dir-row";

  const rmSelect = document.createElement("select");
  rmSelect.className = "crafty-dir-select";
  rmSelect.style.flex = "1";
  rmSelect.innerHTML = `<option value="">-- select RefMod --</option>`;

  const rmAddBtn = document.createElement("button");
  rmAddBtn.type = "button";
  rmAddBtn.className = "crafty-sr-btn";
  rmAddBtn.textContent = "+ Add RefMod";

  rmPickRow.append(rmSelect, rmAddBtn);

  const rmList = document.createElement("div");
  rmList.className = "crafty-dir-list";
  rmSec.append(rmHdr, rmPickRow, rmList);

  // ── Continuity Bar ──────────────────────────────────────────────────────
  const contSec = document.createElement("div");
  contSec.className = "crafty-dir-sec";

  const contHdr = document.createElement("div");
  contHdr.className = "crafty-dir-sec-hdr";
  contHdr.innerHTML = `<span>🔗 Continuity Vault</span>`;

  const contHdrActions = document.createElement("div");
  contHdrActions.className = "crafty-dir-row";

  const saveTakeBtn = document.createElement("button");
  saveTakeBtn.type = "button";
  saveTakeBtn.className = "crafty-lora-pill on";
  saveTakeBtn.textContent = "Save Take: ON";
  saveTakeBtn.title = "Save this take's AV latent checkpoint into the Continuity Vault so your next take can seamlessly Continue from it.";

  const contRefreshBtn = document.createElement("button");
  contRefreshBtn.type = "button";
  contRefreshBtn.className = "crafty-sr-btn";
  contRefreshBtn.textContent = "↻ Clips";
  contRefreshBtn.title = "Reload saved checkpoints for this Continuity session";
  contHdrActions.append(saveTakeBtn, contRefreshBtn);
  contHdr.appendChild(contHdrActions);

  const contRow1 = document.createElement("div");
  contRow1.className = "crafty-dir-row";

  const sessionInput = document.createElement("input");
  sessionInput.type = "text";
  sessionInput.className = "crafty-dir-input";
  sessionInput.placeholder = "Session ID";
  sessionInput.style.flex = "1";
  sessionInput.title = "Continuity session ID";

  const opSeg = document.createElement("div");
  opSeg.className = "crafty-seg";
  const btnNew = document.createElement("button");
  btnNew.type = "button";
  btnNew.textContent = "New";
  btnNew.title = "Start a fresh standalone shot (no prior latent anchor).";
  const btnCont = document.createElement("button");
  btnCont.type = "button";
  btnCont.textContent = "Continue";
  btnCont.title = "Losslessly anchor the tail of the selected previous checkpoint so motion, identity, and audio flow seamlessly.";
  opSeg.append(btnNew, btnCont);

  const ovSelect = document.createElement("select");
  ovSelect.className = "crafty-dir-select";
  ovSelect.title = "Causal overlap frames anchored from the previous clip (22f ~0.9s is the fastest/cleanest default; 39f/56f for stronger momentum carry-over).";
  ovSelect.innerHTML = `
    <option value="5">5f (~0.2s)</option>
    <option value="22">22f (~0.9s)</option>
    <option value="39">39f (~1.6s)</option>
    <option value="56">56f (~2.3s)</option>
    <option value="73">73f (~3.0s)</option>
  `;

  contRow1.append(sessionInput, opSeg, ovSelect);

  const contRow2 = document.createElement("div");
  contRow2.className = "crafty-dir-row";

  const clipSelect = document.createElement("select");
  clipSelect.className = "crafty-dir-select";
  clipSelect.style.flex = "1";
  clipSelect.title = "Source checkpoint clip for Continue mode";
  clipSelect.innerHTML = `<option value="">-- no checkpoints in session --</option>`;
  contRow2.appendChild(clipSelect);

  contSec.append(contHdr, contRow1, contRow2);

  // ── Prompt Section (cleanly below settings, refs & continuity!) ─────────
  const promptSec = document.createElement("div");
  promptSec.className = "crafty-dir-sec";
  promptSec.style.flex = "1";

  const promptHdr = document.createElement("div");
  promptHdr.className = "crafty-dir-sec-hdr";
  promptHdr.innerHTML = `<span>✍️ Scene / Take Prompt</span>`;

  const promptHdrRight = document.createElement("div");
  promptHdrRight.style.cssText = "display:flex; align-items:center; gap:5px;";

  const promptHint = document.createElement("span");
  promptHint.style.cssText = "font-weight:500; text-transform:none; color:#64748b; font-size:10px;";
  promptHint.textContent = "Mention them by tag: <Picture 1>";

  let lastPromptBeforeEnhance = null;
  const undoEnhanceBtn = document.createElement("button");
  undoEnhanceBtn.type = "button";
  undoEnhanceBtn.className = "crafty-sr-btn";
  undoEnhanceBtn.textContent = "↶";
  undoEnhanceBtn.title = "Undo last LLM prompt enhancement";
  undoEnhanceBtn.style.display = "none";
  undoEnhanceBtn.onclick = (e) => {
    e.stopPropagation();
    if (lastPromptBeforeEnhance !== null) {
      promptArea.value = lastPromptBeforeEnhance;
      setNodeWidgetVal("prompt", lastPromptBeforeEnhance);
      lastPromptBeforeEnhance = null;
      undoEnhanceBtn.style.display = "none";
    }
  };

  const enhanceBtn = document.createElement("button");
  enhanceBtn.type = "button";
  enhanceBtn.className = "crafty-sr-btn primary";
  enhanceBtn.textContent = "✨ Enhance (LLM)";
  enhanceBtn.title = "Use your Vision LLM (it sees the pictures in the cast, and of clips and RefMods only names and notes) to rewrite this single prompt into structured MiniMax H3 cinematography format";
  enhanceBtn.onclick = async (e) => {
    e.stopPropagation();
    enhanceBtn.disabled = true;
    const origLabel = enhanceBtn.textContent;
    enhanceBtn.textContent = "🧠 Enhancing...";
    try {
      const prevTxt = promptArea.value || String(getNodeWidgetVal("prompt", ""));
      const cleanCast = state.cast_items.map(({ _eff_w, _eff_h, _eff_tok, ...rest }) => rest);
      const res = await fetchJson("/enhance-prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prevTxt,
          cast_items: cleanCast,
          refmods: state.refmods,
          duration: Number(getNodeWidgetVal("duration", 6.0)) || 6.0,
          mode: String(getNodeWidgetVal("mode", "REF2VA") || "REF2VA"),
        }),
      });
      if (res && res.prompt) {
        lastPromptBeforeEnhance = prevTxt;
        undoEnhanceBtn.style.display = "";
        promptArea.value = res.prompt;
        setNodeWidgetVal("prompt", res.prompt);
      }
    } catch (err) {
      sayError("The prompt could not be enhanced", err);
    } finally {
      enhanceBtn.disabled = false;
      enhanceBtn.textContent = origLabel;
    }
  };

  promptHdrRight.append(promptHint, undoEnhanceBtn, enhanceBtn);
  promptHdr.appendChild(promptHdrRight);

  const promptArea = document.createElement("textarea");
  promptArea.className = "crafty-dir-prompt";
  promptArea.placeholder = "Describe action, camera movement, lighting, expression, and audio...";
  promptSec.append(promptHdr, promptArea);

  root.append(hdr, coreSec, scaleSec, castSec, rmSec, contSec, promptSec);

  // ── Sync & Token Estimation Helpers ─────────────────────────────────────
  function getNodeWidget(name) {
    return (node.widgets || []).find((x) => x.name === name);
  }

  function getNodeWidgetVal(name, fallback) {
    const w = getNodeWidget(name);
    return w && w.value !== undefined && w.value !== null ? w.value : fallback;
  }

  function setNodeWidgetVal(name, value) {
    const w = getNodeWidget(name);
    if (!w) return;
    w.value = value;
    if (typeof w.callback === "function") {
      try { w.callback(value); } catch {}
    }
  }

  let currentAspect = "16:9";
  let currentShortEdge = 768;

  function calcDimsForPreset(aspectKey, shortEdge) {
    const se = snap32(shortEdge || 768);
    const pair = ASPECT_RATIOS[aspectKey];
    if (!pair) {
      const cw = Number(getNodeWidgetVal("width", 1376)) || 1376;
      const ch = Number(getNodeWidgetVal("height", 768)) || 768;
      if (cw >= ch) {
        return [snap32(se * (cw / Math.max(1, ch))), se];
      }
      return [se, snap32(se * (ch / Math.max(1, cw)))];
    }
    const [rw, rh] = pair;
    if (rw >= rh) {
      return [snap32(se * (rw / rh)), se];
    }
    return [se, snap32(se * (rh / rw))];
  }

  function renderScalingUI() {
    const w = Number(getNodeWidgetVal("width", 1376)) || 1376;
    const h = Number(getNodeWidgetVal("height", 768)) || 768;
    const minDim = Math.min(w, h);
    widthInput.value = String(w);
    heightInput.value = String(h);

    const curAdapter = String(getNodeWidgetVal("model_adapter", "minimax_h3"));
    adapterSelect.value = curAdapter;
    const curMode = String(getNodeWidgetVal("mode", "T2VA"));
    for (const [k, btn] of Object.entries(modeBtns)) {
      btn.classList.toggle("active", k === curMode);
    }
    const curDur = Number(getNodeWidgetVal("duration", 6.0)) || 6.0;
    if (document.activeElement !== durInput) durInput.value = String(curDur);
    const curFps = Number(getNodeWidgetVal("fps", 24.0)) || 24.0;
    if (document.activeElement !== fpsInput) fpsInput.value = String(curFps);
    const curPrompt = String(getNodeWidgetVal("prompt", ""));
    if (document.activeElement !== promptArea) promptArea.value = curPrompt;

    let detectedAspect = "Custom";
    for (const key of Object.keys(ASPECT_RATIOS)) {
      const [ew, eh] = calcDimsForPreset(key, minDim);
      if (ew === w && eh === h) {
        detectedAspect = key;
        break;
      }
    }
    currentAspect = detectedAspect;
    if (SHORT_EDGES.includes(minDim)) {
      currentShortEdge = minDim;
    }

    for (const [k, btn] of Object.entries(aspectBtns)) {
      btn.classList.toggle("active", k === detectedAspect);
    }
    for (const se of SHORT_EDGES) {
      edgeBtns[se].classList.toggle("active", minDim === se);
    }

    const refMode = String(getNodeWidgetVal("ref_image_size", "match")).toLowerCase();
    const isMax = refMode === "max";
    btnRefMatch.classList.toggle("active", !isMax);
    btnRefMax.classList.toggle("active", isMax);
    const hasRefWidget = !!getNodeWidget("ref_image_size");
    refScaleGroup.style.display = hasRefWidget ? "inline-flex" : "none";
  }

  function applyCanvasDims(newW, newH) {
    const sw = snap32(newW);
    const sh = snap32(newH);
    setNodeWidgetVal("width", sw);
    setNodeWidgetVal("height", sh);
    renderScalingUI();
    if (node.graph) node.graph.setDirtyCanvas(true, true);
    scheduleTokenEstimate();
  }

  function syncStateToWidget() {
    state.refmods.forEach((rm, i) => {
      rm.slot = i + 1;
    });
    const serializable = {
      cast_items: state.cast_items.map(({ _eff_w, _eff_h, _eff_tok, ...rest }) => rest),
      refmods: state.refmods,
      continuity: state.continuity,
    };
    stateWidget.value = JSON.stringify(serializable);
    if (node.graph) node.graph.setDirtyCanvas(true, true);
    scheduleTokenEstimate();
  }

  function scheduleTokenEstimate() {
    if (tokenTimer) clearTimeout(tokenTimer);
    tokenTimer = setTimeout(updateTokenEstimate, 180);
  }

  async function updateTokenEstimate() {
    try {
      const cw = Number(getNodeWidgetVal("width", 1376)) || 1376;
      const ch = Number(getNodeWidgetVal("height", 768)) || 768;
      const refSize = String(getNodeWidgetVal("ref_image_size", "match")).toLowerCase();
      const payload = {
        model_adapter: String(getNodeWidgetVal("model_adapter", "minimax_h3")),
        width: cw,
        height: ch,
        duration: Number(getNodeWidgetVal("duration", 6.0)) || 6.0,
        overlap_frames: state.continuity.operation === "continue" ? Number(state.continuity.overlap_frames || 22) : 0,
        ref_image_size: refSize,
        cast_items: state.cast_items,
        refmods: state.refmods.filter((r) => r.enabled !== false),
      };
      const res = await fetchJson("/token-estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const total = Number(res.total_tokens || 0);
      tokPill.className = `crafty-tok-pill ${res.level || "fast"}`;
      tokPill.textContent = `H3: ${total.toLocaleString()} tok`;
      tokPill.title = `${res.verdict || ""}\nCanvas ${res.width}x${res.height} (${res.frames}f · RefScale=${refSize}): Video ${res.video_tokens} | Refs ${res.ref_tokens} (VAE ${res.ref_vae_tokens} + VL ${res.ref_vl_tokens}) | RefMods ${res.refmod_tokens} | Overlap ${res.overlap_tokens}`;

      if (Array.isArray(res.per_item_details) && res.per_item_details.length === state.cast_items.length) {
        let changed = false;
        res.per_item_details.forEach((det, idx) => {
          const item = state.cast_items[idx];
          if (!item || !det) return;
          if (det.orig_w && item.width !== det.orig_w) { item.width = det.orig_w; changed = true; }
          if (det.orig_h && item.height !== det.orig_h) { item.height = det.orig_h; changed = true; }
          if (item._eff_w !== det.eff_w || item._eff_h !== det.eff_h || item._eff_tok !== det.h3_tokens) {
            item._eff_w = det.eff_w;
            item._eff_h = det.eff_h;
            item._eff_tok = det.h3_tokens;
            changed = true;
          }
        });
        if (changed) renderCastList();
      }
      const on = state.refmods.filter((r) => r.enabled !== false);
      if (Array.isArray(res.refmods_inside) && res.refmods_inside.length === on.length) {
        const looked = res.refmods_inside.map((inside, i) => {
          if (!inside || JSON.stringify(inside) === JSON.stringify(on[i].inside)) return false;
          on[i].inside = inside;
          return true;
        });
        if (looked.some(Boolean)) syncStateToWidget();
      }
      if (refTags(state.cast_items, state.refmods).refmods.join() !== shownRefmodTags) renderRefmodList(); // their numbers follow the cast
    } catch {
      tokPill.className = "crafty-tok-pill";
      tokPill.textContent = "H3: ready";
    }
  }

  async function loadRefmodOptions() {
    try {
      const data = await fetchJson("/refmods");
      const items = Array.isArray(data.items) && data.items.length
        ? data.items
        : (Array.isArray(data.refmods) ? data.refmods.map((name) => ({ name, date: "" })) : []);
      availableRefmods = items.map((it) => it.name);
      const prev = rmSelect.value;
      rmSelect.innerHTML = `<option value="">-- select RefMod (${availableRefmods.length} · newest first) --</option>`;
      for (const it of items) {
        const opt = document.createElement("option");
        opt.value = it.name;
        opt.textContent = it.date ? `${it.name} · ${it.date}` : it.name;
        rmSelect.appendChild(opt);
      }
      if (prev && availableRefmods.includes(prev)) rmSelect.value = prev;
    } catch {
      rmSelect.innerHTML = `<option value="">-- no RefMods found --</option>`;
    }
  }

  async function loadContinuityClips() {
    const sid = (state.continuity.session_id || "default").trim() || "default";
    try {
      const data = await fetchJson(`/continuity/${encodeURIComponent(sid)}`);
      availableClips = Array.isArray(data.clips) ? data.clips : [];
      clipSelect.innerHTML = "";
      if (!availableClips.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = `-- no checkpoints in "${sid}" --`;
        clipSelect.appendChild(opt);
        return;
      }
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = `-- select source clip (${availableClips.length}) --`;
      clipSelect.appendChild(emptyOpt);
      for (const c of availableClips.toReversed()) {
        const opt = document.createElement("option");
        opt.value = c.clip_id;
        opt.textContent = clipInWords(c);
        clipSelect.appendChild(opt);
      }
      const source = state.continuity.source_clip_id;
      if (source) {
        if (!availableClips.some((c) => c.clip_id === source)) {
          clipSelect.append(new Option(`${source} is gone, so this take starts fresh`, source));
        }
        clipSelect.value = source;
      } else if (data.latest_clip_id && state.continuity.operation === "continue") {
        state.continuity.source_clip_id = data.latest_clip_id;
        clipSelect.value = data.latest_clip_id;
        syncStateToWidget();
      }
    } catch {
      clipSelect.innerHTML = `<option value="">-- continuity unavailable --</option>`;
    }
  }

  function buildEffectiveRefPreviewUrl(item) {
    const cw = Number(getNodeWidgetVal("width", 1376)) || 1376;
    const ch = Number(getNodeWidgetVal("height", 768)) || 768;
    const refSize = String(getNodeWidgetVal("ref_image_size", "match")).toLowerCase();
    const cap = Number(item.cap_short_edge || 0);
    const qs = new URLSearchParams({
      cap_short_edge: String(cap),
      canvas_w: String(cw),
      canvas_h: String(ch),
      ref_image_size: refSize,
    });
    if (item.filename) qs.set("filename", item.filename);
    if (item.abs_path) qs.set("path", item.abs_path);
    return apiUrl(`/ref-preview?${qs.toString()}`);
  }

  function renderCastList() {
    castList.innerHTML = "";
    if (!state.cast_items.length) {
      const empty = document.createElement("div");
      empty.className = "crafty-dir-empty";
      empty.textContent = "No cast images/videos attached (T2VA mode). Add a local file or pick from input/ above for REF2VA.";
      castList.appendChild(empty);
      return;
    }
    const tags = refTags(state.cast_items, []).cast;
    state.cast_items.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = `crafty-ref-card${item.enabled === false ? " disabled" : ""}`;

      const isImage = !item.type || item.type === "image";
      const url = refMediaUrl(item);
      const effPreviewUrl = isImage ? buildEffectiveRefPreviewUrl(item) : url;
      let thumb;
      if (item.type === "video") {
        thumb = document.createElement("video");
        thumb.className = "crafty-ref-thumb";
        thumb.muted = true;
        thumb.loop = true;
        if (url) thumb.src = url;
        thumb.title = "Click to preview video";
      } else if (item.type === "audio") {
        thumb = document.createElement("div");
        thumb.className = "crafty-ref-thumb";
        thumb.textContent = "🔊";
        thumb.title = "Click to play audio";
      } else {
        thumb = document.createElement("img");
        thumb.className = "crafty-ref-thumb";
        if (effPreviewUrl) thumb.src = effPreviewUrl;
        thumb.title = "Click to inspect exact aspect-preserved H3 input (0% crop)";
      }
      thumb.onclick = (e) => {
        e.stopPropagation();
        if (isImage && effPreviewUrl) {
          const origDim = item.width && item.height ? `${item.width}x${item.height}` : "";
          const effDim = item._eff_w && item._eff_h ? `${item._eff_w}x${item._eff_h}` : origDim;
          const tokStr = item._eff_tok ? ` · ${item._eff_tok.toLocaleString()} tok` : "";
          const cap = `${item.label || item.filename}: exact H3 input ${effDim} (0% crop · aspect preserved${tokStr})`;
          openMediaLightbox(effPreviewUrl, "image", cap);
        } else if (url) {
          openMediaLightbox(url, item.type || "image", `${item.label || item.filename} ${item.width ? `(${item.width}x${item.height})` : ""}`);
        }
      };

      const meta = document.createElement("div");
      meta.className = "crafty-ref-meta";

      const labelInput = document.createElement("input");
      labelInput.type = "text";
      labelInput.className = "crafty-dir-input";
      labelInput.value = item.label || "";
      labelInput.placeholder = "Cast label";
      labelInput.onchange = () => {
        item.label = labelInput.value.trim();
        syncStateToWidget();
      };

      const sub = document.createElement("div");
      sub.className = "crafty-ref-sub";
      const tag = tags[idx] || "Off:";
      const effW = item._eff_w || item.width;
      const effH = item._eff_h || item.height;
      const shrunk = item.width && item._eff_w && (item._eff_w !== item.width || item._eff_h !== item.height);
      const dims = shrunk
        ? ` · ${item.width}x${item.height}→${effW}x${effH}`
        : (effW && effH ? ` · ${effW}x${effH}` : "");
      const tokNum = item.enabled === false ? 0 : (item._eff_tok ?? item.h3_tokens ?? 0);
      const toks = tokNum ? ` · ${tokNum.toLocaleString()} tok` : "";
      sub.textContent = `${tag} ${item.filename}${dims}${toks}`;
      sub.title = shrunk && isImage
        ? `Original ${item.width}x${item.height} -> H3 receives ${effW}x${effH} (Lanczos aspect-preserved, 0% crop). Click thumbnail to inspect exact pixels.`
        : sub.textContent;
      meta.append(labelInput, sub);

      const ctrls = document.createElement("div");
      ctrls.className = "crafty-dir-row";

      if (isImage) {
        const capSel = document.createElement("select");
        capSel.className = "crafty-dir-select";
        capSel.style.cssText = "padding:1px 3px; font-size:10px; width:58px;";
        capSel.title = "Non-destructive per-ref short-edge cap before H3 encodes (0% crop, Lanczos aspect-preserved). Switch back to Auto/2048/1024 anytime: the source file on disk is never overwritten.";
        for (const [val, lbl] of [[0, "Auto"], [2048, "2048"], [1024, "1024"], [768, "768"], [512, "512"], [384, "384"]]) {
          const opt = document.createElement("option");
          opt.value = String(val);
          opt.textContent = lbl;
          capSel.appendChild(opt);
        }
        capSel.value = String(Number(item.cap_short_edge || 0));
        capSel.onchange = (e) => {
          e.stopPropagation();
          item.cap_short_edge = Number(capSel.value) || 0;
          delete item._eff_w;
          delete item._eff_h;
          delete item._eff_tok;
          syncStateToWidget();
          renderCastList();
        };
        ctrls.appendChild(capSel);
      }

      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.checked = item.enabled !== false;
      toggle.title = "Enable/disable this reference";
      toggle.onchange = () => {
        item.enabled = toggle.checked;
        renderCastList();
        syncStateToWidget();
      };

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "crafty-sr-btn danger";
      rmBtn.textContent = "✕";
      rmBtn.title = "Remove reference";
      rmBtn.onclick = (e) => {
        e.stopPropagation();
        state.cast_items.splice(idx, 1);
        renderCastList();
        syncStateToWidget();
      };

      ctrls.append(toggle, rmBtn);
      card.append(thumb, meta, ctrls);
      castList.appendChild(card);
    });
  }

  function renderRefmodList() {
    rmList.innerHTML = "";
    if (!state.refmods.length) {
      const empty = document.createElement("div");
      empty.className = "crafty-dir-empty";
      empty.textContent = "No RefMods attached.";
      rmList.appendChild(empty);
      return;
    }
    const tags = refTags(state.cast_items, state.refmods).refmods;
    shownRefmodTags = tags.join();
    state.refmods.forEach((rm, idx) => {
      const card = document.createElement("div");
      card.className = `crafty-rm-card${rm.enabled === false ? " disabled" : ""}`;

      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.checked = rm.enabled !== false;
      toggle.title = "Enable/disable RefMod";
      toggle.onchange = () => {
        rm.enabled = toggle.checked;
        renderRefmodList();
        syncStateToWidget();
      };

      const nameWrap = document.createElement("div");
      nameWrap.style.minWidth = "0";
      const tag = document.createElement("div");
      tag.style.cssText = "font-weight:700; color:#38bdf8; font-size:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;";
      const title = rm.label || rm.name;
      tag.textContent = rm.enabled === false ? `Off: ${title}` : tags[idx] ? `${tags[idx]}(${title.split("/").pop().slice(0, 6).trim()})` : title;
      tag.title = `${title}. Each photo in a RefMod takes one of the 9 pictures that H3 reads.`;
      const fname = document.createElement("div");
      fname.className = "crafty-ref-sub";
      fname.textContent = rm.name;
      nameWrap.append(tag, fname);

      const sliderWrap = document.createElement("div");
      sliderWrap.style.cssText = "display:flex; flex-direction:column; align-items:center; gap:1px;";
      const valLbl = document.createElement("span");
      valLbl.style.cssText = "font-size:10px; color:#cbd5e1; font-family:ui-monospace,Consolas,monospace;";
      valLbl.textContent = Number(rm.strength ?? 1.0).toFixed(2);
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = "0";
      slider.max = "1";
      slider.step = "0.05";
      slider.value = String(rm.strength ?? 1.0);
      slider.style.width = "74px";
      slider.title = "Less strength sends its photos smaller: fewer tokens and less pull, still sharp.";
      slider.oninput = () => {
        rm.strength = Number(slider.value);
        valLbl.textContent = rm.strength.toFixed(2);
      };
      slider.onchange = () => {
        rm.strength = Number(slider.value);
        syncStateToWidget();
      };
      sliderWrap.append(valLbl, slider);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "crafty-sr-btn danger";
      delBtn.textContent = "✕";
      delBtn.onclick = (e) => {
        e.stopPropagation();
        state.refmods.splice(idx, 1);
        renderRefmodList();
        syncStateToWidget();
      };

      card.append(toggle, nameWrap, sliderWrap, delBtn);
      rmList.appendChild(card);
    });
  }

  function renderContinuityUI() {
    const c = state.continuity;
    sessionInput.value = c.session_id || "default";
    btnNew.classList.toggle("active", c.operation !== "continue");
    btnCont.classList.toggle("active", c.operation === "continue");
    ovSelect.value = String(c.overlap_frames || 22);
    clipSelect.disabled = c.operation !== "continue";
    clipSelect.style.opacity = c.operation === "continue" ? "1" : "0.5";
    const saveOn = c.save_checkpoint !== false;
    saveTakeBtn.className = `crafty-lora-pill ${saveOn ? "on" : "off"}`;
    saveTakeBtn.textContent = saveOn ? "Save Take: ON" : "Save Take: OFF";
  }

  function renderAll() {
    renderScalingUI();
    renderCastList();
    renderRefmodList();
    renderContinuityUI();
    scheduleTokenEstimate();
  }

  // ── Event Wiring ────────────────────────────────────────────────────────
  for (const [key, btn] of Object.entries(aspectBtns)) {
    btn.onclick = (e) => {
      e.stopPropagation();
      currentAspect = key;
      if (key === "Custom") {
        for (const [k, b] of Object.entries(aspectBtns)) b.classList.toggle("active", k === "Custom");
        return;
      }
      const [nw, nh] = calcDimsForPreset(key, currentShortEdge);
      applyCanvasDims(nw, nh);
    };
  }

  for (const se of SHORT_EDGES) {
    edgeBtns[se].onclick = (e) => {
      e.stopPropagation();
      currentShortEdge = se;
      const [nw, nh] = calcDimsForPreset(currentAspect, se);
      applyCanvasDims(nw, nh);
    };
  }

  btnRefMatch.onclick = (e) => {
    e.stopPropagation();
    setNodeWidgetVal("ref_image_size", "match");
    renderScalingUI();
    if (node.graph) node.graph.setDirtyCanvas(true, true);
    scheduleTokenEstimate();
  };

  btnRefMax.onclick = (e) => {
    e.stopPropagation();
    setNodeWidgetVal("ref_image_size", "max");
    renderScalingUI();
    if (node.graph) node.graph.setDirtyCanvas(true, true);
    scheduleTokenEstimate();
  };

  pickInputBtn.onclick = (e) => {
    e.stopPropagation();
    const existing = new Set();
    for (const ci of state.cast_items) {
      if (ci.abs_path) existing.add(ci.abs_path);
      if (ci.filename) existing.add(ci.filename);
    }
    openInputFilePicker({
      existingPaths: existing,
      onPick: (probed) => {
        const dup = state.cast_items.find(
          (c) => (probed.abs_path && c.abs_path === probed.abs_path) || (probed.filename && c.filename === probed.filename)
        );
        if (dup) {
          dup.enabled = true;
          dup.width = probed.width || dup.width || 0;
          dup.height = probed.height || dup.height || 0;
          dup.h3_tokens = probed.h3_tokens || dup.h3_tokens || 0;
        } else {
          const baseName = String(probed.filename || "").split(/[\\/]/).pop() || probed.filename || "ref";
          state.cast_items.push({
            type: probed.type || "image",
            filename: probed.filename,
            abs_path: probed.abs_path || "",
            width: probed.width || 0,
            height: probed.height || 0,
            frames: probed.frames || 1,
            h3_tokens: probed.h3_tokens || 0,
            label: baseName.replace(/\.[^.]+$/, ""),
            enabled: true,
          });
        }
        renderCastList();
        syncStateToWidget();
      },
    });
  };

  localFileInput.onchange = async () => {
    const files = Array.from(localFileInput.files || []);
    if (!files.length) return;
    addFileBtn.disabled = true;
    addFileBtn.textContent = "Adding...";
    try {
      for (const file of files) {
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetchJson("/upload-ref?cap_short_edge=0", {
          method: "POST",
          body: fd,
        });
        state.cast_items.push({
          type: res.type || "image",
          filename: res.filename,
          abs_path: res.abs_path,
          width: res.width || 0,
          height: res.height || 0,
          h3_tokens: res.h3_tokens || 0,
          label: file.name.replace(/\.[^.]+$/, ""),
          enabled: true,
        });
      }
      renderCastList();
      syncStateToWidget();
    } catch (err) {
      sayError("That file could not be added", err);
      renderCastList(); // the files before it did make it
      syncStateToWidget();
    } finally {
      localFileInput.value = "";
      addFileBtn.disabled = false;
      addFileBtn.textContent = "+ Add Local File";
    }
  };

  rmRefreshBtn.onclick = (e) => {
    e.stopPropagation();
    loadRefmodOptions();
  };

  rmAddBtn.onclick = (e) => {
    e.stopPropagation();
    const name = rmSelect.value;
    if (!name) return;
    state.refmods.push({
      slot: state.refmods.length + 1,
      name,
      label: name,
      strength: 1.0,
      enabled: true,
    });
    renderRefmodList();
    syncStateToWidget();
  };

  sessionInput.onchange = () => {
    state.continuity.session_id = sessionInput.value.trim() || "default";
    state.continuity.source_clip_id = "";
    syncStateToWidget();
    loadContinuityClips();
  };

  btnNew.onclick = (e) => {
    e.stopPropagation();
    state.continuity.operation = "new";
    renderContinuityUI();
    syncStateToWidget();
  };

  btnCont.onclick = (e) => {
    e.stopPropagation();
    state.continuity.operation = "continue";
    renderContinuityUI();
    syncStateToWidget();
    loadContinuityClips();
  };

  ovSelect.onchange = () => {
    state.continuity.overlap_frames = Number(ovSelect.value) || 22;
    syncStateToWidget();
  };

  clipSelect.onchange = () => {
    state.continuity.source_clip_id = clipSelect.value || "";
    syncStateToWidget();
  };

  saveTakeBtn.onclick = (e) => {
    e.stopPropagation();
    state.continuity.save_checkpoint = state.continuity.save_checkpoint === false;
    renderContinuityUI();
    syncStateToWidget();
  };

  contRefreshBtn.onclick = (e) => {
    e.stopPropagation();
    loadContinuityClips();
  };

  // Hook sibling node widgets so changing width/height/duration/fps/adapter/ref_image_size updates UI + Token Meter
  for (const wName of ["width", "height", "duration", "fps", "model_adapter", "ref_image_size"]) {
    const w = (node.widgets || []).find((x) => x.name === wName);
    if (w && !w._craftyTokenHooked) {
      w._craftyTokenHooked = true;
      const origCb = w.callback;
      w.callback = function (...args) {
        const out = origCb ? origCb.apply(this, args) : undefined;
        if (wName === "width" || wName === "height" || wName === "ref_image_size" || wName === "fps") {
          renderScalingUI();
        }
        scheduleTokenEstimate();
        return out;
      };
    }
  }

  // Core settings & Prompt handlers
  adapterSelect.onchange = () => {
    setNodeWidgetVal("model_adapter", adapterSelect.value);
    scheduleTokenEstimate();
  };
  for (const [m, btn] of Object.entries(modeBtns)) {
    btn.onclick = (e) => {
      e.stopPropagation();
      setNodeWidgetVal("mode", m);
      renderScalingUI();
      if (node.graph) node.graph.setDirtyCanvas(true, true);
    };
  }
  durInput.onchange = () => {
    const d = Math.max(0.5, Math.min(60, Number(durInput.value) || 6.0));
    durInput.value = String(d);
    setNodeWidgetVal("duration", d);
    scheduleTokenEstimate();
  };
  fpsInput.onchange = () => {
    const f = Math.max(1, Math.min(120, Number(fpsInput.value) || 24.0));
    fpsInput.value = String(f);
    setNodeWidgetVal("fps", f);
    scheduleTokenEstimate();
  };
  widthInput.onchange = () => applyCanvasDims(Number(widthInput.value) || 1376, Number(heightInput.value) || 768);
  heightInput.onchange = () => applyCanvasDims(Number(widthInput.value) || 1376, Number(heightInput.value) || 768);
  promptArea.oninput = () => {
    setNodeWidgetVal("prompt", promptArea.value);
  };

  // Attach DOM Widget onto the LiteGraph Node
  const fit = addPanel(node, "crafty_director_panel", root, { width: 620, minWidth: 540, height: 1040, minHeight: 480 });

  node._craftyRender = () => { loadRefmodOptions(); loadContinuityClips(); };
  whenRunEnds(node, loadContinuityClips);  // it may have saved a take
  // Expose restore hook for onConfigure
  node._craftyRestoreState = () => {
    hideAllDirectorWidgets();
    state = parseDirectorState(stateWidget.value);
    renderAll();
    fit(true);
    loadContinuityClips();
  };

  renderAll();
  loadRefmodOptions();
  loadContinuityClips();
}

// ---------------------------------------------------------------------------
// Compact 1-Row-Per-LoRA UI on CraftyLoraStacker
// ---------------------------------------------------------------------------
function hideLoraUnderlyingWidget(w) {
  if (!w || w._craftyHidden) return;
  w._craftyHidden = true;
  w._craftyOrigType = w.type;
  w.type = "hidden";
  w.hidden = true;
  // ComfyUI puts a widget called "seed" on the outside of a new subgraph. Ours would be invisible there, and its old
  // number would win over what the panel says. It leaves out what is disabled.
  w.disabled = w.computedDisabled = true;
  w.options = { ...(w.options || {}), hidden: true };
  w.serialize = true;
  w.computedHeight = 0;
  w.computeSize = () => [0, 0];
  w.draw = () => {};
  if (w.inputEl) {
    w.inputEl.style.display = "none";
  }
}

/** What ComfyUI's refresh (R) does for a list. It passes over ours, because the widgets behind our panels are hidden. */
function refreshPanelLists(node, defs) {
  const { required, optional } = defs?.[node.type]?.input || {};
  for (const w of node.widgets || []) {
    const list = (required?.[w.name] || optional?.[w.name])?.[0];
    if (w._craftyHidden && Array.isArray(list)) w.options.values = list;
  }
  node._craftyRender?.();
}

/** Puts a panel on a node and looks after the size of that node. What you set stays, also after a reload.
    The floor is the panel itself: a node cannot be dragged smaller than its content, and it grows with it.
    Opening a drawer in a node that was as small as possible, and closing it again, gives the old size back.
    `minHeight` is for a panel that scrolls: there the content may be longer than the node.
    Call what comes back after a change to the content, and with true once a workflow has set its values. */
function addPanel(node, name, root, { width, minWidth, height = 0, minHeight = 0 }) {
  const vue = () => Boolean(window.LiteGraph?.vueNodesMode);
  let content = minHeight || 60;   // height of the content alone, never of the stretched panel: that could only ever grow
  let asked = 0;                   // the height you dragged the node to, 0 = just as tall as its content
  let given = 0;                   // the height we set last

  const panel = node.addDOMWidget(name, "div", root, {
    serialize: false,
    hideOnZoom: false,
    getMinHeight: () => content + (vue() ? 0 : 20),   // the classic canvas keeps 10 px free around a panel
  });
  node.computeSize = function (out) {
    const size = Object.getPrototypeOf(this).computeSize.call(this, out);
    size[0] = Math.max(size[0], minWidth);
    if (!vue()) size[1] -= 12;   // air that ComfyUI adds under its own widgets
    return size;
  };
  const floor = () => node.computeSize()[1];

  function measure() {
    if (minHeight) return minHeight;
    // A node that is off screen has its panel nowhere on the page. Then it is measured in a hidden corner.
    const corner = root.isConnected ? null : document.createElement("div");
    if (corner) {
      corner.style.cssText = `position:fixed; left:-9999px; top:0; visibility:hidden; width:${Math.max(node.size[0], minWidth) - 20}px`;
      corner.append(root);
      document.body.append(corner);
    }
    const { height: h, flex } = root.style;
    const top = root.scrollTop;
    root.style.height = "auto";
    root.style.flex = "none";
    const tall = root.offsetHeight;
    root.style.height = h;
    root.style.flex = flex;
    if (top) root.scrollTop = top;
    if (corner) { root.remove(); corner.remove(); }
    return tall;
  }
  function noticeDrag() {
    if (Math.abs(node.size[1] - given) > 1) asked = node.size[1] > floor() + 2 ? node.size[1] : 0;
  }
  function fit(loaded = false) {
    const tall = measure();
    if (!tall) return;   // on the page, but not shown right now
    if (!loaded) noticeDrag();
    content = tall;
    const [least, low] = node.computeSize();
    if (loaded) asked = node.properties?.crafty_fit || node.size[1] <= low + 2 ? 0 : node.size[1];
    const size = [Math.max(node.size[0], least), Math.max(asked, low)];
    given = size[1];
    if (size[0] !== node.size[0] || Math.abs(size[1] - node.size[1]) > 1) node.setSize(size);
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  }

  // Remembered in the workflow, so that a drawer that was open while saving does not leave a tall, empty node.
  const onSerialize = node.onSerialize;
  node.onSerialize = function (saved) {
    onSerialize?.apply(this, arguments);
    noticeDrag();
    saved.properties = { ...saved.properties, crafty_fit: !asked };
  };
  // Text wraps when the node gets narrow, and the lists fill in later.
  if (typeof ResizeObserver === "function") {
    const watch = new ResizeObserver(() => requestAnimationFrame(() => { if (root.isConnected) fit(); }));
    for (const part of root.children) watch.observe(part);
  }

  content = measure() || content;
  const [least, low] = node.computeSize();
  node.setSize([Math.max(width, least), Math.max(height, low)]);
  given = height > low ? 0 : low;
  return fit;
}

function attachLoraStackerUI(node) {
  ensureStyles();
  if (node._craftyLoraAttached) return;
  node._craftyLoraAttached = true;

  const SLOTS = [1, 2, 3, 4, 5, 6];

  function getSlotWidgets(i) {
    const ws = node.widgets || [];
    return {
      lora: ws.find((w) => w.name === `lora_${i}`),
      strength: ws.find((w) => w.name === `strength_${i}`),
      enabled: ws.find((w) => w.name === `enabled_${i}`),
    };
  }

  function hideAllLoraWidgets() {
    for (const i of SLOTS) {
      const s = getSlotWidgets(i);
      // ComfyUI refuses to queue when a file is gone, even in a slot that is switched off
      if (s.lora) s.lora.serializeValue = () => (s.enabled?.value === false ? "None" : s.lora.value);
      hideLoraUnderlyingWidget(s.lora);
      hideLoraUnderlyingWidget(s.strength);
      hideLoraUnderlyingWidget(s.enabled);
    }
  }

  hideAllLoraWidgets();

  const root = document.createElement("div");
  root.className = "crafty-lora-root";
  keepKeys(root);
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  const rowsWrap = document.createElement("div");
  rowsWrap.style.cssText = "display:flex; flex-direction:column; gap:4px;";

  const foot = document.createElement("div");
  foot.className = "crafty-lora-foot";

  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.className = "crafty-sr-btn";
  addBtn.textContent = "+ Add LoRA Slot";

  const countLbl = document.createElement("span");
  countLbl.style.cssText = "font-size:10px; color:#8b9bb8; font-family:ui-monospace,Consolas,monospace;";

  foot.append(addBtn, countLbl);
  root.append(rowsWrap, foot);

  let visibleSlots = [1, 2, 3, 4, 5, 6];

  function isSlotActive(i) {
    const s = getSlotWidgets(i);
    const val = String(s.lora?.value ?? "None").trim();
    return Boolean(val) && val.toLowerCase() !== "none";
  }

  function computeInitialVisibleSlots() {
    // Always show all 6 compact slots opened & ready so panel stays tidy and jump-free!
    return [...SLOTS];
  }

  function getLoraOptions() {
    const names = getSlotWidgets(1).lora?.options?.values;
    return Array.isArray(names) && names.length ? names : ["None"];
  }

  function fireWidgetChange(w, val) {
    if (!w) return;
    w.value = val;
    if (typeof w.callback === "function") {
      try { w.callback(val); } catch {}
    }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  }

  function renderRows() {
    rowsWrap.innerHTML = "";
    const activeCount = SLOTS.filter((i) => {
      const s = getSlotWidgets(i);
      return isSlotActive(i) && s.enabled?.value !== false;
    }).length;

    const opts = getLoraOptions();
    let list = document.getElementById("crafty-loras");  // one for all, with the files that ComfyUI has now
    if (!list) {
      list = document.createElement("datalist");
      list.id = "crafty-loras";
      document.body.appendChild(list);
    }
    list.replaceChildren(...opts.map((name) => new Option("", name)));

    for (const slotIdx of visibleSlots) {
      const s = getSlotWidgets(slotIdx);
      const isOn = s.enabled ? s.enabled.value !== false : true;
      const curLora = String(s.lora?.value ?? "None");
      const curStr = Number.isFinite(Number(s.strength?.value)) ? Number(s.strength.value) : 1.0;

      const row = document.createElement("div");
      row.className = `crafty-lora-row${isOn ? "" : " off"}`;

      // 1. Toggle ON/OFF pill
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = `crafty-lora-pill ${isOn ? "on" : "off"}`;
      toggleBtn.textContent = isOn ? "ON" : "OFF";
      toggleBtn.title = `Toggle LoRA slot #${slotIdx}`;
      toggleBtn.onclick = (e) => {
        e.stopPropagation();
        const next = !(s.enabled ? s.enabled.value !== false : true);
        fireWidgetChange(s.enabled, next);
        renderRows();
      };

      // 2. The LoRA. Click for the whole list, or type any part of a name
      const sel = document.createElement("input");
      sel.className = "crafty-dir-input";
      sel.style.cssText = "width:100%; min-width:0; text-overflow:ellipsis;";
      sel.setAttribute("list", "crafty-loras");
      const shown = !isSlotActive(slotIdx) ? "" : opts.includes(curLora) ? curLora : `${curLora} (not found)`;
      sel.value = shown;
      sel.placeholder = "None";
      sel.title = shown || `LoRA #${slotIdx}`;
      sel.onfocus = () => {
        sel.placeholder = shown || "Type a part of its name";
        sel.value = "";
        try { sel.showPicker(); } catch {}
      };
      sel.onchange = () => {
        const text = sel.value.trim().toLowerCase();
        const hits = text ? opts.filter((name) => name.toLowerCase().includes(text)) : [];
        const picked = hits.find((name) => name.toLowerCase() === text) || (hits.length === 1 && hits[0]);
        if (!picked) return;
        fireWidgetChange(s.lora, picked);
        renderRows();
      };
      sel.onblur = () => {
        sel.value = shown;
        sel.placeholder = "None";
      };

      // 3. Strength slider + number (-2..2 step 0.05)
      const strWrap = document.createElement("div");
      strWrap.className = "crafty-lora-str";

      const range = document.createElement("input");
      range.type = "range";
      range.min = "-2";
      range.max = "2";
      range.step = "0.05";
      range.value = String(Math.max(-2, Math.min(2, curStr)));
      range.title = "LoRA strength (-2.00 to 2.00)";

      const num = document.createElement("input");
      num.type = "number";
      num.className = "crafty-dir-input";
      num.min = "-2";
      num.max = "2";
      num.step = "0.05";
      num.value = curStr.toFixed(2);
      num.title = "LoRA strength";

      range.oninput = () => {
        const v = Number(range.value);
        num.value = v.toFixed(2);
        fireWidgetChange(s.strength, v);
      };
      num.onchange = () => {
        const v = Math.max(-2, Math.min(2, Number(num.value) || 0));
        num.value = v.toFixed(2);
        range.value = String(v);
        fireWidgetChange(s.strength, v);
      };
      strWrap.append(range, num);

      // 4. Clear button
      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "crafty-sr-btn danger";
      clearBtn.style.padding = "2px 6px";
      clearBtn.textContent = "×";
      clearBtn.title = `Clear LoRA slot #${slotIdx}`;
      clearBtn.onclick = (e) => {
        e.stopPropagation();
        fireWidgetChange(s.lora, "None");
        fireWidgetChange(s.strength, 1.0);
        fireWidgetChange(s.enabled, true);
        renderRows();
      };

      row.append(toggleBtn, sel, strWrap, clearBtn);
      rowsWrap.appendChild(row);
    }

    const canAdd = visibleSlots.length < SLOTS.length;
    addBtn.disabled = !canAdd;
    addBtn.style.display = canAdd ? "inline-flex" : "none";
    countLbl.textContent = `${activeCount} active / ${SLOTS.length} slots`;
  }

  addBtn.onclick = (e) => {
    e.stopPropagation();
    const nextSlot = SLOTS.find((i) => !visibleSlots.includes(i));
    if (!nextSlot) return;
    visibleSlots.push(nextSlot);
    renderRows();
    fit();
  };

  node._craftyRender = renderRows;
  node._craftySyncLoraUI = () => {
    hideAllLoraWidgets();
    visibleSlots = computeInitialVisibleSlots();
    renderRows();
    fit(true);
  };

  visibleSlots = computeInitialVisibleSlots();
  renderRows();
  const fit = addPanel(node, "crafty_lora_ui", root, { width: 415, minWidth: 320 });
}

function buildComfyViewUrl(info) {
  if (!info || !info.filename) return "";
  const qs = new URLSearchParams({
    filename: info.filename,
    subfolder: info.subfolder || "",
    type: info.type || "output",
    t: String(Date.now()),
  });
  const viewPath = `/view?${qs.toString()}`;
  return api && typeof api.apiURL === "function" ? api.apiURL(viewPath) : viewPath;
}

// ---------------------------------------------------------------------------
// Pretty Spaced Widget Labels Across All Crafty* Nodes (Zero Underscores!)
// ---------------------------------------------------------------------------
const CRAFTY_WIDGET_LABELS = {
  CraftyTextEncoderLoader: {
    clip_name: "Text Encoder",
    clip_type: "CLIP Type",
    enable_platos_key: "Plato's Key",
    platos_key_file: "Key Projection File",
    enable_vision_key: "Vision Key",
    key_strength: "Key Strength",
    device: "Device",
  },
  CraftyVideoCombine: {
    frame_rate: "Frame Rate (FPS)",
    codec: "Video Codec",
    quality: "Quality (QP)",
    filename_prefix: "Filename Prefix",
    save_first_frame: "Save First Frame",
    save_last_frame: "Save Last Frame",
    trim_leading_frames: "Trim Leading Frames",
    unload_after_save: "🧹 Unload After Save",
  },
  CraftySeedControl: {
    seed: "Seed",
    mode: "Seed Mode",
  },
  CraftyContinuityVault: {
    save_checkpoint: "Save Checkpoint",
  },
  CraftyHiResRegen: {
    enabled: "Hi-Res Regen",
    target_quality: "Regen Target",
    scale_factor: "Regen Scale (Custom)",
    steps: "Regen Steps",
    denoise: "Regen Denoise",
    scheduler: "Regen Scheduler",
  },
  CraftyH3SamplerEngine: {
    steps: "Steps",
    sampler_name: "Sampler",
    scheduler: "Scheduler",
    denoise: "Denoise",
    video_shift: "Video Shift",
    audio_shift: "Audio Shift",
    spark_mode: "⚡ Spark-Attn Mode",
    spark_keep_percent: "⚡ Spark Keep %",
    spark_start_percent: "⚡ Spark Start %",
    pure_clean_finish: "✨ Pure Clean Finish",
    pure_finish_steps: "✨ Pure Finish Steps",
    enable_hires_regen: "🔍 Hi-Res Regen",
    regen_target: "Regen Target",
    regen_clean_finish: "Regen Clean Finish",
    regen_refiner_lora: "Regen LoRA",
    regen_lora_strength: "Regen LoRA Strength",
    regen_refine_start: "Refine Start (Noise)",
    regen_refine_strength: "Regen Tail Denoise",
    attention_backend: "Attention Backend",
    headgroup_tuning: "HeadGroupQKV Tuning",
    head_groups: "Head Groups",
    block_input: "Block Input",
    chunk_feed_forward: "Chunk Feed-Forward",
    chunk_tokens: "Chunk Tokens",
    final_layer: "Final Layer",
    context_windows: "Context Windows",
    context_length: "Context Length (f)",
    context_overlap: "Context Overlap (f)",
    evict_te_from_ram: "Evict TE from RAM",
    regen_pieces: "Hi-Res Pieces",
    small_first_steps: "Small First Steps",
  },
};

// ---------------------------------------------------------------------------
// Compact Collapsible DOM Panel on CraftyH3SamplerEngine
// ---------------------------------------------------------------------------
function attachSamplerEngineUI(node) {
  ensureStyles();
  if (node._craftyEngineAttached) return;
  node._craftyEngineAttached = true;

  const ENGINE_WIDGETS = [
    "steps", "sampler_name", "scheduler", "denoise", "video_shift", "audio_shift",
    "spark_mode", "spark_keep_percent", "spark_start_percent",
    "pure_clean_finish", "pure_finish_steps",
    "enable_hires_regen", "regen_target", "regen_clean_finish", "regen_refiner_lora",
    "regen_lora_strength", "regen_refine_start", "regen_refine_strength",
    "attention_backend", "headgroup_tuning", "head_groups", "block_input",
    "chunk_feed_forward", "chunk_tokens", "final_layer",
    "context_windows", "context_length", "context_overlap", "evict_te_from_ram", "regen_pieces", "small_first_steps",
  ];

  function getW(name) {
    return (node.widgets || []).find((x) => x.name === name);
  }
  function getV(name, fallback) {
    const w = getW(name);
    return w && w.value !== undefined && w.value !== null ? w.value : fallback;
  }
  function setV(name, val) {
    const w = getW(name);
    if (!w) return;
    w.value = val;
    if (typeof w.callback === "function") {
      try { w.callback(val); } catch {}
    }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  }
  function getOpts(name, fallback = []) {
    const w = getW(name);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length
      ? w.options.values
      : fallback;
  }
  function hideAllEngineWidgets() {
    for (const wn of ENGINE_WIDGETS) {
      hideLoraUnderlyingWidget(getW(wn));
    }
  }
  hideAllEngineWidgets();

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);
  root.addEventListener("change", () => renderEngineUI());
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  function mkField(labelText, inputEl, tip) {
    const wrap = document.createElement("div");
    wrap.className = "crafty-eng-field";
    if (tip) wrap.title = tip;
    const lbl = document.createElement("label");
    lbl.textContent = labelText;
    wrap.append(lbl, inputEl);
    return wrap;
  }

  function mkNum(min, max, step, tip) {
    const inp = document.createElement("input");
    inp.type = "number";
    inp.className = "crafty-dir-input";
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    if (tip) inp.title = tip;
    return inp;
  }

  function mkSelect(tip) {
    const sel = document.createElement("select");
    sel.className = "crafty-dir-select";
    if (tip) sel.title = tip;
    return sel;
  }

  function fillSelect(sel, options, currentVal) {
    sel.innerHTML = "";
    const cur = String(currentVal ?? "");
    const list = Array.isArray(options) ? [...options] : [];
    if (cur && !list.includes(cur)) list.unshift(cur);
    for (const item of list) {
      const opt = document.createElement("option");
      opt.value = item;
      opt.textContent = item;
      sel.appendChild(opt);
    }
    sel.value = cur;
  }

  // ── 1. Main Pass Card ────────────────────────────────────────────────────
  const mainSec = document.createElement("div");
  mainSec.className = "crafty-dir-sec";

  const mainHdr = document.createElement("div");
  mainHdr.className = "crafty-dir-sec-hdr";
  mainHdr.innerHTML = `<span>🎬 Pass 1 · Main Sampling</span>`;

  const mainRow1 = document.createElement("div");
  mainRow1.className = "crafty-eng-grid3";
  mainRow1.style.gridTemplateColumns = "0.55fr 1fr 1fr 1fr";
  const stepsInp = mkNum(1, 60, 1, "Pass 1 steps: 8 for TriPRISM / LightX2V Turbo-Fusion; 5–6 for SenseNova / LCM; 25–30 for base non-turbo.");
  const smallInp = mkNum(0, 59, 1, "How many of these steps run small first: at 864x480 for 1376x768. 4 of 8 saves about 40% of the draft's time (calculated). More than half makes faces soft, 0 is off.");
  const samplerSel = mkSelect("Pass 1 sampler: euler for TriPRISM & Turbo-Fusion; lcm for SenseNova; res_multistep for non-turbo base.");
  const schedSel = mkSelect("Noise schedule: simple for TriPRISM & Turbo-Fusion; beta57 for lcm / SenseNova.");
  mainRow1.append(
    mkField("Steps", stepsInp, stepsInp.title),
    mkField("Small first", smallInp, smallInp.title),
    mkField("Sampler", samplerSel, samplerSel.title),
    mkField("Scheduler", schedSel, schedSel.title)
  );

  const mainRow2 = document.createElement("div");
  mainRow2.className = "crafty-eng-grid3";
  const vShiftInp = mkNum(1, 30, 0.5, "MiniMax H3 video flow shift (12.0 = official sweet spot for Turbo-Fusion & TriPRISM).");
  const aShiftInp = mkNum(0.5, 15, 0.5, "MiniMax H3 audio flow shift (3.0 = official natural voice & ambient sync).");
  const denoiseInp = mkNum(0.05, 1.0, 0.05, "Pass 1 denoise (keep 1.0 for fresh generations and Continuity takes).");
  mainRow2.append(
    mkField("Video Shift", vShiftInp, vShiftInp.title),
    mkField("Audio Shift", aShiftInp, aShiftInp.title),
    mkField("Denoise", denoiseInp, denoiseInp.title)
  );

  const cleanBar = document.createElement("div");
  cleanBar.className = "crafty-scale-bar";
  const cleanLeft = document.createElement("div");
  cleanLeft.className = "crafty-scale-group";
  const cleanLbl = document.createElement("span");
  cleanLbl.className = "crafty-scale-lbl";
  cleanLbl.textContent = "✨ Pure Clean Finish";
  cleanLbl.title = "Runs the final N steps of Pass 1 on the Clean Base model (0 LoRAs). Strips LoRA grain and speeds up finishing steps.";
  const cleanPill = document.createElement("button");
  cleanPill.type = "button";
  cleanPill.className = "crafty-lora-pill on";
  cleanPill.title = cleanLbl.title;
  cleanLeft.append(cleanLbl, cleanPill);

  const cleanRight = document.createElement("div");
  cleanRight.className = "crafty-scale-group";
  const cleanStepsLbl = document.createElement("span");
  cleanStepsLbl.className = "crafty-scale-lbl";
  cleanStepsLbl.textContent = "Finish Steps";
  const cleanStepsInp = mkNum(1, 8, 1, "Final Pass 1 steps run on the Clean Base model (2 steps out of 8 is the sweet spot).");
  cleanStepsInp.style.width = "46px";
  cleanRight.append(cleanStepsLbl, cleanStepsInp);
  cleanBar.append(cleanLeft, cleanRight);

  mainSec.append(mainHdr, mainRow1, mainRow2, cleanBar);

  // ── 2. Spark-Attn Card ───────────────────────────────────────────────────
  const sparkSec = document.createElement("div");
  sparkSec.className = "crafty-dir-sec";
  const sparkHdr = document.createElement("div");
  sparkHdr.className = "crafty-dir-sec-hdr";
  sparkHdr.innerHTML = `<span>⚡ Spark-Attn (text & audio dense)</span>`;
  const sparkRow = document.createElement("div");
  sparkRow.style.cssText = "display:grid; grid-template-columns: 1.5fr 0.75fr 0.75fr; gap:5px;";
  const sparkModeSel = mkSelect("Block-Sparse Attention with text_and_audio sink protection. Turn Off for max-fidelity hero shots under ~55k tokens.");
  const sparkKeepInp = mkNum(5, 95, 1, "Percent of attention blocks kept dense on Pass 1 (25% = sweet spot; Pass 2 auto-caps <=15%).");
  const sparkStartInp = mkNum(0, 1, 0.05, "Pass 1 start point (0.20 keeps Step 1 100% dense so framing & identity lock cleanly).");
  sparkRow.append(
    mkField("Mode", sparkModeSel, sparkModeSel.title),
    mkField("Keep %", sparkKeepInp, sparkKeepInp.title),
    mkField("Start", sparkStartInp, sparkStartInp.title)
  );
  sparkSec.append(sparkHdr, sparkRow);

  // ── 3. Hi-Res Regen Card (Open-H3-Regenerate-2K, collapsible!) ───────────
  const regenSec = document.createElement("div");
  regenSec.className = "crafty-dir-sec";

  const regenHdr = document.createElement("div");
  regenHdr.className = "crafty-eng-drawer-hdr";
  const regenHdrLeft = document.createElement("div");
  regenHdrLeft.className = "crafty-eng-drawer-left";
  const regenArrow = document.createElement("span");
  regenArrow.textContent = "▸";
  const regenTitle = document.createElement("span");
  regenTitle.textContent = "🔍 Hi-Res Regen (Open-H3)";
  regenHdrLeft.append(regenArrow, regenTitle);

  const regenHdrRight = document.createElement("div");
  regenHdrRight.className = "crafty-eng-drawer-right";
  const regenSummary = document.createElement("span");
  regenSummary.className = "crafty-eng-badge";
  const regenPill = document.createElement("button");
  regenPill.type = "button";
  regenPill.className = "crafty-lora-pill off";
  regenPill.title = "Enable Pass 2 Open-H3-Regenerate-2K (unshifted 2-step Euler schedule, 0.000s instant bypass when OFF).";
  regenHdrRight.append(regenSummary, regenPill);
  regenHdr.append(regenHdrLeft, regenHdrRight);

  const regenBody = document.createElement("div");
  regenBody.style.cssText = "display:flex; flex-direction:column; gap:6px; padding-top:4px; border-top:1px solid #1e293b;";

  const regenRow1 = document.createElement("div");
  regenRow1.className = "crafty-scale-bar";
  const targetWrap = document.createElement("div");
  targetWrap.className = "crafty-scale-group";
  const targetLbl = document.createElement("span");
  targetLbl.className = "crafty-scale-lbl";
  targetLbl.textContent = "Target";
  const targetSeg = document.createElement("div");
  targetSeg.className = "crafty-seg";
  const targetTips = {
    Original: "Pure Open-H3-Regenerate-2K at exact draft resolution (zero latent upscaling!).",
    "1080p": "Resizes video latent to 1920x1088 before running Open-H3-Regenerate-2K.",
    "2K": "Resizes video latent to 2560x1440 before running Open-H3-Regenerate-2K.",
  };
  const targetBtns = {};
  for (const t of ["Original", "1080p", "2K"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = t;
    b.title = targetTips[t];
    targetBtns[t] = b;
    targetSeg.appendChild(b);
  }
  targetWrap.append(targetLbl, targetSeg);

  const regenCleanWrap = document.createElement("div");
  regenCleanWrap.className = "crafty-scale-group";
  const regenCleanLbl = document.createElement("span");
  regenCleanLbl.className = "crafty-scale-lbl";
  regenCleanLbl.textContent = "Regen Clean Finish";
  regenCleanLbl.title = "ON (recommended): runs Regen on Clean Base (0 Pass-1 LoRAs) + Regen LoRA only. OFF: keeps Pass-1 LoRAs active.";
  const regenCleanPill = document.createElement("button");
  regenCleanPill.type = "button";
  regenCleanPill.className = "crafty-lora-pill on";
  regenCleanPill.title = regenCleanLbl.title;
  regenCleanWrap.append(regenCleanLbl, regenCleanPill);
  regenRow1.append(targetWrap, regenCleanWrap);

  const regenRow2 = document.createElement("div");
  regenRow2.style.cssText = "display:grid; grid-template-columns: 1fr 74px; gap:5px;";
  const regenLoraSel = mkSelect("Native ComfyUI Open-H3-Regenerate-2K LoRA in ComfyUI/models/loras/ (default: open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors).");
  const regenStrInp = mkNum(0, 2, 0.05, "Regen LoRA strength (0.50 = Golden sweet spot; 1.00 = full upstream).");
  regenRow2.append(
    mkField("Regen LoRA", regenLoraSel, regenLoraSel.title),
    mkField("Strength", regenStrInp, regenStrInp.title)
  );

  const regenRow3 = document.createElement("div");
  regenRow3.className = "crafty-eng-grid3";
  const refineStartInp = mkNum(0, 0.9094, 0.01, "Open-H3-Regenerate-2K starting noise (2 unshifted Euler steps): 0.55 = tight composition lock; 0.70 = official 2-step; 0.0 = uses Tail Denoise on 3-step schedule.");
  const tailDenoiseInp = mkNum(0, 1, 0.01, "Fallback 3-step schedule tail denoise (only active when Refine Start = 0.0; ignored when Refine Start > 0).");
  const tailDenoiseWrap = mkField("Tail Denoise", tailDenoiseInp, tailDenoiseInp.title);
  const piecesSel = mkSelect("How the Hi-Res pass is cut, so that no piece is bigger than the draft was. Auto: 1080p in one picture, 2K in 4 blended tiles, long clips in windows. Whole picture: cut in time only, worth a try when a face sits right in the middle in 2K. Off: everything at once, for 24 GB cards.");
  regenRow3.append(
    mkField("Refine Start", refineStartInp, refineStartInp.title),
    tailDenoiseWrap,
    mkField("Pieces", piecesSel, piecesSel.title)
  );

  regenBody.append(regenRow1, regenRow2, regenRow3);
  regenSec.append(regenHdr, regenBody);

  // ── 4. Advanced · Attention, VRAM Chunking & Context Windows (collapsed!) ─
  const advSec = document.createElement("div");
  advSec.className = "crafty-dir-sec";

  const advHdr = document.createElement("div");
  advHdr.className = "crafty-eng-drawer-hdr";
  const advHdrLeft = document.createElement("div");
  advHdrLeft.className = "crafty-eng-drawer-left";
  const advArrow = document.createElement("span");
  advArrow.textContent = "▸";
  const advTitle = document.createElement("span");
  advTitle.textContent = "🛠️ Advanced · Chunking";
  advHdrLeft.append(advArrow, advTitle);
  const advBadge = document.createElement("span");
  advBadge.className = "crafty-eng-badge";
  advHdr.append(advHdrLeft, advBadge);

  const advBody = document.createElement("div");
  advBody.style.cssText = "display:none; flex-direction:column; gap:6px; padding-top:4px; border-top:1px solid #1e293b;";

  const advRow1 = document.createElement("div");
  advRow1.className = "crafty-eng-grid2";
  const attnSel = mkSelect("Dense attention backend: ComfyKitchen INT8 (fast on RTX 30/40/50) or PyTorch SDPA.");
  const qkvTuneSel = mkSelect("HeadGroupQKV activation VRAM chunking: auto (recommended), manual (uses dials below), or off.");
  advRow1.append(
    mkField("Attention Backend", attnSel, attnSel.title),
    mkField("HeadGroupQKV", qkvTuneSel, qkvTuneSel.title)
  );

  const manualQkvBox = document.createElement("div");
  manualQkvBox.style.cssText = "display:flex; flex-direction:column; gap:5px; padding:5px; border-radius:6px; background:#0b1019; border:1px solid #1e293b;";
  const qkvRow1 = document.createElement("div");
  qkvRow1.className = "crafty-eng-grid3";
  const hgInp = mkNum(1, 56, 1, "Manual head groups (divisors of 56: 2, 4, 7, 8, 14, 28, 56). Higher = less VRAM.");
  const chunkTokInp = mkNum(256, 262144, 256, "Token rows per chunk (~0.38 GB at 4096). Smaller = less VRAM.");
  const chunkFfPill = document.createElement("button");
  chunkFfPill.type = "button";
  chunkFfPill.className = "crafty-lora-pill on";
  chunkFfPill.style.height = "23px";
  chunkFfPill.title = "Chunk feed-forward MLP per token chunk to reduce peak VRAM.";
  qkvRow1.append(
    mkField("Head Groups", hgInp, hgInp.title),
    mkField("Chunk Tokens", chunkTokInp, chunkTokInp.title),
    mkField("Chunk FF", chunkFfPill, chunkFfPill.title)
  );
  const qkvRow2 = document.createElement("div");
  qkvRow2.className = "crafty-eng-grid2";
  const blockInSel = mkSelect("How attention input h is stored (release early = balanced; recompute = lowest VRAM).");
  const finalLayerSel = mkSelect("Final norm/output head chunking after last block.");
  qkvRow2.append(
    mkField("Block Input", blockInSel, blockInSel.title),
    mkField("Final Layer", finalLayerSel, finalLayerSel.title)
  );
  manualQkvBox.append(qkvRow1, qkvRow2);

  const ctxRow = document.createElement("div");
  ctxRow.className = "crafty-eng-grid3";
  const ctxModeSel = mkSelect("MiniMaxH3ContextWindows sliding-window chunking for very long clips (>10s). Off (default) renders the full Showrunner clip in one shot without slicing.");
  const ctxLenInp = mkNum(22, 16384, 17, "Sliding window chunk size (only used when Context Win is On / Auto >10s, NOT your clip duration! Showrunner Director sets clip duration). 124f = ~5.2s window.");
  const ctxOvInp = mkNum(5, 1024, 17, "Overlap between adjacent sliding windows (only used when Context Win is On / Auto >10s). 39f = ~1.6s overlap.");
  const ctxLenField = mkField("Win Chunk (f)", ctxLenInp, ctxLenInp.title);
  const ctxOvField = mkField("Win Overlap (f)", ctxOvInp, ctxOvInp.title);
  ctxRow.append(
    mkField("Context Win", ctxModeSel, ctxModeSel.title),
    ctxLenField,
    ctxOvField
  );

  const evictRow = document.createElement("div");
  evictRow.style.cssText = "display:flex; align-items:center; justify-content:space-between; gap:8px; padding-top:4px; border-top:1px solid #1e293b;";
  const evictLbl = document.createElement("span");
  evictLbl.style.cssText = "font-size:10px; color:#94a3b8;";
  evictLbl.textContent = "Evict TE from RAM before sampling";
  evictLbl.title = "Frees 9 GB (Qwen3.5-9B) or 18 GB (Qwen3-VL-32B) before H3 runs. Leave it on unless this PC has 64 GB of RAM or more.";
  const evictTePill = document.createElement("button");
  evictTePill.type = "button";
  evictTePill.className = "crafty-lora-pill off";
  evictTePill.style.height = "22px";
  evictTePill.title = evictLbl.title;
  evictRow.append(evictLbl, evictTePill);

  advBody.append(advRow1, manualQkvBox, ctxRow, evictRow);
  advSec.append(advHdr, advBody);

  root.append(mainSec, sparkSec, regenSec, advSec);

  let regenOpen = Boolean(getV("enable_hires_regen", false));
  let advOpen = false;

  function renderEngineUI() {
    stepsInp.value = String(getV("steps", 8));
    smallInp.value = String(getV("small_first_steps", 0));
    fillSelect(samplerSel, getOpts("sampler_name", ["euler", "lcm", "res_multistep"]), getV("sampler_name", "euler"));
    fillSelect(schedSel, getOpts("scheduler", ["simple", "beta57", "beta"]), getV("scheduler", "simple"));
    vShiftInp.value = String(getV("video_shift", 12.0));
    aShiftInp.value = String(getV("audio_shift", 3.0));
    denoiseInp.value = String(getV("denoise", 1.0));

    const pcfOn = Boolean(getV("pure_clean_finish", true));
    cleanPill.className = `crafty-lora-pill ${pcfOn ? "on" : "off"}`;
    cleanPill.textContent = pcfOn ? "ON" : "OFF";
    cleanStepsInp.value = String(getV("pure_finish_steps", 2));
    cleanStepsInp.disabled = !pcfOn;
    cleanRight.classList.toggle("crafty-eng-dimmed", !pcfOn);

    const spMode = String(getV("spark_mode", "Auto"));
    fillSelect(sparkModeSel, getOpts("spark_mode", ["Auto", "Pass 1 Only", "Both Passes", "Pass 2 (Regen) Only", "Off"]), spMode);
    sparkKeepInp.value = String(getV("spark_keep_percent", 25.0));
    sparkStartInp.value = String(getV("spark_start_percent", 0.2));
    const spOff = spMode === "Off";
    sparkKeepInp.disabled = spOff;
    sparkStartInp.disabled = spOff;

    const regOn = Boolean(getV("enable_hires_regen", false));
    regenPill.className = `crafty-lora-pill ${regOn ? "on" : "off"}`;
    regenPill.textContent = regOn ? "ON" : "OFF";
    const regTarget = String(getV("regen_target", "Original")).replace(" (1.0x)", "");
    const regClean = Boolean(getV("regen_clean_finish", true));
    const regStart = Number(getV("regen_refine_start", 0.55));
    regenSummary.textContent = regOn ? `${regTarget} · ${regClean ? "Clean" : "LoRAs"} · ${regStart.toFixed(2)}` : "0.000s bypass";
    regenArrow.textContent = regenOpen ? "▾" : "▸";
    regenBody.style.display = regenOpen ? "flex" : "none";
    regenBody.classList.toggle("crafty-eng-dimmed", !regOn);

    for (const [t, b] of Object.entries(targetBtns)) {
      b.classList.toggle("active", t === regTarget);
    }
    regenCleanPill.className = `crafty-lora-pill ${regClean ? "on" : "off"}`;
    regenCleanPill.textContent = regClean ? "ON" : "OFF";
    fillSelect(regenLoraSel, getOpts("regen_refiner_lora", ["None"]), getV("regen_refiner_lora", "None"));
    regenStrInp.value = String(getV("regen_lora_strength", 0.5));
    refineStartInp.value = String(regStart);
    tailDenoiseInp.value = String(getV("regen_refine_strength", 0.42));
    fillSelect(piecesSel, getOpts("regen_pieces", ["Auto", "Whole picture", "Off"]), getV("regen_pieces", "Auto"));
    tailDenoiseWrap.classList.toggle("crafty-eng-dimmed", regStart > 0.001);

    const attnVal = String(getV("attention_backend", "comfy kitchen attention"));
    const qkvVal = String(getV("headgroup_tuning", "auto"));
    const ctxVal = String(getV("context_windows", "Off"));
    fillSelect(attnSel, getOpts("attention_backend", ["comfy kitchen attention", "pytorch attention"]), attnVal);
    fillSelect(qkvTuneSel, getOpts("headgroup_tuning", ["auto", "manual", "off"]), qkvVal);
    hgInp.value = String(getV("head_groups", 7));
    chunkTokInp.value = String(getV("chunk_tokens", 4096));
    const cffOn = Boolean(getV("chunk_feed_forward", true));
    chunkFfPill.className = `crafty-lora-pill ${cffOn ? "on" : "off"}`;
    chunkFfPill.textContent = cffOn ? "ON" : "OFF";
    fillSelect(blockInSel, getOpts("block_input", ["release early", "recompute (lowest VRAM)", "keep (stock)"]), getV("block_input", "release early"));
    fillSelect(finalLayerSel, getOpts("final_layer", ["chunked norm (bit-exact)", "chunked norm + head (lowest VRAM)", "stock"]), getV("final_layer", "chunked norm (bit-exact)"));
    fillSelect(ctxModeSel, getOpts("context_windows", ["Off", "Auto (>10s)", "On"]), ctxVal);
    ctxLenInp.value = String(getV("context_length", 124));
    ctxOvInp.value = String(getV("context_overlap", 39));
    const ctxOff = ctxVal === "Off";
    ctxLenInp.disabled = ctxOff;
    ctxOvInp.disabled = ctxOff;
    ctxLenField.classList.toggle("crafty-eng-dimmed", ctxOff);
    ctxOvField.classList.toggle("crafty-eng-dimmed", ctxOff);

    const evictOn = Boolean(getV("evict_te_from_ram", true));
    evictTePill.className = `crafty-lora-pill ${evictOn ? "on" : "off"}`;
    evictTePill.textContent = evictOn ? "ON" : "OFF";

    const attnShort = attnVal.includes("kitchen") ? "CK INT8" : "PyTorch";
    const ctxShort = ctxOff ? "Ctx Off" : `Ctx ${ctxVal} (${ctxLenInp.value}f)`;
    advBadge.textContent = `${attnShort} · QKV ${qkvVal} · ${ctxShort}${evictOn ? "" : " · TE stays in RAM"}`;
    advArrow.textContent = advOpen ? "▾" : "▸";
    advBody.style.display = advOpen ? "flex" : "none";
    manualQkvBox.style.display = qkvVal === "manual" ? "flex" : "none";
  }

  // Event bindings
  stepsInp.onchange = () => setV("steps", Math.max(1, Math.min(60, Math.round(typed(stepsInp, 8)))));
  smallInp.onchange = () => {
    const most = getV("steps", 8) - 1 - (getV("pure_clean_finish", false) ? getV("pure_finish_steps", 2) : 0);
    setV("small_first_steps", Math.max(0, Math.min(most, Math.round(typed(smallInp, 0)))));
  };
  samplerSel.onchange = () => setV("sampler_name", samplerSel.value);
  schedSel.onchange = () => setV("scheduler", schedSel.value);
  vShiftInp.onchange = () => setV("video_shift", Math.max(1, Math.min(30, typed(vShiftInp, 12))));
  aShiftInp.onchange = () => setV("audio_shift", Math.max(0.5, Math.min(15, typed(aShiftInp, 3))));
  denoiseInp.onchange = () => setV("denoise", Math.max(0.05, Math.min(1, typed(denoiseInp, 1))));
  cleanPill.onclick = (e) => {
    e.stopPropagation();
    setV("pure_clean_finish", !Boolean(getV("pure_clean_finish", true)));
    renderEngineUI();
  };
  cleanStepsInp.onchange = () => setV("pure_finish_steps", Math.max(1, Math.min(8, Math.round(typed(cleanStepsInp, 2)))));

  sparkModeSel.onchange = () => { setV("spark_mode", sparkModeSel.value); renderEngineUI(); };
  sparkKeepInp.onchange = () => setV("spark_keep_percent", Math.max(5, Math.min(95, typed(sparkKeepInp, 25))));
  sparkStartInp.onchange = () => setV("spark_start_percent", Math.max(0, Math.min(1, Number(sparkStartInp.value) || 0)));

  regenPill.onclick = (e) => {
    e.stopPropagation();
    const next = !Boolean(getV("enable_hires_regen", false));
    setV("enable_hires_regen", next);
    regenOpen = next;
    renderEngineUI();
    fit();
  };
  regenHdr.onclick = (e) => {
    if (e.target === regenPill) return;
    e.stopPropagation();
    regenOpen = !regenOpen;
    renderEngineUI();
    fit();
  };
  for (const [t, b] of Object.entries(targetBtns)) {
    b.onclick = (e) => {
      e.stopPropagation();
      setV("regen_target", t);
      renderEngineUI();
    };
  }
  regenCleanPill.onclick = (e) => {
    e.stopPropagation();
    setV("regen_clean_finish", !Boolean(getV("regen_clean_finish", true)));
    renderEngineUI();
  };
  regenLoraSel.onchange = () => setV("regen_refiner_lora", regenLoraSel.value);
  regenStrInp.onchange = () => setV("regen_lora_strength", Math.max(0, Math.min(2, typed(regenStrInp, 0.5))));
  refineStartInp.onchange = () => {
    setV("regen_refine_start", Math.max(0, Math.min(0.9094, Number(refineStartInp.value) || 0)));
    renderEngineUI();
  };
  tailDenoiseInp.onchange = () => setV("regen_refine_strength", Math.max(0, Math.min(1, typed(tailDenoiseInp, 0.42))));
  piecesSel.onchange = () => setV("regen_pieces", piecesSel.value);

  advHdr.onclick = (e) => {
    e.stopPropagation();
    advOpen = !advOpen;
    renderEngineUI();
    fit();
  };
  attnSel.onchange = () => { setV("attention_backend", attnSel.value); renderEngineUI(); };
  qkvTuneSel.onchange = () => { setV("headgroup_tuning", qkvTuneSel.value); renderEngineUI(); fit(); };
  hgInp.onchange = () => setV("head_groups", Math.max(1, Math.min(56, Math.round(typed(hgInp, 7)))));
  chunkTokInp.onchange = () => setV("chunk_tokens", Math.max(256, Math.min(262144, Math.round(typed(chunkTokInp, 4096)))));
  chunkFfPill.onclick = (e) => {
    e.stopPropagation();
    setV("chunk_feed_forward", !Boolean(getV("chunk_feed_forward", true)));
    renderEngineUI();
  };
  blockInSel.onchange = () => setV("block_input", blockInSel.value);
  finalLayerSel.onchange = () => setV("final_layer", finalLayerSel.value);
  ctxModeSel.onchange = () => { setV("context_windows", ctxModeSel.value); renderEngineUI(); };
  ctxLenInp.onchange = () => setV("context_length", Math.max(22, Math.min(16384, Math.round(typed(ctxLenInp, 124)))));
  ctxOvInp.onchange = () => setV("context_overlap", Math.max(5, Math.min(1024, Math.round(typed(ctxOvInp, 39)))));
  evictTePill.onclick = (e) => {
    e.stopPropagation();
    setV("evict_te_from_ram", !Boolean(getV("evict_te_from_ram", true)));
    renderEngineUI();
  };

  node._craftyRender = renderEngineUI;
  node._craftySyncEngineUI = () => {
    hideAllEngineWidgets();
    regenOpen = Boolean(getV("enable_hires_regen", false));
    renderEngineUI();
    fit(true);
  };

  renderEngineUI();
  const fit = addPanel(node, "crafty_engine_ui", root, { width: 415, minWidth: 320 });
}

// ---------------------------------------------------------------------------
// House Style Panel #1: CraftyLivePreview (TAEH3 Looping Video + Noise-ogram)
// ---------------------------------------------------------------------------
function b64ToBlobUrl(b64, mime) {
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([arr], { type: mime }));
}

function findNodeByQualifiedId(rootGraph, qid) {
  if (!rootGraph || qid == null) return null;
  const parts = String(qid).split(":");
  let g = rootGraph;
  for (let i = 0; i < parts.length - 1; i++) {
    const pid = parseInt(parts[i], 10);
    if (!Number.isFinite(pid)) return null;
    const pn = g?.getNodeById?.(pid);
    if (!pn?.subgraph) return null;
    g = pn.subgraph;
  }
  const leaf = parseInt(parts[parts.length - 1], 10);
  return Number.isFinite(leaf) ? g?.getNodeById?.(leaf) || null : null;
}

function collectLivePreviewNodes(graph, out = []) {
  if (!graph || !Array.isArray(graph._nodes)) return out;
  for (const n of graph._nodes) {
    if (n && typeof n._craftyLivePreviewUpdate === "function") out.push(n);
    if (n && n.subgraph) collectLivePreviewNodes(n.subgraph, out);
  }
  return out;
}

if (api && typeof api.addEventListener === "function") {
  api.addEventListener("crafty_live_preview", (e) => {
    const data = e.detail;
    if (!data) return;
    let target = data.node_id != null ? findNodeByQualifiedId(app.graph, data.node_id) : null;
    if (!target || typeof target._craftyLivePreviewUpdate !== "function") {
      const all = collectLivePreviewNodes(app.graph);
      const leafId = data.node_id != null ? String(data.node_id).split(":").pop() : "";
      target =
        all.find((n) => String(n.id) === leafId) ||
        (all.length === 1 ? all[0] : null);
    }
    if (target && typeof target._craftyLivePreviewUpdate === "function") {
      target._craftyLivePreviewUpdate(data);
    }
  });
  api.addEventListener("crafty_step_progress", (e) => {
    const data = e.detail;
    if (!data) return;
    let target = data.node_id != null ? findNodeByQualifiedId(app.graph, data.node_id) : null;
    if (!target || typeof target._craftyStepProgressUpdate !== "function") {
      const all = collectLivePreviewNodes(app.graph);
      const leafId = data.node_id != null ? String(data.node_id).split(":").pop() : "";
      target =
        all.find((n) => String(n.id) === leafId) ||
        (all.length === 1 ? all[0] : null);
    }
    if (target && typeof target._craftyStepProgressUpdate === "function") {
      target._craftyStepProgressUpdate(data);
    }
  });
  // Nothing runs any more. After a stop the strip went on promising "42s left".
  api.addEventListener("status", ({ detail }) => {
    if (detail?.exec_info?.queue_remaining === 0) for (const n of collectLivePreviewNodes(app.graph)) n._craftyStepProgressEnd();
  });
}

function attachLivePreviewUI(node) {
  ensureStyles();
  if (node._craftyLivePreviewAttached) return;
  node._craftyLivePreviewAttached = true;

  const PREV_WIDGETS = [
    "tiny_vae", "max_resolution", "preview_frames", "preview_fps", "jpeg_quality", "suppress_default_preview",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  const getOpts = (n, fb = []) => {
    const w = getW(n);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length ? w.options.values : fb;
  };
  function hidePrevWidgets() {
    for (const wn of PREV_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
  }
  hidePrevWidgets();

  const root = document.createElement("div");
  root.className = "crafty-prev-root";
  keepKeys(root);
  root.addEventListener("change", () => renderPrevCfg());
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  // 1-line compact header bar
  const hdr = document.createElement("div");
  hdr.className = "crafty-eng-drawer-hdr";
  hdr.style.cursor = "default";

  const hdrLeft = document.createElement("div");
  hdrLeft.className = "crafty-eng-drawer-left";
  const stepBadge = document.createElement("span");
  stepBadge.className = "crafty-tok-pill";
  stepBadge.textContent = "Ready · TAEH3";
  stepBadge.title = "Live sampling progress across Pass 1, Pure Clean Finish, and Hi-Res Regen.";
  const metaBadge = document.createElement("span");
  metaBadge.className = "crafty-eng-badge";
  metaBadge.textContent = "idle";
  hdrLeft.append(stepBadge, metaBadge);

  const cfgBtn = document.createElement("button");
  cfgBtn.type = "button";
  cfgBtn.className = "crafty-sr-btn";
  cfgBtn.style.padding = "2px 7px";
  cfgBtn.textContent = "⚙️";
  cfgBtn.title = "Toggle preview settings (Tiny VAE, resolution, frames, FPS, quality)";

  hdr.append(hdrLeft, cfgBtn);

  // Collapsible settings drawer (closed by default so 90% of node is preview!)
  const cfgBox = document.createElement("div");
  cfgBox.className = "crafty-dir-sec";
  cfgBox.style.display = "none";

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }

  const taeSel = document.createElement("select");
  taeSel.className = "crafty-dir-select";
  const maxResInp = document.createElement("input");
  maxResInp.type = "number"; maxResInp.className = "crafty-dir-input"; maxResInp.step = "64"; maxResInp.min = "0"; maxResInp.max = "4096";
  const framesInp = document.createElement("input");
  framesInp.type = "number"; framesInp.className = "crafty-dir-input"; framesInp.step = "1"; framesInp.min = "1"; framesInp.max = "1024";
  const fpsInp = document.createElement("input");
  fpsInp.type = "number"; fpsInp.className = "crafty-dir-input"; fpsInp.step = "1"; fpsInp.min = "1"; fpsInp.max = "60";
  const qualInp = document.createElement("input");
  qualInp.type = "number"; qualInp.className = "crafty-dir-input"; qualInp.step = "1"; qualInp.min = "30"; qualInp.max = "100";
  const suppPill = document.createElement("button");
  suppPill.type = "button"; suppPill.className = "crafty-lora-pill on"; suppPill.style.height = "23px";

  const cfgRow1 = document.createElement("div");
  cfgRow1.style.cssText = "display:grid; grid-template-columns: 1.5fr 0.75fr 0.75fr; gap:5px;";
  cfgRow1.append(
    mkF("Tiny VAE", taeSel, "taeh3.safetensors in models/vae_approx/ for instant true-color video preview."),
    mkF("Max Res", maxResInp, "Max preview dimension in pixels (1024 recommended)."),
    mkF("Frames", framesInp, "Max frames decoded per step (1 = still frame; >1 = looping video).")
  );
  const cfgRow2 = document.createElement("div");
  cfgRow2.className = "crafty-eng-grid3";
  cfgRow2.append(
    mkF("FPS", fpsInp, "Frame rate of the film. The preview shows fewer pictures, each a bit longer, so it plays at the speed of the film."),
    mkF("Quality", qualInp, "Preview compression quality (30–100)."),
    mkF("Hide Default", suppPill, "Suppress ComfyUI's tiny built-in sampler thumbnail.")
  );
  cfgBox.append(cfgRow1, cfgRow2);

  // Thin live within-step DiT block progress strip (e.g. Block 24/50 · 48% · ~42s left)
  const blkWrap = document.createElement("div");
  blkWrap.style.cssText = "display:none; flex-direction:column; gap:3px; padding:2px 2px 3px;";
  const blkRow = document.createElement("div");
  blkRow.style.cssText = "display:flex; justify-content:space-between; align-items:center; font-size:10px; color:#94a3b8; font-family:ui-monospace,Consolas,monospace;";
  const blkLbl = document.createElement("span");
  const blkEta = document.createElement("span");
  blkRow.append(blkLbl, blkEta);
  const blkTrack = document.createElement("div");
  blkTrack.style.cssText = "width:100%; height:4px; background:#0f172a; border-radius:999px; overflow:hidden; border:1px solid #1e293b;";
  const blkFill = document.createElement("div");
  blkFill.style.cssText = "width:0%; height:100%; background:linear-gradient(90deg,#38bdf8,#818cf8); transition:width 0.2s ease;";
  blkTrack.appendChild(blkFill);
  blkWrap.append(blkRow, blkTrack);

  // Big crisp preview stage
  const stage = document.createElement("div");
  stage.className = "crafty-prev-stage";
  stage.innerHTML = `<div class="crafty-prev-placeholder">👁️ Live TAEH3 Preview<br><span style="font-size:10px;color:#475569;">Streams Pass 1, Pure Clean Finish &amp; Hi-Res Regen steps live.<br>Click to zoom once active.</span></div>`;

  // Compact bottom telemetry (Video Noise-ogram SVG + Audio Spectrogram, always pinned cleanly below stage)
  const telem = document.createElement("div");
  telem.className = "crafty-prev-telem";
  const graphSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  graphSvg.setAttribute("class", "crafty-prev-graph");
  graphSvg.setAttribute("viewBox", "0 0 320 34");
  graphSvg.setAttribute("preserveAspectRatio", "none");
  graphSvg.title = "Video Noise-ogram: cyan = per-step latent delta (Δ), amber = sigma (σ)";

  const specWrap = document.createElement("div");
  specWrap.className = "crafty-prev-spec-wrap";
  specWrap.title = "Live decoded 32 kHz audio spectrogram (when Audio VAE is wired)";
  const specLbl = document.createElement("span");
  specLbl.className = "crafty-prev-spec-lbl";
  specLbl.textContent = "Audio Spectrogram: waiting for step 1";
  const specImg = document.createElement("img");
  specImg.className = "crafty-prev-spec";
  specImg.title = "Live decoded audio spectrogram";
  specWrap.append(specLbl, specImg);

  telem.append(graphSvg, specWrap);
  root.append(hdr, blkWrap, cfgBox, stage, telem);

  let cfgOpen = false;
  let lastBlobUrl = null;
  let lastMediaType = "image";
  let lastCaption = "";
  let historyPts = [];
  let lastPassKey = "";

  function drawNoiseGraph() {
    if (!historyPts.length) {
      graphSvg.innerHTML = `<text x="6" y="21" fill="#475569" font-size="9" font-family="ui-monospace,Consolas,monospace">Noise-ogram (Δ cyan · σ amber): waiting for step 1</text>`;
      return;
    }
    const W = 320, H = 34, pad = 4;
    const n = historyPts.length;
    const deltas = historyPts.map((p) => p.delta).filter((v) => Number.isFinite(v));
    const sigmas = historyPts.map((p) => p.sigma).filter((v) => Number.isFinite(v));
    const maxD = Math.max(0.001, ...deltas);
    const maxS = Math.max(0.001, ...sigmas);
    const xAt = (i) => (n === 1 ? W * 0.5 : pad + (i / (n - 1)) * (W - pad * 2));
    const dPts = [];
    const sPts = [];
    historyPts.forEach((p, i) => {
      const x = xAt(i).toFixed(1);
      if (Number.isFinite(p.delta)) {
        const y = (H - pad - (p.delta / maxD) * (H - pad * 2)).toFixed(1);
        dPts.push(`${x},${y}`);
      }
      if (Number.isFinite(p.sigma)) {
        const y = (H - pad - (p.sigma / maxS) * (H - pad * 2)).toFixed(1);
        sPts.push(`${x},${y}`);
      }
    });
    const last = historyPts[n - 1];
    const lbl = `Δ ${Number.isFinite(last.delta) ? last.delta.toFixed(3) : "-"}  σ ${Number.isFinite(last.sigma) ? last.sigma.toFixed(3) : "-"}`;
    graphSvg.innerHTML =
      (sPts.length > 1 ? `<polyline fill="none" stroke="#f59e0b" stroke-width="1.4" opacity="0.8" points="${sPts.join(" ")}"/>` : "") +
      (dPts.length > 1 ? `<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="${dPts.join(" ")}"/>` : "") +
      `<text x="6" y="11" fill="#94a3b8" font-size="8.5" font-family="ui-monospace,Consolas,monospace">${lbl}</text>`;
  }

  function renderPrevCfg() {
    const opts = getOpts("tiny_vae", ["auto (Latent2RGB)", "taeh3.safetensors"]);
    const curTae = String(getV("tiny_vae", "taeh3.safetensors"));
    taeSel.innerHTML = "";
    const list = opts.includes(curTae) ? opts : [curTae, ...opts];
    for (const o of list) {
      const opt = document.createElement("option");
      opt.value = o; opt.textContent = o;
      taeSel.appendChild(opt);
    }
    taeSel.value = curTae;
    maxResInp.value = String(getV("max_resolution", 1024));
    framesInp.value = String(getV("preview_frames", 445));
    fpsInp.value = String(getV("preview_fps", 24));
    qualInp.value = String(getV("jpeg_quality", 80));
    const sup = Boolean(getV("suppress_default_preview", true));
    suppPill.className = `crafty-lora-pill ${sup ? "on" : "off"}`;
    suppPill.textContent = sup ? "ON" : "OFF";
    cfgBox.style.display = cfgOpen ? "flex" : "none";
    cfgBtn.classList.toggle("active", cfgOpen);
  }

  cfgBtn.onclick = (e) => {
    e.stopPropagation();
    cfgOpen = !cfgOpen;
    renderPrevCfg();
    fit();
  };
  taeSel.onchange = () => setV("tiny_vae", taeSel.value);
  maxResInp.onchange = () => setV("max_resolution", Math.max(0, Math.min(4096, Math.round(typed(maxResInp, 1024)))));
  framesInp.onchange = () => setV("preview_frames", Math.max(1, Math.min(1024, Math.round(typed(framesInp, 445)))));
  fpsInp.onchange = () => setV("preview_fps", Math.max(1, Math.min(60, Math.round(typed(fpsInp, 24)))));
  qualInp.onchange = () => setV("jpeg_quality", Math.max(30, Math.min(100, Math.round(typed(qualInp, 80)))));
  suppPill.onclick = (e) => {
    e.stopPropagation();
    setV("suppress_default_preview", !Boolean(getV("suppress_default_preview", true)));
    renderPrevCfg();
  };

  stage.onclick = (e) => {
    e.stopPropagation();
    if (lastBlobUrl) openMediaLightbox(lastBlobUrl, lastMediaType, lastCaption);
  };

  node._craftyStepProgressUpdate = (data) => {
    const pct = Math.max(0, Math.min(100, Number(data.pct) || 0));
    const blk = Number(data.block) || 0;
    const totB = Number(data.total_blocks) || 50;
    const passTag = data.pass_label ? `${data.pass_label} · ` : "";
    blkWrap.style.display = "flex";
    blkFill.style.width = `${pct}%`;
    blkLbl.textContent = `${passTag}Step ${data.step || 1}/${data.total || "?"} · Block ${blk}/${totB} (${pct}%)`;
    if (Number.isFinite(data.eta_s) && data.eta_s > 0) {
      blkEta.textContent = data.eta_s >= 90 ? `~${(data.eta_s / 60).toFixed(1)}m left` : `~${Math.round(data.eta_s)}s left`;
    } else if (blk >= totB) {
      blkEta.textContent = "decoding step…";
    } else {
      blkEta.textContent = `${Number(data.elapsed_s || 0).toFixed(0)}s`;
    }
  };

  node._craftyStepProgressEnd = () => { blkWrap.style.display = "none"; };

  node._craftyLivePreviewUpdate = (data) => {
    if (Number(data.step) >= Number(data.total)) {
      blkFill.style.width = "100%";
      blkEta.textContent = "pass done";
    }
    const passTag = data.pass_label ? `${data.pass_label} · ` : "";
    const stepStr = `${passTag}Step ${data.step}/${data.total}`;
    const secStr = Number.isFinite(data.step_ms) ? `${(data.step_ms / 1000).toFixed(1)}s` : "";
    stepBadge.textContent = stepStr;
    metaBadge.textContent = `${data.w || "?"}×${data.h || "?"}${secStr ? ` · ${secStr}` : ""}${data.audio ? " · 🔊" : ""}`;
    lastCaption = `${stepStr} (${metaBadge.textContent})`;

    // Reset graph when a brand-new pass/batch starts at step 1 (but keep Pass 1 -> Pure Clean Finish continuous!)
    const pk = data.pass_label === "Hi-Res Regen" ? "regen" : "p1";
    const isFreshStart =
      data.step <= 1 ||
      (pk !== lastPassKey && data.pass_label !== "Pure Clean Finish");
    if (isFreshStart) {
      historyPts = [];
      if (!data.audio_spec) {
        specImg.style.display = "none";
        specLbl.style.display = "inline";
        specLbl.textContent = data.audio ? "Audio Spectrogram: decoding..." : "Audio Spectrogram: connect Audio VAE";
      }
    }
    lastPassKey = pk;
    historyPts.push({ step: data.step, delta: data.delta, sigma: data.sigma });
    drawNoiseGraph();

    if (data.audio_spec) {
      specImg.src = `data:image/png;base64,${data.audio_spec}`;
      specImg.style.display = "block";
      specLbl.style.display = "none";
    }

    if (data.image && data.mime) {
      const nextUrl = b64ToBlobUrl(data.image, data.mime);
      const oldUrl = lastBlobUrl;
      const player = stage.querySelector("video");
      lastBlobUrl = nextUrl;
      stage.innerHTML = "";
      if (String(data.mime).startsWith("video/")) {
        lastMediaType = "video";
        const vid = document.createElement("video");
        vid.src = nextUrl;
        vid.autoplay = true;
        vid.loop = true;
        vid.muted = player ? player.muted : true;  // sound that you switched on stays on with the next step
        if (player) vid.volume = player.volume;
        vid.controls = true;
        vid.playsInline = true;
        stage.appendChild(vid);
        vid.play().catch(() => {});
      } else {
        lastMediaType = "image";
        const img = document.createElement("img");
        img.src = nextUrl;
        stage.appendChild(img);
      }
      if (oldUrl) setTimeout(() => URL.revokeObjectURL(oldUrl), 2500);
    }
  };

  node._craftyRender = renderPrevCfg;
  node._craftySyncLivePreviewUI = () => {
    hidePrevWidgets();
    renderPrevCfg();
    fit(true);
  };

  renderPrevCfg();
  drawNoiseGraph();
  const fit = addPanel(node, "crafty_live_preview_ui", root, { width: 420, minWidth: 300, height: 480 });
}

// ---------------------------------------------------------------------------
// House Style Panel #2: CraftyTextEncoderLoader (+ Plato's Key)
// ---------------------------------------------------------------------------
function attachTextEncoderUI(node) {
  ensureStyles();
  if (node._craftyTEAttached) return;
  node._craftyTEAttached = true;

  const TE_WIDGETS = [
    "clip_name", "clip_type", "enable_platos_key", "platos_key_file", "enable_vision_key", "key_strength", "device", "reference_size",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  const getOpts = (n, fb = []) => {
    const w = getW(n);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length ? w.options.values : fb;
  };
  function hideTEWidgets() {
    for (const wn of TE_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
  }
  hideTEWidgets();

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);
  root.addEventListener("change", () => renderTE());
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }
  function fillSel(sel, opts, cur) {
    sel.innerHTML = "";
    const c = String(cur ?? "");
    const list = opts.includes(c) ? opts : (c ? [c, ...opts] : opts);
    for (const o of list) {
      const opt = document.createElement("option");
      opt.value = o; opt.textContent = o;
      sel.appendChild(opt);
    }
    sel.value = c;
  }

  const sec = document.createElement("div");
  sec.className = "crafty-dir-sec";

  const encSel = document.createElement("select");
  encSel.className = "crafty-dir-select";
  const typeSel = document.createElement("select");
  typeSel.className = "crafty-dir-select";
  const devSel = document.createElement("select");
  devSel.className = "crafty-dir-select";
  const refSel = document.createElement("select");
  refSel.className = "crafty-dir-select";

  const row1 = mkF("Text Encoder", encSel, "Text encoder from ComfyUI/models/text_encoders/ (Qwen3.5-9B Heretic + Plato's Key ON, or stock Qwen3-VL-32B + Plato's Key OFF).");
  const row2 = document.createElement("div");
  row2.className = "crafty-eng-grid3";
  row2.append(
    mkF("CLIP Type", typeSel, "Target architecture CLIP type (keep 'minimax' for MiniMax H3)."),
    mkF("Device", devSel, "Keep 'default' with --enable-dynamic-vram."),
    mkF("Reference Size", refSel, "How large this encoder sees your references. H3 itself always gets them at full size.\nauto = pictures as large as H3 reads them, which faces need. Clips at 512 px with Plato's Key, and at full size with the 32B.\nSmaller saves tokens in every step: a picture at 1376 x 768 costs 1,032, and 144 at 512 px.")
  );

  const pkBar = document.createElement("div");
  pkBar.className = "crafty-scale-bar";
  const pkGrp = document.createElement("div");
  pkGrp.className = "crafty-scale-group";
  const pkLbl = document.createElement("span");
  pkLbl.className = "crafty-scale-lbl"; pkLbl.textContent = "Plato's Key";
  const pkPill = document.createElement("button");
  pkPill.type = "button"; pkPill.className = "crafty-lora-pill on";
  pkPill.title = "ON for Qwen3.5-9B with MiniMax H3. OFF for stock Qwen3-VL-32B (auto-skips if you forget!).";
  pkGrp.append(pkLbl, pkPill);

  const visGrp = document.createElement("div");
  visGrp.className = "crafty-scale-group";
  const visLbl = document.createElement("span");
  visLbl.className = "crafty-scale-lbl"; visLbl.textContent = "Vision";
  const visPill = document.createElement("button");
  visPill.type = "button"; visPill.className = "crafty-lora-pill on";
  visPill.title = "Patch the Vision projection too (required for REF2VA cast images/videos with Qwen3.5-9B).";
  visGrp.append(visLbl, visPill);

  const strGrp = document.createElement("div");
  strGrp.className = "crafty-scale-group";
  const strLbl = document.createElement("span");
  strLbl.className = "crafty-scale-lbl"; strLbl.textContent = "Str";
  const strInp = document.createElement("input");
  strInp.type = "number"; strInp.className = "crafty-dir-input";
  strInp.style.width = "50px"; strInp.min = "0"; strInp.max = "2"; strInp.step = "0.05";
  strInp.title = "Plato's Key adapter strength (1.0 recommended).";
  strGrp.append(strLbl, strInp);

  pkBar.append(pkGrp, visGrp, strGrp);

  const pkSel = document.createElement("select");
  pkSel.className = "crafty-dir-select";
  const pkFileWrap = mkF("Key Projection File (clip_projections/)", pkSel, "Plato's Key projection file in ComfyUI/models/clip_projections/.");

  sec.append(row1, row2, pkBar, pkFileWrap);
  root.appendChild(sec);

  function renderTE() {
    const enc = String(getV("clip_name", ""));
    fillSel(encSel, getOpts("clip_name", [enc]), enc);
    fillSel(typeSel, getOpts("clip_type", ["minimax"]), getV("clip_type", "minimax"));
    fillSel(devSel, getOpts("device", ["default", "cpu"]), getV("device", "default"));
    fillSel(refSel, getOpts("reference_size", ["auto"]), getV("reference_size", "auto"));
    const pkOn = Boolean(getV("enable_platos_key", true));
    const visOn = Boolean(getV("enable_vision_key", true));
    const is32b = enc.toLowerCase().includes("32b") || (enc.toLowerCase().includes("qwen3vl") && !enc.toLowerCase().includes("9b"));
    pkPill.className = `crafty-lora-pill ${pkOn && !is32b ? "on" : "off"}`;
    pkPill.textContent = is32b ? "AUTO-OFF" : (pkOn ? "ON" : "OFF");
    visPill.className = `crafty-lora-pill ${visOn && pkOn && !is32b ? "on" : "off"}`;
    visPill.textContent = visOn ? "ON" : "OFF";
    strInp.value = String(getV("key_strength", 1.0));
    fillSel(pkSel, getOpts("platos_key_file", ["None"]), getV("platos_key_file", "None"));
    const dimPk = !pkOn || is32b;
    pkFileWrap.classList.toggle("crafty-eng-dimmed", dimPk);
    visGrp.classList.toggle("crafty-eng-dimmed", dimPk);
    strGrp.classList.toggle("crafty-eng-dimmed", dimPk);
  }

  encSel.onchange = () => { setV("clip_name", encSel.value); renderTE(); };
  typeSel.onchange = () => setV("clip_type", typeSel.value);
  devSel.onchange = () => setV("device", devSel.value);
  refSel.onchange = () => setV("reference_size", refSel.value);
  pkPill.onclick = (e) => { e.stopPropagation(); setV("enable_platos_key", !Boolean(getV("enable_platos_key", true))); renderTE(); };
  visPill.onclick = (e) => { e.stopPropagation(); setV("enable_vision_key", !Boolean(getV("enable_vision_key", true))); renderTE(); };
  strInp.onchange = () => setV("key_strength", Math.max(0, Math.min(2, typed(strInp, 1.0))));
  pkSel.onchange = () => setV("platos_key_file", pkSel.value);

  node._craftyRender = renderTE;
  node._craftySyncTEUI = () => {
    hideTEWidgets();
    renderTE();
    fit(true);
  };
  renderTE();
  const fit = addPanel(node, "crafty_te_ui", root, { width: 415, minWidth: 320 });
}

// ---------------------------------------------------------------------------
// House Style Panel #3: CraftySeedControl (Ultra-Compact 1-Row Bar)
// ---------------------------------------------------------------------------
function attachSeedControlUI(node) {
  ensureStyles();
  if (node._craftySeedAttached) return;
  node._craftySeedAttached = true;

  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  function hideSeedWidgets() {
    for (const w of node.widgets || []) {
      if (w && (w.name === "seed" || w.name === "mode" || w.name === "control_after_generate")) {
        hideLoraUnderlyingWidget(w);
      }
      // ComfyUI's own switch would change the seed after every run, also while this panel says Fixed.
      if (w && w.name === "control_after_generate") w.value = "fixed";
    }
  }
  hideSeedWidgets();

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);

  const row = document.createElement("div");
  row.style.cssText = "display:flex; align-items:center; gap:6px;";

  const seedInp = document.createElement("input");
  seedInp.type = "number";
  seedInp.className = "crafty-dir-input";
  seedInp.style.cssText = "flex:1; min-width:0; font-family:ui-monospace,Consolas,monospace; color:#38bdf8; font-weight:700;";
  seedInp.title = "The noise seed. Type one to keep it. With Random, this is the one of the last run.";

  const rollBtn = document.createElement("button");
  rollBtn.type = "button";
  rollBtn.className = "crafty-sr-btn";
  rollBtn.textContent = "🎲";
  rollBtn.title = "Roll a new seed now, and keep it";

  const seg = document.createElement("div");
  seg.className = "crafty-seg";
  const btnFix = document.createElement("button");
  btnFix.type = "button"; btnFix.textContent = "Fixed";
  btnFix.title = "Keep this exact seed, to repeat a take or to A/B prompt, LoRA, or shift tweaks.";
  const btnRnd = document.createElement("button");
  btnRnd.type = "button"; btnRnd.textContent = "Random";
  btnRnd.title = "A fresh seed for every run. The box shows it, so Fixed repeats that run.";
  seg.append(btnFix, btnRnd);

  row.append(seedInp, rollBtn, seg);
  root.appendChild(row);

  function renderSeed() {
    const sw = getW("seed");
    const mw = getW("mode");
    seedInp.value = String(sw?.value ?? 42);
    const m = String(mw?.value ?? "randomize");
    btnFix.classList.toggle("active", m === "fixed");
    btnRnd.classList.toggle("active", m !== "fixed");
  }
  function setSeed(val) {
    const sw = getW("seed");
    if (sw) { sw.value = val; if (sw.callback) try { sw.callback(val); } catch {} }
    renderSeed();
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  }
  function setMode(m) {
    const mw = getW("mode");
    if (mw) { mw.value = m; if (mw.callback) try { mw.callback(m); } catch {} }
    renderSeed();
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  }

  const roll = () => Math.floor(Math.random() * 900719925474000);
  // A seed that you choose is the one the next run gets
  const keepSeed = (val) => { setSeed(val); setMode("fixed"); };
  seedInp.onchange = () => {
    if (seedInp.value.trim()) keepSeed(Math.max(0, Math.floor(Number(seedInp.value) || 0)));
    else renderSeed();
  };
  rollBtn.onclick = (e) => { e.stopPropagation(); keepSeed(roll()); };
  btnFix.onclick = (e) => { e.stopPropagation(); setMode("fixed"); };
  btnRnd.onclick = (e) => { e.stopPropagation(); setMode("randomize"); };

  node._craftySyncSeedUI = () => {
    hideSeedWidgets();
    renderSeed();
    fit(true);
  };
  node._craftySeedUsed = (seed) => {
    if (getW("mode")?.value !== "fixed" && document.activeElement !== seedInp) setSeed(seed);
  };
  // Random rolls here, right before ComfyUI builds the prompt. So the box, the prompt in the history and the workflow
  // saved with a run hold the seed that was used. Python still rolls for prompts that do not come from this page.
  const seedW = getW("seed"), modeW = getW("mode");
  let rolled = false;
  if (seedW && modeW) {
    seedW.beforeQueued = () => {
      const active = !node.mode && !(node.inputs || []).some((i) => i.link != null);
      rolled = active && modeW.value !== "fixed";
      if (rolled) setSeed(roll());
    };
    modeW.serializeValue = () => {
      const sent = rolled ? "fixed" : modeW.value;
      rolled = false;  // an export of the workflow later on is not a run
      return sent;
    };
  }
  renderSeed();
  const fit = addPanel(node, "crafty_seed_ui", root, { width: 415, minWidth: 300 });
}

// ---------------------------------------------------------------------------
// House Style Panel #4: CraftyVideoCombine (Compact Settings + Inline Player)
// ---------------------------------------------------------------------------
/** The film of the last run, also when that ended in another workflow tab or while the page was closed. Nobody tells the
    node then, and it went on showing the film before that one. ComfyUI's list of jobs knows the newest. */
async function showNewestFilm(node) {
  await null;  // the node gets its place in the workflow first
  const shown = node.properties?._craftyLastVideo;
  if (!node._craftySent && !shown) return;
  try {
    const query = new URLSearchParams({ workflow_id: node.graph.rootGraph.id, status: "completed", limit: 1 });
    const { jobs } = await (await api.fetchApi(`/jobs?${query}`)).json();
    const job = await (await api.fetchApi(`/jobs/${jobs[0].id}`)).text();
    // A file that was copied by hand has the same id, but a run of the other one did not start from the film shown here
    if (!node._craftySent && !job.includes(JSON.stringify(shown.filename))) return;
    const mine = Object.entries(JSON.parse(job).outputs).find(([id]) => id.split(":").pop() === String(node.id));
    const film = mine?.[1].gifs?.[0];
    if (film && (film.filename !== shown?.filename || film.subfolder !== shown?.subfolder)) node._craftySetVideoPreview(film);
  } catch {}  // an older ComfyUI has no such list
}

// %date:yyyy-MM-dd% becomes the date, as in ComfyUI's own save nodes. Older versions have it in the same place.
function fillInDates(w) {
  if (w) w.serializeValue = () => window.comfyAPI?.utils?.applyTextReplacements?.(app, String(w.value)) ?? w.value;
}

function attachVideoCombineHouseUI(node) {
  ensureStyles();
  if (node._craftyVideoPreviewAttached) return;
  node._craftyVideoPreviewAttached = true;
  whenRunEnds(node, () => showNewestFilm(node));

  const SAVE_WIDGETS = [
    "frame_rate", "codec", "quality", "filename_prefix",
    "save_first_frame", "save_last_frame", "trim_leading_frames", "unload_after_save",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  const getOpts = (n, fb = []) => {
    const w = getW(n);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length ? w.options.values : fb;
  };
  function hideSaveWidgets() {
    for (const wn of SAVE_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
  }
  hideSaveWidgets();

  const root = document.createElement("div");
  root.className = "crafty-save-root";
  keepKeys(root);
  root.addEventListener("change", () => renderSaveUI());
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }

  const ctrlSec = document.createElement("div");
  ctrlSec.className = "crafty-dir-sec";
  ctrlSec.style.flexShrink = "0";

  const codecSel = document.createElement("select");
  codecSel.className = "crafty-dir-select";
  const qpInp = document.createElement("input");
  qpInp.type = "number"; qpInp.className = "crafty-dir-input"; qpInp.min = "0"; qpInp.max = "40"; qpInp.step = "1";

  const row1 = document.createElement("div");
  row1.style.cssText = "display:grid; grid-template-columns: 1fr 64px; gap:5px;";
  row1.append(
    mkF("Video Codec", codecSel, "AV1 (10-bit NVENC) needs an RTX 40 or 50 and plays in Chrome, Edge and Firefox. H.265 plays on phones and TVs and opens in more editors."),
    mkF("QP", qpInp, "Quality (lower = sharper): 10 = archival master, 16–20 = compact web, 0 = lossless.")
  );

  const prefixInp = document.createElement("input");
  prefixInp.type = "text"; prefixInp.className = "crafty-dir-input";
  const row2 = mkF("Output Prefix (ComfyUI/output/)", prefixInp, "Subfolder + filename prefix inside ComfyUI/output/ (subfolders auto-create). %date:yyyy-MM-dd% becomes the date.");
  const prefixW = getW("filename_prefix");
  fillInDates(prefixW);
  if (prefixW) prefixW.beforeQueued = () => { node._craftySent = true; };  // see showNewestFilm

  const pillRow = document.createElement("div");
  pillRow.className = "crafty-scale-bar";
  const pillLeft = document.createElement("div");
  pillLeft.className = "crafty-scale-group";

  const firstPill = document.createElement("button");
  firstPill.type = "button"; firstPill.className = "crafty-lora-pill on";
  firstPill.title = "Save the first clean frame as a PNG alongside the MP4.";
  const lastPill = document.createElement("button");
  lastPill.type = "button"; lastPill.className = "crafty-lora-pill on";
  lastPill.title = "Save the last frame as a PNG for FL2VA / Vision QC handoff.";
  const unloadPill = document.createElement("button");
  unloadPill.type = "button"; unloadPill.className = "crafty-lora-pill off";
  unloadPill.title = "Flush ComfyUI GPU/CPU model caches right after saving to reclaim maximum RAM & VRAM.";
  pillLeft.append(firstPill, lastPill, unloadPill);

  const advBtn = document.createElement("button");
  advBtn.type = "button"; advBtn.className = "crafty-sr-btn"; advBtn.style.padding = "2px 7px";
  advBtn.textContent = "⚙️";
  advBtn.title = "Toggle FPS fallback & manual Trim Leading Frames";
  pillRow.append(pillLeft, advBtn);

  const extraRow = document.createElement("div");
  extraRow.className = "crafty-eng-grid2";
  extraRow.style.display = "none";
  const fpsInp = document.createElement("input");
  fpsInp.type = "number"; fpsInp.className = "crafty-dir-input"; fpsInp.min = "1"; fpsInp.max = "240"; fpsInp.step = "0.5";
  const trimInp = document.createElement("input");
  trimInp.type = "number"; trimInp.className = "crafty-dir-input"; trimInp.min = "0"; trimInp.max = "1000"; trimInp.step = "1";
  extraRow.append(
    mkF("FPS (linked from Director)", fpsInp, "Output FPS. Showrunner Director sets it when linked."),
    mkF("Trim Leading Frames", trimInp, "Manual leading trim (keep 0 for automatic Continuity overlap trimming).")
  );

  ctrlSec.append(row1, row2, pillRow, extraRow);

  // Big flexible inline saved-video stage
  const stage = document.createElement("div");
  stage.className = "crafty-save-stage";
  stage.innerHTML = `<div class="crafty-prev-placeholder">💾 Saved Output Preview<br><span style="font-size:10px;color:#475569;">Your finished 10-bit NVENC video plays right here when done.</span></div>`;

  const bar = document.createElement("div");
  bar.className = "crafty-vid-bar";
  bar.style.display = "none";
  const fnameEl = document.createElement("span");
  fnameEl.className = "crafty-vid-fname";
  const openLink = document.createElement("a");
  openLink.className = "crafty-vid-link"; openLink.target = "_blank"; openLink.rel = "noopener"; openLink.textContent = "Open ↗";
  const dlLink = document.createElement("a");
  dlLink.className = "crafty-vid-link"; dlLink.textContent = "⬇ Save";
  bar.append(fnameEl, openLink, dlLink);

  root.append(ctrlSec, stage, bar);

  let advOpen = false;
  function renderSaveUI() {
    const opts = getOpts("codec", ["H.265 (HEVC 10-bit NVENC)", "AV1 (10-bit NVENC)"]);
    const cur = String(getV("codec", opts[0]));
    codecSel.innerHTML = "";
    for (const o of (opts.includes(cur) ? opts : [cur, ...opts])) {
      const opt = document.createElement("option");
      opt.value = o; opt.textContent = o;
      codecSel.appendChild(opt);
    }
    codecSel.value = cur;
    qpInp.value = String(getV("quality", 10));
    if (document.activeElement !== prefixInp) prefixInp.value = String(getV("filename_prefix", "Crafty/Showrunner/video"));
    const fOn = Boolean(getV("save_first_frame", true));
    const lOn = Boolean(getV("save_last_frame", true));
    const uOn = Boolean(getV("unload_after_save", false));
    firstPill.className = `crafty-lora-pill ${fOn ? "on" : "off"}`;
    firstPill.textContent = `1st PNG: ${fOn ? "ON" : "OFF"}`;
    lastPill.className = `crafty-lora-pill ${lOn ? "on" : "off"}`;
    lastPill.textContent = `Last PNG: ${lOn ? "ON" : "OFF"}`;
    unloadPill.className = `crafty-lora-pill ${uOn ? "on" : "off"}`;
    unloadPill.textContent = `🧹 Unload: ${uOn ? "ON" : "OFF"}`;
    fpsInp.value = String(getV("frame_rate", 24.0));
    trimInp.value = String(getV("trim_leading_frames", 0));
    const fpsLinked = Boolean((node.inputs || []).find((i) => i.name === "frame_rate" && i.link != null));
    fpsInp.disabled = fpsLinked;
    extraRow.style.display = advOpen ? "grid" : "none";
    advBtn.classList.toggle("active", advOpen);
  }

  codecSel.onchange = () => setV("codec", codecSel.value);
  qpInp.onchange = () => setV("quality", Math.max(0, Math.min(40, Math.round(typed(qpInp, 10)))));
  prefixInp.onchange = () => setV("filename_prefix", prefixInp.value.trim() || "Crafty/Showrunner/video");
  firstPill.onclick = (e) => { e.stopPropagation(); setV("save_first_frame", !Boolean(getV("save_first_frame", true))); renderSaveUI(); };
  lastPill.onclick = (e) => { e.stopPropagation(); setV("save_last_frame", !Boolean(getV("save_last_frame", true))); renderSaveUI(); };
  unloadPill.onclick = (e) => { e.stopPropagation(); setV("unload_after_save", !Boolean(getV("unload_after_save", false))); renderSaveUI(); };
  advBtn.onclick = (e) => { e.stopPropagation(); advOpen = !advOpen; renderSaveUI(); fit(); };
  fpsInp.onchange = () => setV("frame_rate", Math.max(1, Math.min(240, typed(fpsInp, 24.0))));
  trimInp.onchange = () => setV("trim_leading_frames", Math.max(0, Math.min(1000, Math.round(Number(trimInp.value) || 0))));

  node._craftySetVideoPreview = (info) => {
    if (!info || !info.filename) return;
    const url = buildComfyViewUrl(info);
    if (!url) return;
    stage.innerHTML = "";
    const fmt = String(info.format || "video/mp4").toLowerCase();
    if (fmt.startsWith("image/")) {
      const img = document.createElement("img");
      img.src = url;
      img.onclick = () => openMediaLightbox(url, "image", info.filename);
      stage.appendChild(img);
    } else {
      const vid = document.createElement("video");
      vid.src = url; vid.controls = true; vid.autoplay = true; vid.loop = true; vid.muted = true; vid.playsInline = true;
      vid.onerror = () => {
        if (vid.parentNode) stage.innerHTML = `<div class="crafty-prev-placeholder">This browser cannot play the film, or the file was moved.<br><span style="font-size:10px;color:#475569;">With "⬇ Save" you get it for your own player. H.264 plays in every browser.</span></div>`;
      };
      stage.appendChild(vid);
      vid.play().catch(() => {});
    }
    const relLabel = info.subfolder ? `${info.subfolder}/${info.filename}` : info.filename;
    fnameEl.textContent = relLabel;
    fnameEl.title = relLabel;
    openLink.href = url;
    dlLink.href = url;
    dlLink.download = info.filename;
    bar.style.display = "flex";
    fit();
    node.properties = node.properties || {};
    node.properties._craftyLastVideo = {
      filename: info.filename, subfolder: info.subfolder || "", type: info.type || "output", format: info.format || "video/mp4",
    };
  };

  node._craftySyncSaveUI = () => {
    hideSaveWidgets();
    renderSaveUI();
    fit(true);
  };

  renderSaveUI();
  const fit = addPanel(node, "crafty_save_ui", root, { width: 415, minWidth: 300, height: 560 });
}

// ---------------------------------------------------------------------------
// House Style Panel #5: CraftyMediaLoader (10-bit Video / Vault + Range Trim)
// ---------------------------------------------------------------------------
function attachMediaLoaderUI(node) {
  ensureStyles();
  if (node._craftyMediaLoaderAttached) return;
  node._craftyMediaLoaderAttached = true;

  const ML_WIDGETS = [
    "source_mode", "video_path", "continuity_session", "continuity_clip",
    "start_seconds", "duration_seconds", "force_fps",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  function hideMLWidgets() {
    for (const wn of ML_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
  }
  hideMLWidgets();

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }

  const srcSec = document.createElement("div");
  srcSec.className = "crafty-dir-sec";

  const modeBar = document.createElement("div");
  modeBar.className = "crafty-scale-bar";
  const modeLbl = document.createElement("span");
  modeLbl.className = "crafty-scale-lbl";
  modeLbl.textContent = "Source";
  const modeSeg = document.createElement("div");
  modeSeg.className = "crafty-seg";
  const btnFile = document.createElement("button");
  btnFile.type = "button"; btnFile.textContent = "Video File";
  btnFile.title = "Load any .mp4/.mkv from output/ or input/ (10-bit preserved into float32!).";
  const btnVault = document.createElement("button");
  btnVault.type = "button"; btnVault.textContent = "Continuity Vault";
  btnVault.title = "Load a lossless AV latent checkpoint directly from the Continuity Vault (requires Video VAE).";
  modeSeg.append(btnFile, btnVault);
  modeBar.append(modeLbl, modeSeg);

  // File picker area
  const fileBox = document.createElement("div");
  fileBox.style.cssText = "display:flex; flex-direction:column; gap:5px;";
  const vidPickRow = document.createElement("div");
  vidPickRow.className = "crafty-dir-row";
  const vidSel = document.createElement("select");
  vidSel.className = "crafty-dir-select";
  vidSel.style.flex = "1";
  vidSel.innerHTML = `<option value="">-- pick recent video --</option>`;
  const vidRefreshBtn = document.createElement("button");
  vidRefreshBtn.type = "button"; vidRefreshBtn.className = "crafty-sr-btn"; vidRefreshBtn.textContent = "↻";
  vidRefreshBtn.title = "Refresh recent videos from output/ & input/";
  vidPickRow.append(vidSel, vidRefreshBtn);

  const pathInp = document.createElement("input");
  pathInp.type = "text"; pathInp.className = "crafty-dir-input";
  pathInp.placeholder = "Crafty/Showrunner/video_00001_audio.mp4 (or full path)";
  fileBox.append(mkF("Recent Renders (output/ & input/)", vidPickRow), mkF("Video Path", pathInp));

  // Vault picker area
  const vaultBox = document.createElement("div");
  vaultBox.style.cssText = "display:none; flex-direction:column; gap:5px;";
  const vRow = document.createElement("div");
  vRow.className = "crafty-dir-row";
  const sessInp = document.createElement("input");
  sessInp.type = "text"; sessInp.className = "crafty-dir-input"; sessInp.style.flex = "1";
  const clipRefreshBtn = document.createElement("button");
  clipRefreshBtn.type = "button"; clipRefreshBtn.className = "crafty-sr-btn"; clipRefreshBtn.textContent = "↻ Clips";
  vRow.append(sessInp, clipRefreshBtn);
  const clipSel = document.createElement("select");
  clipSel.className = "crafty-dir-select";
  clipSel.innerHTML = `<option value="">(latest clip in session)</option>`;
  vaultBox.append(mkF("Continuity Session", vRow), mkF("Source Clip", clipSel));

  srcSec.append(modeBar, fileBox, vaultBox);

  // A/B Range Trim section
  const trimSec = document.createElement("div");
  trimSec.className = "crafty-dir-sec";
  const trimHdr = document.createElement("div");
  trimHdr.className = "crafty-dir-sec-hdr";
  const trimTitle = document.createElement("span");
  trimTitle.textContent = "✂️ A/B Test Range Trim";
  const trimSeg = document.createElement("div");
  trimSeg.className = "crafty-seg";
  const btnFull = document.createElement("button"); btnFull.type = "button"; btnFull.textContent = "Full";
  const btn2s = document.createElement("button"); btn2s.type = "button"; btn2s.textContent = "2s Test";
  const btn4s = document.createElement("button"); btn4s.type = "button"; btn4s.textContent = "4s Test";
  trimSeg.append(btnFull, btn2s, btn4s);
  trimHdr.append(trimTitle, trimSeg);

  const trimGrid = document.createElement("div");
  trimGrid.className = "crafty-eng-grid3";
  const startInp = document.createElement("input");
  startInp.type = "number"; startInp.className = "crafty-dir-input"; startInp.min = "0"; startInp.step = "0.1";
  const durInp = document.createElement("input");
  durInp.type = "number"; durInp.className = "crafty-dir-input"; durInp.min = "0"; durInp.step = "0.1";
  const fpsInp = document.createElement("input");
  fpsInp.type = "number"; fpsInp.className = "crafty-dir-input"; fpsInp.min = "0"; fpsInp.step = "0.5";
  trimGrid.append(
    mkF("Start (s)", startInp, "Start offset in seconds (0 = beginning)."),
    mkF("Length (s)", durInp, "Duration to load in seconds (0 = Full Clip; set 2.0 to test settings fast!)."),
    mkF("FPS (0=Auto)", fpsInp, "0 = keep the frame rate of the file. Set 24 for a clip that becomes a reference for H3: it keeps its speed, because only the frames that are due are used.")
  );
  trimSec.append(trimHdr, trimGrid);

  root.append(srcSec, trimSec);

  async function refreshVideos() {
    try {
      const data = await fetchJson("/refine/videos");
      const list = Array.isArray(data.videos) ? data.videos : [];
      const cur = String(getV("video_path", ""));
      vidSel.innerHTML = `<option value="">-- pick recent video (${list.length}) --</option>`;
      for (const v of list) {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v.length > 52 ? "…" + v.slice(-51) : v;
        opt.title = v;
        vidSel.appendChild(opt);
      }
      if (cur && list.includes(cur)) vidSel.value = cur;
    } catch {}
  }

  async function refreshClips() {
    const sid = String(getV("continuity_session", "default")).trim() || "default";
    try {
      const data = await fetchJson(`/continuity/${encodeURIComponent(sid)}`);
      const clips = Array.isArray(data.clips) ? data.clips : [];
      const cur = String(getV("continuity_clip", ""));
      clipSel.innerHTML = `<option value="">(latest clip in "${sid}" · ${clips.length} saved)</option>`;
      for (const c of clips.toReversed()) {
        const opt = document.createElement("option");
        opt.value = c.clip_id;
        opt.textContent = clipInWords(c);
        clipSel.appendChild(opt);
      }
      if (cur) clipSel.value = cur;
    } catch {}
  }

  function renderML() {
    const isVault = String(getV("source_mode", "")).startsWith("Continuity");
    btnFile.classList.toggle("active", !isVault);
    btnVault.classList.toggle("active", isVault);
    fileBox.style.display = isVault ? "none" : "flex";
    vaultBox.style.display = isVault ? "flex" : "none";
    if (document.activeElement !== pathInp) pathInp.value = String(getV("video_path", ""));
    if (document.activeElement !== sessInp) sessInp.value = String(getV("continuity_session", "default"));
    const st = Number(getV("start_seconds", 0));
    const du = Number(getV("duration_seconds", 0));
    startInp.value = String(st);
    durInp.value = String(du);
    fpsInp.value = String(getV("force_fps", 0));
    btnFull.classList.toggle("active", du <= 0.001);
    btn2s.classList.toggle("active", Math.abs(du - 2.0) < 0.05);
    btn4s.classList.toggle("active", Math.abs(du - 4.0) < 0.05);
  }

  btnFile.onclick = (e) => { e.stopPropagation(); setV("source_mode", "Video File (.mp4 / .mkv)"); renderML(); fit(); };
  btnVault.onclick = (e) => { e.stopPropagation(); setV("source_mode", "Continuity Vault Clip (Lossless AV)"); renderML(); refreshClips(); fit(); };
  vidSel.onchange = () => { if (vidSel.value) { setV("video_path", vidSel.value); renderML(); } };
  vidRefreshBtn.onclick = (e) => { e.stopPropagation(); refreshVideos(); };
  pathInp.onchange = () => setV("video_path", pathInp.value.trim());
  sessInp.onchange = () => { setV("continuity_session", sessInp.value.trim() || "default"); refreshClips(); };
  clipRefreshBtn.onclick = (e) => { e.stopPropagation(); refreshClips(); };
  clipSel.onchange = () => setV("continuity_clip", clipSel.value);
  startInp.onchange = () => setV("start_seconds", Math.max(0, Number(startInp.value) || 0));
  durInp.onchange = () => { setV("duration_seconds", Math.max(0, Number(durInp.value) || 0)); renderML(); };
  fpsInp.onchange = () => setV("force_fps", Math.max(0, Number(fpsInp.value) || 0));
  btnFull.onclick = (e) => { e.stopPropagation(); setV("duration_seconds", 0.0); renderML(); };
  btn2s.onclick = (e) => { e.stopPropagation(); setV("duration_seconds", 2.0); renderML(); };
  btn4s.onclick = (e) => { e.stopPropagation(); setV("duration_seconds", 4.0); renderML(); };

  node._craftySyncMediaLoaderUI = () => {
    hideMLWidgets();
    renderML();
    fit(true);
  };
  renderML();
  refreshVideos();
  const fit = addPanel(node, "crafty_media_loader_ui", root, { width: 415, minWidth: 320 });
}

// ---------------------------------------------------------------------------
// House Style Panel #6: CraftyRefineDesk (Repair · Stabilise · Enhance · Finish)
// ---------------------------------------------------------------------------
function attachRefineDeskUI(node) {
  ensureStyles();
  if (node._craftyRefineDeskAttached) return;
  node._craftyRefineDeskAttached = true;

  const REFINE_WIDGETS = [
    "fps",
    "enable_flat_field", "flat_field_strength", "flat_field_radius", "flat_field_mode", "flat_field_detail_preserve", "flat_field_preview",
    "enable_derope", "derope_start_s", "derope_end_s", "derope_strength", "derope_prompt",
    "enable_face_refine", "face_denoise", "face_crop_size", "face_prompt",
    "enable_deflicker", "deflicker_strength", "deflicker_window", "cut_threshold",
    "flat_field_notch_width", "flat_field_notch_depth", "flat_field_fine_mesh",
    "upscaler", "upscale_factor", "rtx_quality", "rtx_strength", "rtx_denoise", "rtx_deblur",
    "interp_mode", "stream_codec", "stream_quality", "stream_prefix",
    "enable_finish", "sharpen", "exposure_ev", "contrast", "saturation", "film_grain", "seed",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  const getOpts = (n, fb = []) => {
    const w = getW(n);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length ? w.options.values : fb;
  };
  function hideRefineWidgets() {
    for (const wn of REFINE_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
    // ComfyUI's own switch would change the seed after every run, and then the whole finish runs again.
    const after = getW("control_after_generate");
    if (after) { hideLoraUnderlyingWidget(after); after.value = "fixed"; }
  }
  hideRefineWidgets();

  let caps = {
    flat_field: true, deflicker: true, finish: true, lanczos: true,
    rtx_10bit: true, relayvsr: true, stream_rife: true, derope: true, face_refine: true,
  };

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);
  root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }
  function mkNum(min, max, step, tip) {
    const i = document.createElement("input");
    i.type = "number"; i.className = "crafty-dir-input";
    i.min = String(min); i.max = String(max); i.step = String(step);
    if (tip) i.title = tip;
    return i;
  }
  function mkSel(tip) {
    const s = document.createElement("select");
    s.className = "crafty-dir-select";
    if (tip) s.title = tip;
    return s;
  }
  function fillSel(sel, opts, cur) {
    sel.innerHTML = "";
    const c = String(cur ?? "");
    const list = opts.includes(c) ? opts : (c ? [c, ...opts] : opts);
    for (const o of list) {
      const opt = document.createElement("option");
      opt.value = o; opt.textContent = o;
      sel.appendChild(opt);
    }
    sel.value = c;
  }
  function mkDrawer(titleText) {
    const sec = document.createElement("div");
    sec.className = "crafty-dir-sec";
    const hdr = document.createElement("div");
    hdr.className = "crafty-eng-drawer-hdr";
    const left = document.createElement("div");
    left.className = "crafty-eng-drawer-left";
    const arrow = document.createElement("span"); arrow.textContent = "▸";
    const t = document.createElement("span"); t.textContent = titleText;
    left.append(arrow, t);
    const right = document.createElement("div");
    right.className = "crafty-dir-row";
    const badge = document.createElement("span");
    badge.className = "crafty-eng-badge";
    right.appendChild(badge);
    hdr.append(left, right);
    const body = document.createElement("div");
    body.style.cssText = "display:none; flex-direction:column; gap:6px; padding-top:5px; border-top:1px solid #1e293b;";
    sec.append(hdr, body);
    return { sec, hdr, arrow, right, badge, body };
  }

  // ── Drawer 1: REPAIR ────────────────────────────────────────────────────
  const rep = mkDrawer("🔧 1 · Repair (Pre-Track Float32)");
  const ffRow = document.createElement("div");
  ffRow.className = "crafty-scale-bar";
  const ffPill = document.createElement("button"); ffPill.type = "button"; ffPill.className = "crafty-lora-pill off";
  const ffStr = mkNum(0, 2, 0.05, "Start at 0.35. Try Strong weave in Preview for fine patterns."); ffStr.style.width = "52px";
  const ffRad = mkNum(16, 160, 8, "Blur radius in px"); ffRad.style.width = "52px";
  const ffDp = mkNum(0, 1, 0.05, "Sobel edge-aware detail preservation after FFT notch (0.35 recommended)"); ffDp.style.width = "50px";
  ffRow.append(ffPill, mkF("Str", ffStr), mkF("Rad", ffRad), mkF("Detail", ffDp));
  const ffModeSel = mkSel("Flat-Field preset (pure float32 port of flat-field-corrector): Guided, Fine Weave FFT, or Hybrid Mesh.");
  const ffModeWrap = mkF("Flat-Field Mode (float32)", ffModeSel, ffModeSel.title);
  const weaveRow = document.createElement("div");
  weaveRow.className = "crafty-eng-grid3";
  const ffWidth = mkNum(0.5, 4, 0.05, "Wider notches can soften real texture.");
  const ffDepth = mkNum(0, 1, 0.05, "Depth × strength sets suppression, capped at 1.");
  const ffBand = mkSel("Search for repeating patterns within this spacing range.");
  weaveRow.append(mkF("Spacing", ffBand), mkF("Width", ffWidth), mkF("Depth", ffDepth));

  const drRow = document.createElement("div");
  drRow.className = "crafty-scale-bar";
  const drPill = document.createElement("button"); drPill.type = "button"; drPill.className = "crafty-lora-pill off";
  const drStart = mkNum(0, 600, 0.1, "Burst start (s); 0/0 = Auto H3JerkOracle"); drStart.style.width = "50px";
  const drEnd = mkNum(0, 600, 0.1, "Burst end (s); 0 = Auto"); drEnd.style.width = "50px";
  const drStr = mkNum(0.15, 0.85, 0.05, "De-Rope inject strength (0.50 = 4 steps)"); drStr.style.width = "50px";
  drRow.append(drPill, mkF("Start", drStart), mkF("End", drEnd), mkF("Str", drStr));
  const drPrompt = document.createElement("input");
  drPrompt.type = "text"; drPrompt.className = "crafty-dir-input"; drPrompt.placeholder = "Optional De-Rope motion prompt...";

  const frRow = document.createElement("div");
  frRow.className = "crafty-scale-bar";
  const frPill = document.createElement("button"); frPill.type = "button"; frPill.className = "crafty-lora-pill off";
  const frDen = mkNum(0.15, 0.75, 0.02, "FaceRefine denoise (0.35-0.42)"); frDen.style.width = "56px";
  const frCrop = mkNum(384, 1024, 64, "Tracked face crop canvas px"); frCrop.style.width = "58px";
  frRow.append(frPill, mkF("Denoise", frDen), mkF("Crop px", frCrop));
  const frPrompt = document.createElement("input");
  frPrompt.type = "text"; frPrompt.className = "crafty-dir-input"; frPrompt.placeholder = "FaceRefine prompt (<Picture 1>)...";

  const tune = document.createElement("button");
  tune.type = "button";
  tune.title = "Preview this input before other repairs. Run once to tune. This branch pauses before saving.";
  tune.onclick = (e) => {
    e.stopPropagation();
    setV("flat_field_preview", !getV("flat_field_preview", false));
    renderRefine();
  };
  const onExecuted = node.onExecuted;
  node.onExecuted = function (message) {
    const result = onExecuted?.apply(this, arguments);
    const capture = message?.crafty_refine_preview?.[0];
    if (capture?.ticket && getV("flat_field_preview", false)) {
      setV("flat_field_preview", false);
      renderRefine();
      import("./refine_tuner.js").then(({openRefineTuner}) => openRefineTuner(node, capture))
        .catch(error => app.extensionManager.toast.add({
          severity:"error", summary:"Could not open Flat Field", detail:error.message, life:6000
        }));
    }
    return result;
  };
  rep.body.append(ffRow, ffModeWrap, weaveRow, tune, drRow, drPrompt, frRow, frPrompt);

  // ── Drawer 2: STABILISE ─────────────────────────────────────────────────
  const stab = mkDrawer("⚖️ 2 · Stabilise (Cut-Aware Deflicker)");
  const defPill = document.createElement("button"); defPill.type = "button"; defPill.className = "crafty-lora-pill off";
  stab.right.appendChild(defPill);
  const stabGrid = document.createElement("div");
  stabGrid.className = "crafty-eng-grid3";
  const defStr = mkNum(0, 1, 0.05, "Temporal deflicker blend (0.25-0.45)");
  const defWin = mkNum(3, 15, 2, "Rolling median window (frames)");
  const defCut = mkNum(0.08, 0.6, 0.02, "Hard cut & flash reset threshold");
  stabGrid.append(mkF("Strength", defStr), mkF("Window (f)", defWin), mkF("Cut Thr", defCut));
  stab.body.appendChild(stabGrid);

  // ── Drawer 3: ENHANCE ───────────────────────────────────────────────────
  const enh = mkDrawer("🚀 3 · Enhance (Upscale & Delivery FPS)");
  const enhRow1 = document.createElement("div");
  enhRow1.style.cssText = "display:grid; grid-template-columns: 1.5fr 0.7fr; gap:5px;";
  const upSel = mkSel("Upscaler backend (RTX 10-bit RGB10A2, RelayVSR 2x Zero-RAM 4K/5K, or Lanczos).");
  const upScale = mkNum(1.0, 4.0, 0.25, "Scale factor for RTX VSR or Lanczos.");
  enhRow1.append(mkF("Upscaler", upSel), mkF("Scale ×", upScale));

  const enhRow2 = document.createElement("div");
  enhRow2.className = "crafty-eng-grid2";
  const rtxQSel = mkSel("NVIDIA RTX quality preset.");
  const rtxStr = mkNum(0, 1, 0.05, "RTX strength / RelayVSR detail (0.85 natural).");
  const rtxPreset = mkF("RTX Quality", rtxQSel);
  const strengthField = mkF("Strength", rtxStr);
  const relayHint = document.createElement("div");
  relayHint.style.cssText = "align-self:center;color:#a6b6c7;font-size:11px";
  enhRow2.append(rtxPreset, strengthField, relayHint);

  const cleanup = document.createElement("div");
  cleanup.className = "crafty-eng-grid2";
  const denoise = mkNum(0, 1, 0.05, "RTX Denoise Ultra at 1×. Start at 0.20. Zero skips this pass.");
  const deblur = mkNum(0, 1, 0.05, "RTX Deblur Ultra at 1× after denoise. Try 0.15. Zero skips this pass.");
  cleanup.append(mkF("RTX Denoise · 0 off", denoise), mkF("RTX Deblur · 0 off", deblur));
  let variableScale;
  const adjustable = mode => mode === "Lanczos" || mode.startsWith("RTX VSR");
  function qualities(mode) {
    const prefix = mode.startsWith("RTX Denoise") ? "DENOISE_" : mode.startsWith("RTX Deblur") ? "DEBLUR_" : "";
    const opts = getOpts("rtx_quality", ["HIGHBITRATE_ULTRA", "DENOISE_ULTRA", "DEBLUR_ULTRA"])
      .filter(q => prefix ? q.startsWith(prefix) : !/^(DENOISE|DEBLUR)_/.test(q));
    const value = getV("rtx_quality", "");
    return {opts, value: opts.includes(value) ? value : opts[0]};
  }

  const enhRow3 = document.createElement("div");
  enhRow3.style.cssText = "display:grid; grid-template-columns: 1.4fr 1fr; gap:5px;";
  const interpSel = mkSel("Zero-RAM streaming RIFE 4.26 frame interpolation.");
  const stCodecSel = mkSel("10-bit codec for Zero-RAM streaming RelayVSR / StreamRIFE.");
  enhRow3.append(mkF("Delivery FPS", interpSel), mkF("Stream Codec", stCodecSel));

  const enhStreamBox = document.createElement("div");
  enhStreamBox.style.cssText = "display:grid; grid-template-columns: 64px 1fr; gap:5px;";
  const stQpInp = mkNum(0, 35, 1, "Streamed master ConstQP (10 = archival).");
  const stPrefInp = document.createElement("input");
  stPrefInp.type = "text"; stPrefInp.className = "crafty-dir-input";
  fillInDates(getW("stream_prefix"));
  enhStreamBox.append(mkF("QP", stQpInp), mkF("Stream Prefix", stPrefInp));

  enh.body.append(cleanup, enhRow1, enhRow2, enhRow3, enhStreamBox);

  // ── Drawer 4: FINISH ────────────────────────────────────────────────────
  const fin = mkDrawer("🎞️ 4 · Finish (Float32 Grade & Grain)");
  const finPill = document.createElement("button"); finPill.type = "button"; finPill.className = "crafty-lora-pill off";
  fin.right.appendChild(finPill);
  const finGrid1 = document.createElement("div");
  finGrid1.className = "crafty-eng-grid3";
  const finSh = mkNum(0, 1.5, 0.05, "Luminance-only unsharp mask.");
  const finEv = mkNum(-1.5, 1.5, 0.05, "Exposure EV stops.");
  const finCt = mkNum(0.5, 1.5, 0.02, "Midtone contrast.");
  finGrid1.append(mkF("Sharpen", finSh), mkF("Exposure EV", finEv), mkF("Contrast", finCt));
  const finGrid2 = document.createElement("div");
  finGrid2.className = "crafty-eng-grid3";
  const finSat = mkNum(0, 2.0, 0.05, "Rec.709 color saturation.");
  const finGr = mkNum(0, 0.15, 0.005, "Filmic luminance-weighted grain (applied last!).");
  const finSeed = mkNum(0, 900719925474000, 1, "Deterministic seed for grain / De-Rope / FaceRefine / RelayVSR.");
  finGrid2.append(mkF("Saturation", finSat), mkF("Filmic Grain", finGr), mkF("Seed", finSeed));
  fin.body.append(finGrid1, finGrid2);

  root.append(rep.sec, stab.sec, enh.sec, fin.sec);

  let openState = { rep: false, stab: false, enh: true, fin: false };

  function renderRefine() {
    const ffOn = Boolean(getV("enable_flat_field", false));
    const drOn = Boolean(getV("enable_derope", false));
    const frOn = Boolean(getV("enable_face_refine", false));
    ffPill.className = `crafty-lora-pill ${ffOn ? "on" : "off"}`;
    ffPill.textContent = `Flat-Field: ${ffOn ? "ON" : "OFF"}`;
    ffStr.value = String(getV("flat_field_strength", 0.35));
    ffRad.value = String(getV("flat_field_radius", 48));
    ffDp.value = String(getV("flat_field_detail_preserve", 0.35));
    fillSel(ffModeSel, getOpts("flat_field_mode", ["Guided (Vignette / Overlay)", "Fine Weave FFT", "Hybrid Mesh (Guided + FFT)"]), getV("flat_field_mode", "Guided (Vignette / Overlay)"));
    const preview = Boolean(getV("flat_field_preview", false));
    tune.textContent = preview ? "Press Run to tune · Click here to cancel" : "Preview flat field";
    tune.className = "crafty-lora-pill " + (preview ? "on" : "off");
    tune.setAttribute("aria-pressed", String(preview));
    ffModeWrap.style.display = ffOn ? "flex" : "none";
    weaveRow.style.display = ffOn && !ffModeSel.value.startsWith("Guided") ? "grid" : "none";
    ffWidth.value = String(getV("flat_field_notch_width", 1.5));
    ffDepth.value = String(getV("flat_field_notch_depth", 0.85));
    fillSel(ffBand, ["4–48 px", "3–24 px"], getV("flat_field_fine_mesh", false) ? "3–24 px" : "4–48 px");

    drPill.className = `crafty-lora-pill ${drOn ? "on" : "off"}`;
    drPill.textContent = caps.derope ? `De-Rope: ${drOn ? "ON" : "OFF"}` : "De-Rope (N/A)";
    drPill.disabled = !caps.derope && !drOn;
    drStart.value = String(getV("derope_start_s", 0));
    drEnd.value = String(getV("derope_end_s", 0));
    drStr.value = String(getV("derope_strength", 0.5));
    if (document.activeElement !== drPrompt) drPrompt.value = String(getV("derope_prompt", ""));
    drPrompt.style.display = drOn ? "block" : "none";

    frPill.className = `crafty-lora-pill ${frOn ? "on" : "off"}`;
    frPill.textContent = caps.face_refine ? `FaceRefine: ${frOn ? "ON" : "OFF"}` : "FaceRefine (N/A)";
    frPill.disabled = !caps.face_refine && !frOn;
    frDen.value = String(getV("face_denoise", 0.38));
    frCrop.value = String(getV("face_crop_size", 768));
    if (document.activeElement !== frPrompt) frPrompt.value = String(getV("face_prompt", ""));
    frPrompt.style.display = frOn ? "block" : "none";

    const repActive = [ffOn && "FlatField", drOn && "DeRope", frOn && "Face"].filter(Boolean);
    rep.badge.textContent = preview ? "Preview on next Run" : repActive.length ? repActive.join(" + ") : "0.000s bypass";
    rep.arrow.textContent = openState.rep ? "▾" : "▸";
    rep.body.style.display = openState.rep ? "flex" : "none";

    const defOn = Boolean(getV("enable_deflicker", false));
    defPill.className = `crafty-lora-pill ${defOn ? "on" : "off"}`;
    defPill.textContent = defOn ? "ON" : "OFF";
    defStr.value = String(getV("deflicker_strength", 0.35));
    defWin.value = String(getV("deflicker_window", 5));
    defCut.value = String(getV("cut_threshold", 0.22));
    stab.badge.textContent = defOn ? `str ${Number(defStr.value).toFixed(2)} · ${defWin.value}f` : "0.000s bypass";
    stab.arrow.textContent = openState.stab ? "▾" : "▸";
    stab.body.style.display = openState.stab ? "flex" : "none";
    stab.body.classList.toggle("crafty-eng-dimmed", !defOn);

    const upVal = String(getV("upscaler", "Off (1.0x)"));
    const intVal = String(getV("interp_mode", "Off (Keep FPS)"));
    fillSel(upSel, getOpts("upscaler", ["Off (1.0x)", "RTX VSR (10-bit)", "RelayVSR 2x (Zero-RAM 4K/5K)", "Lanczos"]), upVal);
    const quality = qualities(upVal);
    fillSel(rtxQSel, quality.opts, quality.value);
    fillSel(interpSel, getOpts("interp_mode", ["Off (Keep FPS)", "StreamRIFE 60fps", "StreamRIFE 48fps", "StreamRIFE 2x"]), intVal);
    fillSel(stCodecSel, getOpts("stream_codec", ["H.265 (HEVC 10-bit NVENC)", "AV1 (10-bit NVENC)"]), getV("stream_codec", "H.265 (HEVC 10-bit NVENC)"));
    const relay = upVal.startsWith("RelayVSR");
    const savedScale = Number(getV("upscale_factor", 1.5));
    if (relay && savedScale !== 2) {
      // Repair older graphs that serialized a disabled RTX scale alongside RelayVSR.
      variableScale = savedScale;
      setV("upscale_factor", 2);
    }
    upScale.value = String(adjustable(upVal) ? savedScale : relay ? 2 : 1);
    upScale.title = relay ? "Fixed by the x2 model and x2 Flash VAE. Unmute both loaders in 02." : "Scale for RTX VSR or Lanczos.";
    rtxStr.value = String(getV("rtx_strength", 0.85));
    stQpInp.value = String(getV("stream_quality", 10));
    if (document.activeElement !== stPrefInp) stPrefInp.value = String(getV("stream_prefix", "Crafty/Refine/master"));

    const isStreaming = upVal.startsWith("RelayVSR") || intVal !== "Off (Keep FPS)";
    const isRtx = upVal.startsWith("RTX");
    upScale.disabled = !adjustable(upVal);
    enhRow2.style.display = isRtx || relay ? "grid" : "none";
    rtxPreset.style.display = isRtx ? "flex" : "none";
    relayHint.style.display = relay ? "block" : "none";
    relayHint.textContent = caps.relayvsr ? "Fixed 2× · Unmute both x2 loaders" : "Requires RelayVSR and CraftyStreamVSRDecode";
    strengthField.firstChild.textContent = relay ? "Relay detail" : "RTX strength";
    for (const [input, name, legacy] of [[denoise, "rtx_denoise", "RTX Denoise"], [deblur, "rtx_deblur", "RTX Deblur"]]) {
      input.disabled = upVal.startsWith(legacy);
      input.value = input.disabled ? rtxStr.value : String(getV(name, 0));
    }
    cleanup.style.display = caps.rtx_10bit || +denoise.value || +deblur.value ? "grid" : "none";
    enhStreamBox.style.display = isStreaming ? "grid" : "none";
    stCodecSel.disabled = !isStreaming;

    const enhTags = [];
    if (+denoise.value && !denoise.disabled) enhTags.push("Denoise");
    if (+deblur.value && !deblur.disabled) enhTags.push("Deblur");
    if (upVal !== "Off (1.0x)") enhTags.push(upVal.split(" ")[0]);
    if (intVal !== "Off (Keep FPS)") enhTags.push(intVal.replace("StreamRIFE ", "RIFE "));
    enh.badge.textContent = enhTags.length ? enhTags.join(" + ") : "0.000s bypass";
    enh.arrow.textContent = openState.enh ? "▾" : "▸";
    enh.body.style.display = openState.enh ? "flex" : "none";

    const finOn = Boolean(getV("enable_finish", false));
    finPill.className = `crafty-lora-pill ${finOn ? "on" : "off"}`;
    finPill.textContent = finOn ? "ON" : "OFF";
    finSh.value = String(getV("sharpen", 0.25));
    finEv.value = String(getV("exposure_ev", 0.0));
    finCt.value = String(getV("contrast", 1.0));
    finSat.value = String(getV("saturation", 1.0));
    finGr.value = String(getV("film_grain", 0.02));
    finSeed.value = String(getV("seed", 42));
    fin.badge.textContent = finOn ? `sh ${Number(finSh.value).toFixed(2)} · grain ${Number(finGr.value).toFixed(3)}` : "0.000s bypass";
    fin.arrow.textContent = openState.fin ? "▾" : "▸";
    fin.body.style.display = openState.fin ? "flex" : "none";
    fin.body.classList.toggle("crafty-eng-dimmed", !finOn);
  }

  rep.hdr.onclick = (e) => { e.stopPropagation(); openState.rep = !openState.rep; renderRefine(); fit(); };
  stab.hdr.onclick = (e) => { if (e.target === defPill) return; e.stopPropagation(); openState.stab = !openState.stab; renderRefine(); fit(); };
  enh.hdr.onclick = (e) => { e.stopPropagation(); openState.enh = !openState.enh; renderRefine(); fit(); };
  fin.hdr.onclick = (e) => { if (e.target === finPill) return; e.stopPropagation(); openState.fin = !openState.fin; renderRefine(); fit(); };

  // Every number box: kept within its own limits, and showing what the node really got. 0 is a number, an empty box is not
  for (const [input, name, normal, snap = (n) => n] of [
    [ffStr, "flat_field_strength", 0.35], [ffRad, "flat_field_radius", 48, Math.round],
    [ffDp, "flat_field_detail_preserve", 0.35], [ffWidth, "flat_field_notch_width", 1.5],
    [ffDepth, "flat_field_notch_depth", 0.85], [drStart, "derope_start_s", 0], [drEnd, "derope_end_s", 0],
    [drStr, "derope_strength", 0.5], [frDen, "face_denoise", 0.38], [frCrop, "face_crop_size", 768, Math.round],
    [defStr, "deflicker_strength", 0.35], [defWin, "deflicker_window", 5, (n) => Math.round(n) | 1],
    [defCut, "cut_threshold", 0.22], [upScale, "upscale_factor", 1.5], [rtxStr, "rtx_strength", 0.85],
    [stQpInp, "stream_quality", 10, Math.round], [denoise, "rtx_denoise", 0], [deblur, "rtx_deblur", 0],
    [finSh, "sharpen", 0], [finEv, "exposure_ev", 0], [finCt, "contrast", 1], [finSat, "saturation", 1],
    [finGr, "film_grain", 0], [finSeed, "seed", 42, Math.floor],
  ]) {
    input.onchange = () => {
      const n = input.value === "" || !Number.isFinite(Number(input.value)) ? normal : snap(Number(input.value));
      setV(name, Math.max(Number(input.min), Math.min(Number(input.max), n)));
      renderRefine();
    };
  }

  ffPill.onclick = (e) => { e.stopPropagation(); setV("enable_flat_field", !Boolean(getV("enable_flat_field", false))); renderRefine(); fit(); };
  ffModeSel.onchange = () => { setV("flat_field_mode", ffModeSel.value); renderRefine(); fit(); };
  ffBand.onchange = () => setV("flat_field_fine_mesh", ffBand.value === "3–24 px");
  drPill.onclick = (e) => { e.stopPropagation(); setV("enable_derope", !Boolean(getV("enable_derope", false))); renderRefine(); fit(); };
  drPrompt.onchange = () => setV("derope_prompt", drPrompt.value);
  frPill.onclick = (e) => { e.stopPropagation(); setV("enable_face_refine", !Boolean(getV("enable_face_refine", false))); renderRefine(); fit(); };
  frPrompt.onchange = () => setV("face_prompt", frPrompt.value);

  defPill.onclick = (e) => { e.stopPropagation(); const n = !Boolean(getV("enable_deflicker", false)); setV("enable_deflicker", n); openState.stab = n; renderRefine(); fit(); };

  upSel.onchange = () => {
    const next = upSel.value;
    if (adjustable(getV("upscaler", ""))) variableScale = Number(getV("upscale_factor", 1.5));
    setV("upscaler", next);
    if (adjustable(next) && variableScale != null) setV("upscale_factor", variableScale);
    if (next.startsWith("RTX")) setV("rtx_quality", qualities(next).value);
    renderRefine(); fit();
  };
  rtxQSel.onchange = () => setV("rtx_quality", rtxQSel.value);
  interpSel.onchange = () => { setV("interp_mode", interpSel.value); renderRefine(); fit(); };
  stCodecSel.onchange = () => setV("stream_codec", stCodecSel.value);
  stPrefInp.onchange = () => setV("stream_prefix", stPrefInp.value.trim() || "Crafty/Refine/master");

  finPill.onclick = (e) => { e.stopPropagation(); const n = !Boolean(getV("enable_finish", false)); setV("enable_finish", n); openState.fin = n; renderRefine(); fit(); };

  fetchJson("/refine/capabilities").then((d) => {
    if (d && d.capabilities) { caps = d.capabilities; renderRefine(); }
  }).catch(() => {});

  node._craftySyncRefineDeskUI = () => {
    hideRefineWidgets();
    renderRefine();
    fit(true);
  };
  renderRefine();
  const fit = addPanel(node, "crafty_refine_desk_ui", root, { width: 445, minWidth: 340 });
}

// ---------------------------------------------------------------------------
// House Style Panel #7: CraftyRefNormalizer (Zero-Crop H3 Budget)
// ---------------------------------------------------------------------------
function attachRefNormalizerUI(node) {
  ensureStyles();
  if (node._craftyRefNormAttached) return;
  node._craftyRefNormAttached = true;

  const RN_WIDGETS = [
    "preset", "custom_megapixels", "snap_multiple", "h3_frame_grid", "downscale_only", "fps",
  ];
  const getW = (n) => (node.widgets || []).find((x) => x.name === n);
  const getV = (n, fb) => { const w = getW(n); return w && w.value !== undefined && w.value !== null ? w.value : fb; };
  const setV = (n, v) => {
    const w = getW(n);
    if (!w) return;
    w.value = v;
    if (typeof w.callback === "function") { try { w.callback(v); } catch {} }
    if (node.graph) node.graph.setDirtyCanvas(true, true);
  };
  const getOpts = (n, fb = []) => {
    const w = getW(n);
    return w && w.options && Array.isArray(w.options.values) && w.options.values.length ? w.options.values : fb;
  };
  function hideRNWidgets() {
    for (const wn of RN_WIDGETS) hideLoraUnderlyingWidget(getW(wn));
  }
  hideRNWidgets();

  const root = document.createElement("div");
  root.className = "crafty-eng-root";
  keepKeys(root);

  function mkF(lbl, el, tip) {
    const d = document.createElement("div");
    d.className = "crafty-eng-field";
    if (tip) d.title = tip;
    const l = document.createElement("label");
    l.textContent = lbl;
    d.append(l, el);
    return d;
  }
  function fillSel(sel, opts, cur) {
    sel.innerHTML = "";
    const c = String(cur ?? "");
    const list = opts.includes(c) ? opts : (c ? [c, ...opts] : opts);
    for (const o of list) {
      const opt = document.createElement("option");
      opt.value = o; opt.textContent = o;
      sel.appendChild(opt);
    }
    sel.value = c;
  }

  const sec = document.createElement("div");
  sec.className = "crafty-dir-sec";

  const presetSel = document.createElement("select");
  presetSel.className = "crafty-dir-select";
  const mpInp = document.createElement("input");
  mpInp.type = "number"; mpInp.className = "crafty-dir-input"; mpInp.min = "0.05"; mpInp.max = "4.0"; mpInp.step = "0.05";
  const mpWrap = mkF("Custom MP", mpInp, "Target megapixels when Preset = Custom Megapixels.");

  const gridSel = document.createElement("select");
  gridSel.className = "crafty-dir-select";
  const snapSel = document.createElement("select");
  snapSel.className = "crafty-dir-select";
  const dsPill = document.createElement("button");
  dsPill.type = "button"; dsPill.className = "crafty-lora-pill on"; dsPill.style.height = "23px";

  const row1 = mkF("Pixel Budget Preset (0% Crop)", presetSel, "Aspect-preserving bicubic downscale snapped cleanly to MiniMax H3's 32px grid.");
  const row2 = document.createElement("div");
  row2.style.cssText = "display:grid; grid-template-columns: 1.5fr 0.65fr 0.75fr; gap:5px;";
  row2.append(
    mkF("H3 Frame Grid", gridSel, "Snaps video ref length to H3's 17k + 5 causal grid (and trims audio to match). Ignored for 1-frame photos."),
    mkF("Snap", snapSel, "Spatial grid snap (32px recommended for H3)."),
    mkF("Down Only", dsPill, "ON: never artificially upscales smaller references.")
  );

  sec.append(row1, mpWrap, row2);
  root.appendChild(sec);

  function renderRN() {
    const p = String(getV("preset", "H3 Video Ref · Fast (0.25 MP ≈ 640×384)"));
    fillSel(presetSel, getOpts("preset", [p]), p);
    mpInp.value = String(getV("custom_megapixels", 0.25));
    mpWrap.style.display = p === "Custom Megapixels" ? "flex" : "none";
    fillSel(gridSel, getOpts("h3_frame_grid", ["Cap 56f (~2.3s Fast)", "Keep All Frames"]), getV("h3_frame_grid", "Cap 56f (~2.3s Fast)"));
    fillSel(snapSel, getOpts("snap_multiple", ["32", "16"]), String(getV("snap_multiple", "32")));
    const ds = Boolean(getV("downscale_only", true));
    dsPill.className = `crafty-lora-pill ${ds ? "on" : "off"}`;
    dsPill.textContent = ds ? "ON" : "OFF";
  }

  presetSel.onchange = () => { setV("preset", presetSel.value); renderRN(); fit(); };
  mpInp.onchange = () => setV("custom_megapixels", Math.max(0.05, Math.min(4.0, Number(mpInp.value) || 0.25)));
  gridSel.onchange = () => setV("h3_frame_grid", gridSel.value);
  snapSel.onchange = () => setV("snap_multiple", snapSel.value);
  dsPill.onclick = (e) => { e.stopPropagation(); setV("downscale_only", !Boolean(getV("downscale_only", true))); renderRN(); };

  node._craftySyncRefNormUI = () => {
    hideRNWidgets();
    renderRN();
    fit(true);
  };
  renderRN();
  const fit = addPanel(node, "crafty_ref_norm_ui", root, { width: 415, minWidth: 310 });
}

function applyPrettyWidgetLabels(node, nodeTypeName) {
  const map = CRAFTY_WIDGET_LABELS[nodeTypeName];
  if (!map || !Array.isArray(node.widgets)) return;
  for (const w of node.widgets) {
    if (w && map[w.name]) {
      w.label = map[w.name];
    }
  }
}

// ---------------------------------------------------------------------------
// Register ComfyUI Extension
// ---------------------------------------------------------------------------
app.registerExtension({
  name: EXT_NAME,

  async setup() {
    window.addEventListener("message", onStudioMessage);
    registerStudioSidebarTab();
  },

  /** A prompt in API format (Export API, or a picture without its workflow) sets the values one by one, after which no
      node hears that it was loaded. The panels stayed on their defaults, and the first edit in the Director wiped its cast. */
  afterConfigureGraph() {
    for (const n of app.graph._nodes) if (n.type?.startsWith("Crafty") && !n._craftyConfigured) n.onConfigure?.(n.serialize());
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name.startsWith("Crafty")) {
      nodeType.prototype.refreshComboInNode = function (defs) { refreshPanelLists(this, defs); };

      // A panel is saved as one more value, "", after the settings. ComfyUI counts the values to see how old a file is.
      // Where it restores them by place, as older versions do, that one too many moved every setting of the engine by one.
      const configure = nodeType.prototype.configure;
      nodeType.prototype.configure = function (info) {
        const saved = info?.widgets_values;
        const panel = this.widgets?.at(-1)?.name.startsWith("crafty_");
        if (panel && Array.isArray(saved) && saved.at(-1) === "") info.widgets_values = saved.slice(0, -1);
        this._craftyConfigured = true;
        return configure.apply(this, arguments);
      };
    }

    if (CRAFTY_WIDGET_LABELS[nodeData.name]) {
      const origCreatedLbl = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origCreatedLbl ? origCreatedLbl.apply(this, arguments) : undefined;
        applyPrettyWidgetLabels(this, nodeData.name);
        return res;
      };
      const origCfgLbl = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origCfgLbl ? origCfgLbl.apply(this, arguments) : undefined;
        applyPrettyWidgetLabels(this, nodeData.name);
        return res;
      };
    }

    if (nodeData.name === "CraftyShowrunnerDirector") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachDirectorPanel(this);
        return res;
      };

      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftyRestoreState === "function") {
          this._craftyRestoreState();
        }
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyH3SamplerEngine") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachSamplerEngineUI(this);
        return res;
      };

      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncEngineUI === "function") {
          this._craftySyncEngineUI();
        }
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyLoraStacker") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachLoraStackerUI(this);
        return res;
      };

      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncLoraUI === "function") {
          this._craftySyncLoraUI();
        }
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyLivePreview") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachLivePreviewUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncLivePreviewUI === "function") this._craftySyncLivePreviewUI();
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyTextEncoderLoader") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachTextEncoderUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncTEUI === "function") this._craftySyncTEUI();
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftySeedControl") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachSeedControlUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncSeedUI === "function") this._craftySyncSeedUI();
        return res;
      };
      const origOnExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        const res = origOnExecuted ? origOnExecuted.apply(this, arguments) : undefined;
        const used = message && Array.isArray(message.crafty_seed) ? message.crafty_seed[0] : null;
        if (used !== null && typeof this._craftySeedUsed === "function") this._craftySeedUsed(used);
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyVideoCombine") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachVideoCombineHouseUI(this);
        return res;
      };

      const origOnExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        const res = origOnExecuted ? origOnExecuted.apply(this, arguments) : undefined;
        attachVideoCombineHouseUI(this);
        const vid = message && Array.isArray(message.gifs) && message.gifs[0];
        if (vid && typeof this._craftySetVideoPreview === "function") {
          this._craftySetVideoPreview(vid);
        }
        return res;
      };

      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        attachVideoCombineHouseUI(this);
        if (typeof this._craftySyncSaveUI === "function") this._craftySyncSaveUI();
        const saved = this.properties && this.properties._craftyLastVideo;
        if (saved && saved.filename && typeof this._craftySetVideoPreview === "function") {
          this._craftySetVideoPreview(saved);
        }
        showNewestFilm(this);
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyMediaLoader") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachMediaLoaderUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncMediaLoaderUI === "function") this._craftySyncMediaLoaderUI();
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyRefineDesk") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachRefineDeskUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncRefineDeskUI === "function") this._craftySyncRefineDeskUI();
        return res;
      };
      return;
    }

    if (nodeData.name === "CraftyRefNormalizer") {
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
        attachRefNormalizerUI(this);
        return res;
      };
      const origOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        if (typeof this._craftySyncRefNormUI === "function") this._craftySyncRefNormUI();
        return res;
      };
      return;
    }
  },
});
