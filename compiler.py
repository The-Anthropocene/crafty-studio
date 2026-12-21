"""Dual-mode ComfyUI workflow compiler for Crafty LLM Showrunner.

Compiles ComfyUI UI workflow JSON (including v0.49 subgraphs, bypass/mute,
and optional status switches) directly into a /prompt API payload and injects
per-take Director + Continuity overrides into BOTH:
  1. Pure-Crafty v3.0 workflows (CraftyShowrunnerDirector + CraftyContinuityVault + CraftySeedControl + CraftyVideoCombine)
  2. Legacy Golden 01 workflows (MiniMaxH3Director)
"""

from __future__ import annotations

import copy
import json
import random
import re
import urllib.request
from typing import Any

UI_ONLY_TYPES = {
    "MarkdownNote",
    "Note",
    "Lable (DaSiWa)",
    "Label (DaSiWa)",
    "PrimitiveNode",
    "SetNode",
    "GetNode",
}

CONTROL_AFTER_GEN_VALUES = {"fixed", "increment", "decrement", "randomize"}


def fetch_object_info(comfy_url: str) -> dict[str, Any]:
    url = comfy_url.rstrip("/") + "/object_info"
    req = urllib.request.Request(url, headers={"User-Agent": "CraftyLLMShowrunner/2.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _widget_specs(node_info: dict[str, Any]) -> list[tuple[str, Any, bool]]:
    inp = node_info.get("input", {})
    ordered_names = node_info.get("input_order", {})
    req = inp.get("required", {})
    opt = inp.get("optional", {})

    def _ordered(section: dict, order_key: str) -> list[tuple[str, Any]]:
        names = ordered_names.get(order_key) or list(section.keys())
        out = []
        seen = set()
        for k in names:
            if k in section:
                out.append((k, section[k]))
                seen.add(k)
        for k, v in section.items():
            if k not in seen:
                out.append((k, v))
        return out

    result = []
    for name, spec in _ordered(req, "required") + _ordered(opt, "optional"):
        t = spec[0] if isinstance(spec, (list, tuple)) and spec else spec
        cfg = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
        is_force_in = bool(cfg.get("forceInput", False))
        is_widget_type = (
            isinstance(t, list) or t in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COMFY_DYNAMICCOMBO_V3")
        ) and not is_force_in
        result.append((name, spec, is_widget_type))
    return result


def _extract_node_widgets(node: dict[str, Any], node_info: dict[str, Any]) -> dict[str, Any]:
    specs = _widget_specs(node_info)
    widget_names = [name for name, _, is_w in specs if is_w]
    spec_map = {name: spec for name, spec, _ in specs}
    dyn_prefixes = tuple(
        f"{name}." for name, spec, _ in specs
        if isinstance(spec, (list, tuple)) and spec and spec[0] == "COMFY_DYNAMICCOMBO_V3"
    )

    wv_named = node.get("widgets_values_named")
    if isinstance(wv_named, dict) and wv_named:
        out = {}
        for k, v in wv_named.items():
            if k in spec_map or (dyn_prefixes and k.startswith(dyn_prefixes)):
                out[k] = v
        if all(name in out for name in widget_names):
            return out

    wv = node.get("widgets_values")
    if isinstance(wv, dict):
        return {k: v for k, v in wv.items() if k in spec_map or (dyn_prefixes and k.startswith(dyn_prefixes))}

    if not isinstance(wv, list):
        return {}

    ui_widget_names = [
        inp["name"]
        for inp in node.get("inputs", [])
        if isinstance(inp.get("widget"), dict)
        and (inp["name"] in spec_map or (dyn_prefixes and inp["name"].startswith(dyn_prefixes)))
    ]
    names_to_map = ui_widget_names if len(ui_widget_names) >= len(widget_names) else widget_names

    out = {}
    if isinstance(wv_named, dict):
        out.update({k: v for k, v in wv_named.items() if k in spec_map or (dyn_prefixes and k.startswith(dyn_prefixes))})

    idx = 0
    for name in names_to_map:
        if idx >= len(wv):
            break
        val = wv[idx]
        if name not in out:
            out[name] = val
        idx += 1
        spec = spec_map.get(name)
        t = spec[0] if isinstance(spec, (list, tuple)) and spec else None
        cfg = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
        has_ctrl = cfg.get("control_after_generate") is True or (t == "INT" and name in ("seed", "noise_seed"))
        if has_ctrl and idx < len(wv) and isinstance(wv[idx], str) and wv[idx] in CONTROL_AFTER_GEN_VALUES:
            idx += 1
    return out


class WorkflowCompiler:
    """Flattens UI workflow JSON + subgraphs into a ComfyUI /prompt API dict."""

    def __init__(self, wf: dict[str, Any], object_info: dict[str, Any]):
        self.wf = copy.deepcopy(wf)
        self.object_info = object_info
        self.subgraphs = {s["id"]: s for s in self.wf.get("definitions", {}).get("subgraphs", [])}

    def _flatten(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, tuple]]]:
        flat_nodes: dict[str, dict[str, Any]] = {}
        incoming: dict[str, dict[int, tuple]] = {}

        def _index_links(raw_links: list) -> dict[int, tuple[int, int, int, int, str]]:
            res = {}
            for l in raw_links:
                if isinstance(l, list):
                    res[l[0]] = (l[1], l[2], l[3], l[4], l[5])
                elif isinstance(l, dict):
                    res[l["id"]] = (l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"], l.get("type", "*"))
            return res

        def _expand_graph(
            graph_nodes: list[dict],
            raw_links: list,
            prefix: str,
            boundary_in: dict[int, tuple],
        ) -> dict[int, tuple]:
            node_map = {n["id"]: n for n in graph_nodes}
            link_map = _index_links(raw_links)
            sg_out_cache: dict[tuple[int, int], tuple] = {}
            expanded_sgs: set[int] = set()

            def _resolve_origin(orig_id: int, orig_slot: int) -> tuple | None:
                if orig_id == -10:
                    return boundary_in.get(orig_slot)
                n = node_map.get(orig_id)
                if n is None:
                    return None
                if n["type"] in self.subgraphs:
                    _ensure_sg(orig_id)
                    return sg_out_cache.get((orig_id, orig_slot))
                return (f"{prefix}{orig_id}", orig_slot)

            def _ensure_sg(sg_nid: int):
                if sg_nid in expanded_sgs:
                    return
                expanded_sgs.add(sg_nid)
                n = node_map[sg_nid]
                if n.get("mode", 0) in (2, 4):
                    return
                sg_def = self.subgraphs[n["type"]]
                sub_in: dict[int, tuple] = {}
                wv = n.get("widgets_values") or []
                wv_named = n.get("widgets_values_named") or {}
                w_idx = 0
                for slot_i, inp in enumerate(n.get("inputs", [])):
                    lid = inp.get("link")
                    is_w = isinstance(inp.get("widget"), dict)
                    if lid is not None and lid in link_map:
                        oid, oslot, _, _, _ = link_map[lid]
                        resolved = _resolve_origin(oid, oslot)
                        if resolved is not None:
                            sub_in[slot_i] = resolved
                        if is_w:
                            w_idx += 1
                    elif is_w:
                        wname = inp["name"]
                        if wname in wv_named:
                            val = wv_named[wname]
                        elif w_idx < len(wv):
                            val = wv[w_idx]
                        else:
                            val = None
                        sub_in[slot_i] = ("CONST", val)
                        w_idx += 1

                outs = _expand_graph(
                    sg_def.get("nodes", []),
                    sg_def.get("links", []),
                    f"{prefix}{sg_nid}:",
                    sub_in,
                )
                for os_i, src_ref in outs.items():
                    sg_out_cache[(sg_nid, os_i)] = src_ref

            for n in graph_nodes:
                nid = n["id"]
                ntype = n["type"]
                if ntype in self.subgraphs:
                    _ensure_sg(nid)
                    continue
                if ntype in UI_ONLY_TYPES:
                    continue
                fqid = f"{prefix}{nid}"
                n_copy = copy.deepcopy(n)
                n_copy["_fqid"] = fqid
                flat_nodes[fqid] = n_copy
                incoming[fqid] = {}

            for _lid, (oid, oslot, tid, tslot, _ltype) in link_map.items():
                if tid == -20:
                    continue
                target_node = node_map.get(tid)
                if target_node is None or target_node["type"] in self.subgraphs or target_node["type"] in UI_ONLY_TYPES:
                    continue
                resolved = _resolve_origin(oid, oslot)
                if resolved is not None:
                    incoming[f"{prefix}{tid}"][tslot] = resolved

            boundary_out: dict[int, tuple] = {}
            for _lid, (oid, oslot, tid, tslot, _ltype) in link_map.items():
                if tid == -20:
                    resolved = _resolve_origin(oid, oslot)
                    if resolved is not None:
                        boundary_out[tslot] = resolved
            return boundary_out

        _expand_graph(self.wf.get("nodes", []), self.wf.get("links", []), "", {})
        return flat_nodes, incoming

    def compile(self) -> dict[str, Any]:
        flat_nodes, incoming = self._flatten()

        # Legacy switch support when running Golden 01 workflows
        def _resolve_switch_bool(fqid: str, depth: int = 0) -> bool:
            if depth > 10:
                return False
            n = flat_nodes[fqid]
            in_ref = incoming.get(fqid, {}).get(0)
            if in_ref is not None:
                if in_ref[0] == "CONST":
                    return bool(in_ref[1])
                src_id = in_ref[0]
                if src_id in flat_nodes and flat_nodes[src_id]["type"] == "DaSiWa_NodeStatusSwitch":
                    return _resolve_switch_bool(src_id, depth + 1)
                if src_id in flat_nodes and flat_nodes[src_id]["type"] == "easy boolean":
                    w = _extract_node_widgets(flat_nodes[src_id], self.object_info.get("easy boolean", {}))
                    return bool(w.get("value", False))
            w = _extract_node_widgets(n, self.object_info.get("DaSiWa_NodeStatusSwitch", {}))
            return bool(w.get("enabled", True))

        for fqid, n in list(flat_nodes.items()):
            if n["type"] != "DaSiWa_NodeStatusSwitch" or n.get("mode", 0) in (2, 4):
                continue
            w = _extract_node_widgets(n, self.object_info.get("DaSiWa_NodeStatusSwitch", {}))
            in0 = incoming.get(fqid, {}).get(0)
            if in0 is not None and in0[0] != "CONST" and flat_nodes.get(in0[0], {}).get("type") not in ("DaSiWa_NodeStatusSwitch", "easy boolean"):
                continue
            enabled = _resolve_switch_bool(fqid)
            trigger = str(w.get("trigger_on", "true → active"))
            action = str(w.get("action", "bypass"))
            is_active = enabled if trigger.startswith("true") else (not enabled)
            new_mode = 0 if is_active else (2 if action == "mute" else 4)
            for slot_i, inp in enumerate(n.get("inputs", [])):
                if inp.get("name", "").startswith("target_"):
                    ref = incoming.get(fqid, {}).get(slot_i)
                    if ref is not None and ref[0] != "CONST" and ref[0] in flat_nodes:
                        flat_nodes[ref[0]]["mode"] = new_mode

        def _trace(ref: tuple | None, seen: set | None = None) -> tuple | None:
            if ref is None:
                return None
            if ref[0] == "CONST":
                return ref
            seen = seen or set()
            src_id, src_slot = ref
            if (src_id, src_slot) in seen:
                return None
            seen = seen | {(src_id, src_slot)}
            n = flat_nodes.get(src_id)
            if n is None:
                return None
            mode = n.get("mode", 0)
            if mode == 2:
                return None
            if n["type"] == "Reroute":
                up = incoming.get(src_id, {}).get(0)
                return _trace(up, seen) if up is not None else None
            if mode == 4:
                out_list = n.get("outputs", [])
                out_type = out_list[src_slot].get("type", "*") if src_slot < len(out_list) else "*"
                in_list = n.get("inputs", [])
                for idx, inp in enumerate(in_list):
                    up = incoming.get(src_id, {}).get(idx)
                    if up is not None and (inp.get("type") == out_type or out_type == "*" or inp.get("type") == "*"):
                        return _trace(up, seen)
                for idx in sorted(incoming.get(src_id, {}).keys()):
                    return _trace(incoming[src_id][idx], seen)
                return None
            return (src_id, src_slot)

        api_nodes: dict[str, dict[str, Any]] = {}
        for fqid, n in flat_nodes.items():
            ntype = n["type"]
            if n.get("mode", 0) in (2, 4) or ntype == "Reroute":
                continue
            node_info = self.object_info.get(ntype)
            if node_info is None:
                continue

            widgets = _extract_node_widgets(n, node_info)
            inputs_out: dict[str, Any] = dict(widgets)

            for slot_i, inp in enumerate(n.get("inputs", [])):
                iname = inp.get("name", "")
                if ntype == "DaSiWa_NodeStatusSwitch" and iname.startswith("target_"):
                    continue
                ref = incoming.get(fqid, {}).get(slot_i)
                if ref is None:
                    continue
                traced = _trace(ref)
                if traced is None:
                    continue
                if traced[0] == "CONST":
                    if traced[1] is not None:
                        inputs_out[iname] = traced[1]
                else:
                    inputs_out[iname] = [traced[0], traced[1]]

            api_nodes[fqid] = {
                "class_type": ntype,
                "inputs": inputs_out,
                "_meta": {"title": n.get("title") or ntype},
            }

        roots = [
            fqid for fqid, nd in api_nodes.items()
            if self.object_info.get(nd["class_type"], {}).get("output_node", False)
        ]
        keep: set[str] = set()
        stack = list(roots)
        while stack:
            cur = stack.pop()
            if cur in keep or cur not in api_nodes:
                continue
            keep.add(cur)
            for val in api_nodes[cur]["inputs"].values():
                if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                    if val[0] not in keep:
                        stack.append(val[0])

        return {k: api_nodes[k] for k in api_nodes if k in keep}


def _normalize_refmod_tags(prompt_text: str, refmods: list[dict[str, Any]]) -> str:
    if not refmods:
        return prompt_text
    rm_name_to_slot: dict[str, int] = {}
    slot = 0
    for rm in refmods:
        if rm.get("name") and rm.get("enabled", True):
            slot += 1
            rm_name_to_slot[str(rm["name"]).lower()] = slot
            if rm.get("label"):
                rm_name_to_slot[str(rm["label"]).strip().lower()] = slot

    def _fix_rm_tag(m: re.Match) -> str:
        raw_name = m.group(1).strip()
        s = rm_name_to_slot.get(raw_name.lower())
        return f"<RefMod {s}:{raw_name}>" if s is not None else m.group(0)

    return re.sub(r"<\s*refmod\s*:\s*([^>]+?)\s*>", _fix_rm_tag, prompt_text, flags=re.I)


def build_director_take_prompt(
    workflow_path: str,
    object_info: dict[str, Any],
    *,
    scene_id: str,
    take_index: int,
    retry_index: int,
    prompt_text: str,
    duration: float,
    seed: int | None = None,
    cast_items: list[dict[str, Any]] | None = None,
    refmods: list[dict[str, Any]] | None = None,
    use_workflow_refs: bool = False,
    continuation_source_id: str = "",
    overlap_frames: int = 22,
    width_override: int | None = None,
    height_override: int | None = None,
    force_disable_context_windows: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile either a Pure-Crafty v3.0 workflow OR Legacy Golden 01 workflow and inject take overrides."""
    with open(workflow_path, "r", encoding="utf-8") as f:
        wf = json.load(f)

    # Support already-compiled API prompt dicts as well as UI workflow JSONs
    if "nodes" in wf and isinstance(wf["nodes"], list):
        if force_disable_context_windows:
            for n in wf.get("nodes", []):
                if n.get("id") == 1512:
                    wvn = n.get("widgets_values_named")
                    if isinstance(wvn, dict) and "enabled_16" in wvn:
                        wvn["enabled_16"] = False
                    wv = n.get("widgets_values")
                    if isinstance(wv, list) and len(wv) >= 33:
                        w_idx = 0
                        for inp in n.get("inputs", []):
                            if isinstance(inp.get("widget"), dict):
                                if inp.get("name") == "enabled_16" and w_idx < len(wv):
                                    wv[w_idx] = False
                                w_idx += 1
        api = WorkflowCompiler(wf, object_info).compile()
    else:
        api = copy.deepcopy(wf)

    actual_seed = int(seed) if seed is not None else random.randint(1, 2**50)
    prefix = f"Crafty/Showrunner/{scene_id}/Take{take_index:02d}_r{retry_index}"
    is_continue = bool(continuation_source_id)
    snapped_ov = int(overlap_frames) if int(overlap_frames) in (5, 22, 39, 56, 73) else 22

    # ── PATH A: Pure-Crafty v3.0 (CraftyShowrunnerDirector) ─────────────────
    crafty_dir_id = next((k for k, v in api.items() if v["class_type"] == "CraftyShowrunnerDirector"), None)
    if crafty_dir_id is not None:
        dir_inputs = api[crafty_dir_id]["inputs"]
        try:
            orig_state = json.loads(dir_inputs.get("state_json") or "{}")
            if not isinstance(orig_state, dict):
                orig_state = {}
        except Exception:
            orig_state = {}

        if use_workflow_refs:
            final_cast = orig_state.get("cast_items") or orig_state.get("refs") or []
            final_refmods = orig_state.get("refmods") or []
        else:
            final_cast = [
                {
                    "type": ci.get("type", "image"),
                    "filename": ci["filename"],
                    "label": ci.get("label") or ci["filename"],
                    "enabled": bool(ci.get("enabled", True)),
                }
                for ci in (cast_items or [])
                if ci.get("filename")
            ]
            final_refmods = []
            for rm in (refmods or []):
                if rm.get("name") and len(final_refmods) < 8:
                    final_refmods.append({
                        "slot": len(final_refmods) + 1,
                        "name": rm["name"],
                        "label": str(rm.get("label") or rm["name"]).strip(),
                        "strength": max(0.0, min(1.0, float(rm.get("strength", 1.0)))),
                        "enabled": bool(rm.get("enabled", True)),
                    })
            prompt_text = _normalize_refmod_tags(prompt_text, final_refmods)

        has_refs = any(i.get("enabled", True) for i in final_cast) or any(r.get("enabled", True) for r in final_refmods)
        # Save the user's first/last-frame intent in Studio as well as on the canvas.
        use_anchors = use_workflow_refs and dir_inputs.get("mode") == "FL2VA"
        mode = "FL2VA" if use_anchors else ("REF2VA" if has_refs else "T2VA")

        new_state = {
            "cast_items": final_cast,
            "refmods": final_refmods,
            "continuity": {
                "session_id": scene_id,
                "operation": "continue" if is_continue else "new",
                "source_clip_id": continuation_source_id if is_continue else "",
                "overlap_frames": snapped_ov,
                "save_checkpoint": True,
            },
        }
        if use_anchors:
            for key in ("first_frame", "last_frame"):
                if orig_state.get(key):
                    new_state[key] = orig_state[key]
            if not any(new_state.get(k) or dir_inputs.get(k) for k in ("first_frame", "last_frame")):
                raise ValueError("FL2VA needs a first or last frame. Connect one in the saved workflow.")
        dir_inputs["mode"] = mode
        dir_inputs["prompt"] = prompt_text
        dir_inputs["duration"] = float(duration)
        if width_override:
            dir_inputs["width"] = max(32, int(round(int(width_override) / 32.0)) * 32)
        if height_override:
            dir_inputs["height"] = max(32, int(round(int(height_override) / 32.0)) * 32)
        dir_inputs["state_json"] = json.dumps(new_state, ensure_ascii=False)

        # Inject seed into CraftySeedControl (or fallback RandomNoise / KSampler)
        seed_id = next((k for k, v in api.items() if v["class_type"] == "CraftySeedControl"), None)
        if seed_id:
            api[seed_id]["inputs"]["seed"] = actual_seed
            api[seed_id]["inputs"]["mode"] = "fixed"
        else:
            for k, v in api.items():
                if v["class_type"] == "RandomNoise" and "noise_seed" in v["inputs"]:
                    v["inputs"]["noise_seed"] = actual_seed
                elif "seed" in v["inputs"] and isinstance(v["inputs"]["seed"], int):
                    v["inputs"]["seed"] = actual_seed

        # Set output prefix on CraftyVideoCombine
        combine_ids = [k for k, v in api.items() if v["class_type"] == "CraftyVideoCombine"]
        main_combine = combine_ids[0] if combine_ids else None
        if main_combine:
            api[main_combine]["inputs"]["filename_prefix"] = prefix
            api[main_combine]["inputs"]["save_first_frame"] = True
            api[main_combine]["inputs"]["save_last_frame"] = True

        vault_id = next(
            (k for k, v in api.items() if v["class_type"] in ("CraftyContinuityVault", "CraftyH3SamplerEngine")),
            None,
        )
        meta = {
            "workflow_kind": "pure_crafty",
            "seed": actual_seed,
            "mode": mode,
            "director_node": crafty_dir_id,
            "vault_node": vault_id,
            "combine_node": main_combine,
            "filename_prefix": prefix,
            "width": dir_inputs.get("width"),
            "height": dir_inputs.get("height"),
            "duration": float(duration),
            "is_continue": is_continue,
            "source_id": continuation_source_id,
        }
        return api, meta

    # ── PATH B: Legacy Golden 01 (MiniMaxH3Director) ────────────────────────
    dir_id = next((k for k, v in api.items() if v["class_type"] == "MiniMaxH3Director"), None)
    if dir_id is None:
        raise RuntimeError(
            "Could not locate CraftyShowrunnerDirector (Pure-Crafty v3.0) or MiniMaxH3Director (Legacy) in workflow."
        )

    seed_id = next((k for k, v in api.items() if v["class_type"] in ("CraftySeedControl", "DaSiWa_SeedControl")), None)
    combine_ids = [k for k, v in api.items() if v["class_type"] in ("CraftyVideoCombine", "DaSiWa_EnhancedVideoCombine")]

    if seed_id:
        api[seed_id]["inputs"]["seed"] = actual_seed
        if "seed_mode" in api[seed_id]["inputs"]:
            api[seed_id]["inputs"]["seed_mode"] = "fixed"
        if "mode" in api[seed_id]["inputs"]:
            api[seed_id]["inputs"]["mode"] = "fixed"

    dir_inputs = api[dir_id]["inputs"]
    try:
        orig_tl = json.loads(dir_inputs.get("timeline_data") or "{}")
    except Exception:
        orig_tl = {}
    if not isinstance(orig_tl, dict):
        orig_tl = {}

    if use_workflow_refs:
        items = orig_tl.get("items", [])
        rmods = orig_tl.get("refmods", [])
    else:
        items = []
        for idx, ci in enumerate(cast_items or []):
            if ci.get("filename"):
                items.append({
                    "id": f"cast_{idx + 1}",
                    "type": ci.get("type", "image"),
                    "value": ci["filename"],
                    "enabled": bool(ci.get("enabled", True)),
                    "order": idx,
                })
        rmods = []
        for rm in (refmods or []):
            if rm.get("name") and len(rmods) < 8:
                slot = len(rmods) + 1
                rmods.append({
                    "slot": slot,
                    "name": rm["name"],
                    "description": str(rm.get("notes") or rm.get("label") or "").strip(),
                    "strength": max(0.0, min(1.0, float(rm.get("strength", 1.0)))),
                    "enabled": bool(rm.get("enabled", True)),
                })
        prompt_text = _normalize_refmod_tags(prompt_text, refmods or [])

    has_refs = any(i.get("enabled", True) for i in items) or any(r.get("enabled", True) for r in rmods)
    mode = "REF2VA" if has_refs else "T2VA"

    continuity_cfg = {
        "version": 3,
        "session": scene_id,
        "operation": "continue" if is_continue else "new",
        "capture": True,
        "output_mode": "segment",
        "use_references": bool(has_refs),
        "overlap_frames": snapped_ov,
        "source_kind": "checkpoint",
        "source_id": continuation_source_id if is_continue else "",
        "source_video_id": "",
        "duration_seconds": float(duration),
        "continuation_prompt": prompt_text if is_continue else "",
        "idea": "",
    }
    new_tl = {
        "version": 1,
        "items": items,
        "refmods": rmods,
        "prompt_blocks": [],
        "resolution": orig_tl.get("resolution", {"input_scaling": "Match Canvas (Auto)"}),
        "continuity": continuity_cfg,
    }
    new_builder = {
        "mode": mode,
        "duration": float(duration),
        "prompt_mode": "simple",
        "simple_prompt": prompt_text,
    }
    dir_inputs["mode"] = mode
    dir_inputs["prompt"] = prompt_text
    dir_inputs["duration"] = float(duration)
    if width_override:
        dir_inputs["width"] = int(width_override)
    if height_override:
        dir_inputs["height"] = int(height_override)
    dir_inputs["timeline_data"] = json.dumps(new_tl, ensure_ascii=False)
    dir_inputs["builder_state"] = json.dumps(new_builder, ensure_ascii=False)
    dir_inputs.pop("external_prompt_overwrite", None)

    main_combine = "2568" if "2568" in combine_ids else (combine_ids[0] if combine_ids else None)
    if main_combine:
        api[main_combine]["inputs"]["filename_prefix"] = prefix
        api[main_combine]["inputs"]["save_first_frame"] = True
        api[main_combine]["inputs"]["save_last_frame"] = True

    meta = {
        "workflow_kind": "legacy_h3",
        "seed": actual_seed,
        "mode": mode,
        "director_node": dir_id,
        "combine_node": main_combine,
        "filename_prefix": prefix,
        "width": dir_inputs.get("width"),
        "height": dir_inputs.get("height"),
        "duration": float(duration),
        "is_continue": is_continue,
        "source_id": continuation_source_id,
    }
    return api, meta


def validate_compiled_prompt(api: dict[str, Any], object_info: dict[str, Any]) -> list[str]:
    """Validate every node, required input, and link against live ComfyUI /object_info."""
    errors = []
    for nid, nd in api.items():
        ct = nd["class_type"]
        info = object_info.get(ct)
        if not info:
            errors.append(f"Node {nid}: unknown class_type {ct}")
            continue
        req = info.get("input", {}).get("required", {})
        for rname, rspec in req.items():
            rtype = rspec[0] if isinstance(rspec, (list, tuple)) and rspec else rspec
            if rtype == "COMFY_AUTOGROW_V3":
                if not any(k.startswith(f"{rname}.") for k in nd["inputs"]):
                    errors.append(f"Node {nid} ({ct}): missing autogrow inputs '{rname}.*'")
                continue
            if rname not in nd["inputs"]:
                errors.append(f"Node {nid} ({ct}): missing required input '{rname}'")
        for iname, val in nd["inputs"].items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                src_id, src_slot = val
                if src_id not in api:
                    errors.append(f"Node {nid} ({ct}).{iname}: links to missing node {src_id}")
                else:
                    src_ct = api[src_id]["class_type"]
                    src_outs = object_info.get(src_ct, {}).get("output", [])
                    if src_slot >= len(src_outs):
                        errors.append(f"Node {nid} ({ct}).{iname}: slot {src_slot} out of range for {src_id} ({src_ct})")
    state: dict[str, int] = {}

    def _dfs(u: str) -> bool:
        state[u] = 1
        for val in api[u]["inputs"].values():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] in api:
                v = val[0]
                if state.get(v) == 1:
                    errors.append(f"Cycle detected involving {u} -> {v}")
                    return True
                if state.get(v, 0) == 0 and _dfs(v):
                    return True
        state[u] = 2
        return False

    for nid in api:
        if state.get(nid, 0) == 0:
            _dfs(nid)
    return errors
