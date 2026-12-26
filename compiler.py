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

from .adapters.minimax_h3 import (
    change_tags, filter_and_remap_refs_for_prompt, name_refmods_by_number, number_references, speaks_h3,
)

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


def fetch_object_info(comfy_url: str, node: str = "") -> dict[str, Any]:
    url = comfy_url.rstrip("/") + "/object_info" + (f"/{node}" if node else "")
    req = urllib.request.Request(url, headers={"User-Agent": "CraftyLLMShowrunner/2.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def read_workflow(path: Any) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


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
        spec = spec_map.get(name)
        t = spec[0] if isinstance(spec, (list, tuple)) and spec else None
        # A panel is saved as one more value, "", after the settings. In a file from before a setting existed, that stands in its place
        of_panel = val == "" and (t in ("INT", "FLOAT", "BOOLEAN") or isinstance(t, list) and "" not in t)
        if name not in out and not of_panel:
            out[name] = val
        idx += 1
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


def _refmods_by_slot(prompt: str, cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> str:
    """The older MiniMaxH3Director counts RefMods apart from the cast: <Picture 3-5> has to be <RefMod 1:Name> for it."""
    cast = [c for c in cast if c.get("enabled", True) and c.get("filename")]
    mods = [r for r in refmods if r.get("enabled", True) and r.get("name")]
    slots = {
        (kind, n): f"<RefMod {slot}:{rm.get('label') or rm['name']}>"
        for slot, (rm, numbers) in enumerate(number_references(cast, mods)[len(cast):], 1) for kind, span in numbers.items() for n in span
    }
    return change_tags(
        name_refmods_by_number(prompt, cast, refmods),
        lambda kind, numbers, _label: next((slots[kind, n] for n in numbers if (kind, n) in slots), None),
    )


# ── What a workflow renders with ────────────────────────────────────────────

_LORA_SLOTS = 6
_LORA_LOADERS = {"LoraLoaderModelOnly": ("lora_name", "strength_model"), "LoraLoader": ("lora_name", "strength_model", "strength_clip")}
_MODEL_FILE = re.compile(r"\.(safetensors|sft|gguf|ckpt|pth?|bin)$", re.IGNORECASE)


def _active_nodes(workflow: dict[str, Any]) -> list[tuple[str, dict[str, Any], list[Any]]]:
    """(type, values by name, all values) of the nodes that run, in a saved workflow or in an API prompt."""
    if not isinstance(workflow.get("nodes"), list):
        return [
            (n["class_type"], n["inputs"], list(n["inputs"].values()))
            for n in workflow.values() if isinstance(n, dict) and "class_type" in n and isinstance(n.get("inputs"), dict)
        ]
    graphs = [workflow, *((workflow.get("definitions") or {}).get("subgraphs") or [])]
    found = []
    for n in (n for graph in graphs for n in graph.get("nodes") or [] if n.get("mode", 0) not in (2, 4)):
        values, named = n.get("widgets_values") or [], dict(n.get("widgets_values_named") or {})
        values = list(values.values()) if isinstance(values, dict) else values
        names = _LORA_LOADERS.get(n["type"], ())
        if n["type"] == "CraftyLoraStacker":
            names = [f"{what}_{i}" for i in range(1, _LORA_SLOTS + 1) for what in ("lora", "strength", "enabled")]
        elif n["type"] == "CraftyTextEncoderLoader":
            names = ["clip_name", "clip_type", "enable_platos_key"]
        elif n["type"] in ("UNETLoader", "UnetLoaderGGUF"):
            names = ["unet_name"]
        elif n["type"] == "CraftyShowrunnerDirector":
            names = ["model_adapter", "mode", "width", "height"]
        elif n["type"] == "CraftyH3SamplerEngine":
            names = ["steps", "sampler_name", "scheduler", "denoise", "video_shift", "audio_shift", "spark_mode", "spark_keep_percent",
                     "spark_start_percent", "pure_clean_finish", "pure_finish_steps", "enable_hires_regen", "regen_target"]
        found.append((n["type"], {**dict(zip(names, values)), **named}, values))
    return found


def workflow_parts(workflow: dict[str, Any]) -> dict[str, Any]:
    """What the Studio has to know about a workflow: its checkpoint, its LoRAs and whether more can be added, its other model files,
    the size of its canvas, how large its text encoder sees references, its steps, the target of its Hi-Res pass or "off", what that
    pass is made with, and all settings of its engine."""
    loras: list[dict[str, Any]] = []
    files: set[str] = set()
    canvas, platos_key, reference_size, steps, hires, refiner, model, text_encoder = (1376, 768), True, "auto", 8, "off", {}, "", ""
    engine: dict[str, Any] = {}
    nodes = _active_nodes(workflow)
    for kind, named, values in nodes:
        if kind == "CraftyShowrunnerDirector":
            canvas = tuple(int(named[k]) if isinstance(named.get(k), (int, float)) else d for k, d in (("width", 1376), ("height", 768)))
        elif kind == "CraftyTextEncoderLoader":
            text_encoder = str(named.get("clip_name") or "")
            platos_key = bool(named.get("enable_platos_key", True)) and not speaks_h3(text_encoder)
            reference_size = str(named.get("reference_size") or "auto")
        elif kind == "CraftyH3SamplerEngine":
            steps = int(named["steps"]) if isinstance(named.get("steps"), (int, float)) else steps
            hires = str(named.get("regen_target") or "Original") if named.get("enable_hires_regen") is True else "off"
            refiner = {key: named[key] for key in HIRES_SETTINGS if key in named}
            engine = {key: value for key, value in named.items() if isinstance(value, (str, int, float))}
        elif kind in ("UNETLoader", "UnetLoaderGGUF"):
            model = model or str(named.get("unet_name") or "")
        if kind == "CraftyLoraStacker":
            slots = [(named.get(f"lora_{i}"), named.get(f"strength_{i}", 1.0), named.get(f"enabled_{i}", True)) for i in range(1, _LORA_SLOTS + 1)]
        elif kind in _LORA_LOADERS:
            slots = [(named.get("lora_name"), named.get("strength_model", 1.0), True)]
        else:
            if kind != "CraftyH3SamplerEngine":  # its Hi-Res LoRA is one of the engine settings
                files.update(v for v in values if isinstance(v, str) and _MODEL_FILE.search(v))
            continue
        loras += [
            {"name": str(name), "strength": float(strength or 0), "enabled": bool(enabled)}
            for name, strength, enabled in slots if name and str(name) not in ("None", "(none)")
        ]
    return {
        "loras": loras, "files": sorted(files), "takes_loras": any(kind == "CraftyLoraStacker" for kind, *_ in nodes),
        "canvas": canvas, "platos_key": platos_key, "reference_size": reference_size, "steps": steps, "hires": hires, "refiner": refiner, "model": model,
        "text_encoder": text_encoder, "engine": engine,
    }


def _same_file(a: Any, b: Any) -> bool:
    return str(a).replace("\\", "/").lower() == str(b).replace("\\", "/").lower()


def loras_for_take(scene: dict[str, Any], take: dict[str, Any], of_workflow: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The LoRAs of one take: those of the scene, or else of the workflow, with what the take changes about them
    ({name: strength}, 0 for off). None if nobody has changed anything, so the workflow stays as it is."""
    chosen, changes = scene.get("loras"), take.get("loras") or {}
    if chosen is None and not changes:
        return None
    result = []
    for lora in of_workflow if chosen is None else chosen:
        strength = next((float(s) for name, s in changes.items() if _same_file(name, lora["name"])), None)
        if strength is not None:
            lora = {**lora, "strength": strength or lora["strength"], "enabled": strength != 0}
        result.append(lora)
    return result


def _as_comfy_names_it(name: str, node: str, key: str, object_info: dict[str, Any]) -> str | None:
    """A file under the name that ComfyUI has for it in this field of a node, or None if it does not find it."""
    spec = ((object_info.get(node) or {}).get("input", {}).get("required", {}).get(key) or [None])[0]
    return next((known for known in spec if _same_file(known, name)), None) if isinstance(spec, list) else name


def _set_loras(api: dict[str, Any], loras: list[dict[str, Any]], object_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Put these LoRAs into the workflow and nothing else. Returns the ones that are on."""
    on = [lora for lora in loras if lora.get("enabled", True) and float(lora.get("strength", 1.0)) != 0]
    stacker = next((n["inputs"] for n in api.values() if n["class_type"] == "CraftyLoraStacker"), None)
    if stacker is None:
        loaders = [n for n in api.values() if n["class_type"] in _LORA_LOADERS]
        for lora in on:
            if not any(_same_file(n["inputs"].get("lora_name"), lora["name"]) for n in loaders):
                raise ValueError(f"Your workflow has no Crafty LoRA Stacker, so {lora['name']} cannot be added. Add one between the model and the engine, as in workflow 01.")
        for n in loaders:
            strength = next((float(lora["strength"]) for lora in on if _same_file(n["inputs"].get("lora_name"), lora["name"])), 0.0)
            n["inputs"].update({key: strength for key in _LORA_LOADERS[n["class_type"]][1:]})
        return on
    if len(on) > _LORA_SLOTS:
        raise ValueError(f"A take can use {_LORA_SLOTS} LoRAs. Switch {len(on) - _LORA_SLOTS} of them off.")
    for i in range(1, _LORA_SLOTS + 1):
        lora = on[i - 1] if i <= len(on) else {"name": "None", "strength": 1.0}
        name = _as_comfy_names_it(lora["name"], "CraftyLoraStacker", "lora_1", object_info)
        if name is None:
            raise ValueError(f"{lora['name']} is not in ComfyUI's loras folder. Choose another LoRA, or switch it off.")
        stacker.update({f"lora_{i}": name, f"strength_{i}": float(lora["strength"]), f"enabled_{i}": True})
    return on


def _checkpoint(api: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """The node that reads the checkpoint of the engine, and the name of its input for the file."""
    look, seen = [k for k, n in api.items() if n["class_type"] == "CraftyH3SamplerEngine"], set()
    while look:
        nid = look.pop(0)
        if nid in seen or nid not in api:
            continue
        seen.add(nid)
        inputs = api[nid]["inputs"]
        if key := next((k for k in ("unet_name", "ckpt_name", "model_name") if isinstance(inputs.get(k), str)), None):
            return api[nid], key
        look += [v[0] for k, v in inputs.items() if k.startswith("model") and isinstance(v, list) and len(v) == 2]
    return None


def _set_model(api: dict[str, Any], name: str, object_info: dict[str, Any]) -> str:
    """Render with this checkpoint, or with the one in the workflow if there is no name. Returns which one that is."""
    found = _checkpoint(api)
    if not name:
        return found[0]["inputs"][found[1]] if found else ""
    if found is None:
        raise ValueError("No node in your workflow loads a checkpoint for the engine, so another one cannot be used here.")
    node, key = found
    known = _as_comfy_names_it(name, node["class_type"], key, object_info)
    if known is None:
        raise ValueError(f"{name} is not among the models that ComfyUI finds. Choose another one.")
    node["inputs"][key] = known
    return known


def _set_text_encoder(api: dict[str, Any], name: str, object_info: dict[str, Any]) -> str:
    """Read the prompt and the references with this text encoder, or with the one in the workflow if there is no name. Returns which
    one that is. It gets Plato's Key when it needs it."""
    loader = next((n["inputs"] for n in api.values() if n["class_type"] == "CraftyTextEncoderLoader"), None)
    if not name:
        return str(loader.get("clip_name") or "") if loader else ""
    if loader is None:
        raise ValueError("Your workflow has no Crafty Text Encoder, so another one cannot be used here. Workflow 01 has it.")
    known = _as_comfy_names_it(name, "CraftyTextEncoderLoader", "clip_name", object_info)
    if known is None:
        raise ValueError(f"{name} is not among the text encoders that ComfyUI finds. Choose another one.")
    if bool(loader.get("enable_platos_key", True)) == speaks_h3(known):
        loader.update(enable_platos_key=not speaks_h3(known), enable_vision_key=not speaks_h3(known))
    loader["clip_name"] = known
    return known


def _only_what_the_director_feeds(api: dict[str, Any], object_info: dict[str, Any]) -> dict[str, Any]:
    """A canvas can hold more than the take: a second workflow beside it, a preview of something else. Leave those out."""
    sources = {k: {v[0] for v in n["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)} for k, n in api.items()}

    def upstream(start: str) -> set[str]:
        seen, stack = set(), [start]
        while stack:
            if (node := stack.pop()) in sources and node not in seen:
                seen.add(node)
                stack.extend(sources[node])
        return seen

    director = next((k for k, n in api.items() if n["class_type"] == "CraftyShowrunnerDirector"), None)
    ends = [upstream(k) for k, n in api.items() if (object_info.get(n["class_type"]) or {}).get("output_node")]
    keep = set().union(*(nodes for nodes in ends if director in nodes))
    return {k: n for k, n in api.items() if k in keep} if keep else api


def _keep_only(api: dict[str, Any], last: str) -> None:
    """Drop every node that `last` does not need."""
    needed, look = set(), [last]
    while look:
        nid = look.pop()
        if nid not in needed:
            needed.add(nid)
            look += [v[0] for v in api[nid]["inputs"].values() if isinstance(v, list) and len(v) == 2 and v[0] in api]
    for nid in [n for n in api if n not in needed]:
        del api[nid]


def _draw_faces(
    api: dict[str, Any], films: dict[str, str], people: list[dict[str, Any]], seed: int, object_info: dict[str, Any], *,
    director: dict[str, Any], engine: dict[str, Any], save: dict[str, Any],
) -> None:
    """Put the face pass in the place of the engine. A finished take goes in, and the save node gets the same one with new faces."""
    def node(kind: str, title: str, **inputs: Any) -> dict[str, Any]:
        own = {name: spec[1]["default"] for name, spec, is_widget in _widget_specs(object_info.get(kind) or {}) if is_widget and "default" in spec[-1]}
        return {"class_type": kind, "_meta": {"title": title}, "inputs": {**own, **{name: value for name, value in inputs.items() if value is not None}}}

    for name, film in films.items():
        if film:
            api[f"crafty_{name}"] = node("CraftyMediaLoader", "The finished take", video_path=film.removesuffix(" [output]"))
    api["crafty_faces"] = node(
        "CraftyFacePass", "Faces", images=["crafty_film", 0], audio=["crafty_film", 1], fps=["crafty_film", 2],
        before=["crafty_before", 0] if films.get("before") else None, clip=director.get("clip"),
        model=engine.get("model"), video_vae=engine.get("video_vae") or director.get("vae"), audio_vae=engine.get("audio_vae") or director.get("audio_vae"),
        people=json.dumps([{"label": c.get("label"), "filename": c["filename"]} for c in people], ensure_ascii=False), seed=seed, stop_if_fine=True,
        engine_settings=json.dumps({name: value for name, value in engine.items() if not isinstance(value, list)}),
    )
    for name in ("audio", "continuity_ctx", "passthrough_video_path", "trim_leading_frames"):  # the sound is copied afterwards, as it is
        save.pop(name, None)
    save.update(images=["crafty_faces", 0], frame_rate=["crafty_film", 2])


def bridge_prompt(text: str, frames: int) -> str:
    """H3's own form for a clip between two pictures. A text that is written in it already stays as it is."""
    if "integrated_multimodal_description" in text:
        return text
    return (
        "How the reference pictures align with the target video \u2014 Picture 1 (from Shot 1) aligns with the 0.00-second mark of the "
        f"target video; Picture 2 (from Shot 1) aligns with the {frames / 24:.2f}-second mark of the target video.\n\n"
        f"integrated_multimodal_description: [Shot 1] {text.strip()}\n\n"
        "overall_soundscape: The sounds of the place go on evenly from the first moment to the last.\n\nnon_diegetic_music: N/A"
    )


# What the Hi-Res pass is made with, as the engine node calls it
HIRES_SETTINGS = {
    "regen_target": str, "regen_refiner_lora": str, "regen_lora_strength": float, "regen_refine_start": float, "regen_clean_finish": bool,
    "spark_mode": str,
}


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
    engine_overrides: dict[str, Any] | None = None,
    smart_ref_filter: bool = True,
    model: str = "",
    text_encoder: str = "",
    loras: list[dict[str, Any]] | None = None,
    overlap_anchor: str = "in_place",
    continuation_video: str = "",
    draft_clip_id: str = "",
    bridge: dict[str, str] | None = None,
    opening: str = "",
    stills: int = 0,
    ending_clip_id: str = "",
    chain_picture: str = "",
    new_clip: bool = False,
    faces: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile either a Pure-Crafty v3.0 workflow OR Legacy Golden 01 workflow and inject take overrides.

    A take goes on from `continuation_source_id` in the continuity vault, or else from the end of the file
    `continuation_video`. With `draft_clip_id`, the engine takes that saved draft instead of making a new one. A `bridge`
    {"from": video, "to": video} is the short clip that leads from the end of one take to the start of the next.

    A new shot can start with a picture, `opening`. To have some to choose from, `stills` makes that many pictures of its first
    moment instead of the video.

    With `ending_clip_id` a take ends on the last frames of that clip in the vault, because the take after it goes on from them.
    `chain_picture` is a picture or a video that starts with the first frame of a chain. A take that goes on is shown that frame.
    A draft that is finished keeps its id in the vault, unless it is to become a `new_clip`.

    `faces` {"film": video, "before": video or ""} makes no new take. It draws the small faces in this finished one again, by the
    photos of the cast. `before` is the take that it goes on from."""
    wf = read_workflow(workflow_path)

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
        api = _only_what_the_director_feeds(copy.deepcopy(wf), object_info)
    used_model, used_encoder = _set_model(api, model, object_info), _set_text_encoder(api, text_encoder, object_info)
    used_loras = _set_loras(api, loras, object_info) if loras is not None else [lora for lora in workflow_parts(api)["loras"] if lora["enabled"]]

    actual_seed = int(seed) if seed is not None else random.randint(1, 2**50)
    prefix = f"Crafty/Showrunner/{scene_id}/" + (f"Bridge_into_{take_index:02d}" if bridge else f"Take{take_index:02d}_{'faces' if faces else f'r{retry_index}'}")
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
                    "cap_short_edge": int(ci.get("cap_short_edge") or 0),
                    "max_seconds": float(ci.get("max_seconds") or 0),
                }
                for ci in (cast_items or [])
                if ci.get("filename")
            ]
            final_refmods = []
            slot = 0  # counts what is switched on, like the tags do
            for rm in (refmods or []):
                enabled = bool(rm.get("enabled", True))
                if rm.get("name") and (slot < 8 or not enabled):
                    slot += enabled
                    final_refmods.append({
                        "slot": slot,
                        "name": rm["name"],
                        "label": str(rm.get("label") or rm["name"]).strip(),
                        "strength": max(0.0, min(1.0, float(rm.get("strength", 1.0)))),
                        "enabled": enabled,
                        "inside": rm.get("inside") or {},
                    })

        if bridge:  # everybody is in the pictures at both ends already
            final_cast, final_refmods = [], []
        is_continue = is_continue or bool(continuation_video)
        has_refs = any(i.get("enabled", True) for i in final_cast) or any(r.get("enabled", True) for r in final_refmods)
        # Save the user's first/last-frame intent in Studio as well as on the canvas.
        use_anchors = use_workflow_refs and dir_inputs.get("mode") == "FL2VA" and not bridge
        mode = "FL2VA" if use_anchors or bridge else ("REF2VA" if has_refs else "T2VA")

        new_state = {
            "cast_items": final_cast,
            "refmods": final_refmods,
            "smart_ref_filter": bool(smart_ref_filter),
            "continuity": {
                "session_id": scene_id,
                "operation": "continue" if is_continue else "new",
                "source_clip_id": continuation_source_id,
                **({"source_video": continuation_video} if continuation_video else {}),
                **({"draft_clip_id": draft_clip_id, "new_clip": new_clip} if draft_clip_id else {}),
                **({"ending_clip_id": ending_clip_id} if ending_clip_id else {}),
                "overlap_frames": snapped_ov,
                "anchor": overlap_anchor,
                "save_checkpoint": not bridge,
            },
            **({"bridge": bridge} if bridge else {}),
            **({"opening": opening} if opening and not (is_continue or bridge or stills) else {}),
            **({"stills": int(stills)} if stills else {}),
            **({"chain_picture": chain_picture} if chain_picture and is_continue else {}),
        }
        if use_anchors:
            for key in ("first_frame", "last_frame"):
                if orig_state.get(key):
                    new_state[key] = orig_state[key]
            if not any(new_state.get(k) or dir_inputs.get(k) for k in ("first_frame", "last_frame")):
                raise ValueError("FL2VA needs a first or last frame. Connect one in the saved workflow.")
        dir_inputs["mode"] = mode
        dir_inputs["prompt"] = f"The target video is a single still frame: the first moment of [Shot 1].\n\n{prompt_text}" if stills else prompt_text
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

        # Apply optional live Canvas Engine / Studio overrides onto CraftyH3SamplerEngine (Hi-Res Regen, steps, etc.)
        eng_id = next((k for k, v in api.items() if v["class_type"] == "CraftyH3SamplerEngine"), None)
        eng_in = api[eng_id]["inputs"] if eng_id else {}
        if eng_id and isinstance(engine_overrides, dict) and engine_overrides:
            allowed_eng_keys = {
                "enable_hires_regen": bool,
                "regen_target": str,
                "regen_clean_finish": bool,
                "regen_refiner_lora": str,
                "regen_lora_strength": float,
                "regen_refine_start": float,
                "regen_refine_strength": float,
                "steps": int,
                "sampler_name": str,
                "scheduler": str,
                "denoise": float,
                "video_shift": float,
                "audio_shift": float,
                "spark_mode": str,
                "spark_keep_percent": float,
                "spark_start_percent": float,
                "pure_clean_finish": bool,
                "pure_finish_steps": int,
                "attention_backend": str,
                "headgroup_tuning": str,
                "head_groups": int,
                "block_input": str,
                "chunk_feed_forward": bool,
                "chunk_tokens": int,
                "final_layer": str,
                "context_windows": str,
                "context_length": int,
                "context_overlap": int,
                "evict_te_from_ram": bool,
                "regen_pieces": str,
                "small_first_steps": int,
            }
            for ek, caster in allowed_eng_keys.items():
                if ek in engine_overrides and engine_overrides[ek] is not None and engine_overrides[ek] != "":
                    try:
                        eng_in[ek] = caster(engine_overrides[ek])
                    except Exception:
                        pass
        if stills:
            if not eng_id:
                raise RuntimeError("Stills need the Crafty H3 Sampler Engine in the workflow. Workflow 01 has it.")
            main_combine = "crafty_stills"
            api[main_combine] = {
                "class_type": "SaveImage", "_meta": {"title": "Save the stills"},
                "inputs": {"images": [eng_id, 0], "filename_prefix": f"Crafty/Showrunner/{scene_id}/Stills/Take{take_index:02d}"},
            }
            _keep_only(api, main_combine)
        if faces:
            if not (eng_id and main_combine):
                raise RuntimeError("Fixing faces needs the Crafty H3 Sampler Engine and Crafty Video Combine in the workflow. Workflow 01 has both.")
            people = [c for c in filter_and_remap_refs_for_prompt(prompt_text, final_cast, final_refmods)[1] if c.get("type", "image") == "image"]
            if not people:
                raise ValueError("The cast of this take has no photos, so there is nobody to look for.")
            _draw_faces(api, faces, people, actual_seed, object_info, director=dir_inputs, engine=eng_in, save=api[main_combine]["inputs"])
            _keep_only(api, main_combine)
        applied_regen = None if not eng_id else str(eng_in.get("regen_target") or "Original") if eng_in.get("enable_hires_regen") else "Off"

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
            "hires_regen": applied_regen,
            "loras": [{"name": lora["name"], "strength": lora["strength"]} for lora in used_loras],
            "model": used_model,
            "text_encoder": used_encoder,
            "engine": {
                key: eng_in[key]
                for key in ("steps", "sampler_name", "scheduler", "video_shift", "spark_mode", *(HIRES_SETTINGS if applied_regen not in (None, "Off") else ()))
                if key in eng_in
            },
        }
        return api, meta

    # ── PATH B: Legacy Golden 01 (MiniMaxH3Director) ────────────────────────
    dir_id = next((k for k, v in api.items() if v["class_type"] == "MiniMaxH3Director"), None)
    if bridge or opening or stills or ending_clip_id or chain_picture or faces:
        what = (
            "Bridges need" if bridge else "Fixing faces needs" if faces else "Keeping an ending needs" if ending_clip_id
            else "Showing the first frame of the chain needs" if chain_picture else "Opening pictures need"
        )
        raise RuntimeError(f"{what} the Crafty Showrunner Director in the workflow. Workflow 01 has it.")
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
            if rm.get("name") and rm.get("enabled", True) and len(rmods) < 8:
                slot = len(rmods) + 1
                rmods.append({
                    "slot": slot,
                    "name": rm["name"],
                    "description": str(rm.get("notes") or rm.get("label") or "").strip(),
                    "strength": max(0.0, min(1.0, float(rm.get("strength", 1.0)))),
                    "enabled": True,
                })
        prompt_text = _refmods_by_slot(prompt_text, cast_items or [], refmods or [])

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
