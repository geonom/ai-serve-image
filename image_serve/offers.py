"""Which download fits this machine and which one per task the plugin suggests (plugin contract `install`: optional
`tasks`, `fits`, `suggested`, `why` per item, ai-serve docs/contracts/plugins.md, added 2026-12-08).

Why: on the owner's Mac test (2026-12-08) installing this plugin from the Playground's video page downloaded 9.3 GB
of an image model. Pages now show a checklist filtered by task with the suggested items ticked; nothing is downloaded
unasked.

Rules (pure; the machine's facts come from config.machine()):
- `fits`: the bundle's `need_mb` (bundles.BUNDLES, an estimate: the largest model file ComfyUI holds at once plus
  room for sampling, or a measured peak) against the memory models can use here -- the largest NVIDIA card's VRAM,
  Metal's share of a Mac's unified memory (metal_share_mb), or RAM without a GPU. A bundle that can't run on this
  kind of machine (`runs_on`) doesn't fit, whatever the memory. Memory unknown: fits = None.
- `suggested`: at most one bundle per task (SUGGEST_TASKS), never an add-on (`needs`): a bundle for that task that is
  already here wins (nothing new to download), else the first in BUNDLES' order (best first) that fits or whose fit
  is unknown -- never one marked `untried_on` this kind of machine. Without a GPU only tasks that are quick on a CPU (CPU_TASKS) get a pick; video never.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Set

SUGGEST_TASKS = ("image", "edit", "video", "music", "sfx", "cutout")
CPU_TASKS = ("cutout", "sfx")            # seconds on a CPU (SFX measured 8 s on a Mac's CPU); a picture takes minutes
KINDS = ("nvidia", "apple", "cpu")


@dataclass(frozen=True)
class Machine:
    kind: str                            # nvidia | apple | cpu
    memory_mb: Optional[int]             # largest card's VRAM / Metal's share / RAM; None = unknown


def metal_share_mb(ram_mb: int, wired_limit_mb: Optional[int] = None) -> int:
    """What Metal lets the GPU use of a Mac's unified memory: the Mac's own limit (`sysctl iogpu.wired_limit_mb`)
    when set, else macOS's default -- about two thirds up to 36 GB, three quarters above (as ai-serve's gateway)."""
    if wired_limit_mb and wired_limit_mb > 0:
        return int(wired_limit_mb)
    return int(ram_mb * 2 / 3) if ram_mb <= 36 * 1024 else int(ram_mb * 3 / 4)


def _gb(mb: int) -> int:
    return max(1, round(mb / 1024))


def _fit(info: Mapping[str, Any], m: Machine):
    """(fits, why) from memory and platform alone."""
    runs_on = info.get("runs_on")
    if runs_on and m.kind not in runs_on:
        return False, info.get("runs_on_why") or "doesn't run on this kind of machine"
    # a kind of machine may need more than the estimate: a Mac's unified memory holds what a card frees (LTX on a
    # 24 GB Mac: ~18.5 GB measured where a 16 GB card was enough -- owner's Mac test 2026-12-08)
    need = int(info.get(f"need_mb_{m.kind}") or info["need_mb"])
    if m.memory_mb is None:
        return None, f"needs ~{_gb(need)} GB; this machine's memory isn't known"
    have, fits = _gb(m.memory_mb), need <= m.memory_mb
    if not fits and m.kind == "apple" and m.kind in (info.get("slow_over_on") or ()):
        # past the share a Mac gives its GPU it swaps, it doesn't fail (owner 2026-12-08: "LTX würde laufen, aber
        # halt lange brauchen") -- offered as slow, never ticked (decide() leaves SLOW out)
        note = (info.get("note") or {}).get(m.kind)
        return True, (f"slow here: needs ~{_gb(need)} GB, this Mac gives its GPU {have}, the rest swaps"
                      + (f"; {note}" if note else "")) + SLOW
    if m.kind == "nvidia":
        why = f"fits in {have} GB on the GPU (needs ~{_gb(need)} GB)" if fits else f"needs ~{_gb(need)} GB, this GPU has {have}"
    elif m.kind == "apple":
        why = (f"fits in the {have} GB this Mac gives its GPU (needs ~{_gb(need)} GB)" if fits
               else f"needs ~{_gb(need)} GB, this Mac gives its GPU {have}")
    else:
        if "video" in info["tasks"]:
            return fits, "no GPU here: a video would take hours on the CPU"
        why = (f"no GPU here: fits in {have} GB of RAM, but runs slowly on the CPU" if fits
               else f"needs ~{_gb(need)} GB, this machine has {have} GB of RAM")
    if fits and m.kind in (info.get("untried_on") or ()):
        why += "; not tried " + _ON.get(m.kind, f"on {m.kind}") + " yet"
    note = (info.get("note") or {}).get(m.kind)
    if note:
        why += f"; {note}"
    return fits, why


_ON = {"apple": "on a Mac", "nvidia": "on an NVIDIA GPU", "cpu": "on a CPU"}


SLOW = " (slow)"   # the end of a `why` that marks a fit as slow -- such a bundle is never the suggestion


def decide(bundles: Mapping[str, Mapping[str, Any]], machine: Machine, installed: Set[str]) -> Dict[str, Dict[str, Any]]:
    """bundle id -> {tasks, fits, suggested, why} for every bundle (BUNDLES' order = preference per task)."""
    out: Dict[str, Dict[str, Any]] = {}
    for b, info in bundles.items():
        fits, why = _fit(info, machine)
        if info.get("needs"):
            needs = bundles.get(info["needs"], {}).get("label", info["needs"])
            why = f"an add-on for {needs}; not needed to start -- {why}"
        out[b] = {"tasks": list(info["tasks"]), "fits": fits, "suggested": False, "why": why}
    for task in SUGGEST_TASKS:
        if machine.kind == "cpu" and task not in CPU_TASKS:
            continue
        # never ticked: an add-on, one that doesn't fit, or one never tried on this kind of machine (shown with why)
        candidates = [b for b, info in bundles.items() if task in info["tasks"] and not info.get("needs")
                      and out[b]["fits"] is not False and machine.kind not in (info.get("untried_on") or ())
                      and not out[b]["why"].endswith(SLOW)]
        here = [b for b in candidates if b in installed]
        pick = (here or candidates or [None])[0]
        if pick and not out[pick]["suggested"]:
            out[pick]["suggested"] = True
            out[pick]["why"] = (out[pick]["why"] + f" -- the pick for {task} here")[:200]
    return out
