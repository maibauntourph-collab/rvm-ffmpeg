"""Map a free-form Korean/English prompt to preset adjustments.

This is a deliberately simple rule-based parser — no LLM call, no
network — so the UI stays offline-friendly. Each rule pattern matches
a chunk of natural-language intent and adjusts the loaded preset
accordingly. Unknown text is ignored (the preset's existing values
stay in effect).

Examples that work::

    "황금 풍선 안쪽까지 보호"     -> widen gold protect, bigger close
    "가장자리 부드럽게 자연스럽게"  -> bump edge_feather
    "발목 깨끗하게"               -> stronger spill suppression
    "벽 빨강 더 강하게 빼"         -> raise r_dominance + lower lab_red_a
    "폴카닷 살려"                 -> tighten kill so small reds survive
    "soft edges"                  -> bump edge_feather
    "preserve gold balloon"       -> widen gold protect
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import List, Tuple

from .preset import Preset, ProtectedObject


_RULES: List[Tuple[str, str]] = [
    # (regex, description for log)
    (r"황금|gold|풍선", "widen-gold"),
    (r"부드럽|natural|자연|soft|smooth|blend", "soften-edges"),
    (r"발목|ankle|skin", "tighten-spill"),
    (r"벽\s*빨강|wall\s*red|trapped|갭|gap|줄.*사이|between\s*ropes", "stronger-wall-kill"),
    (r"폴카닷|polka\s*dots?|패턴|pattern|costume|살려|preserve.*pattern",
     "preserve-small-reds"),
    (r"머리|hair|모발", "widen-hair"),
    (r"의자|swing|seat|털|fur", "widen-fur"),
    (r"섀도우|shadow|그림자|음영", "shadow-tolerance"),
    (r"하이라이트|highlight|반사|reflect|리플렉", "highlight-tolerance"),
]


def parse_prompt(prompt: str, preset: Preset) -> Tuple[Preset, List[str]]:
    """Apply each matching rule to ``preset`` and return the new preset
    plus a human-readable list of what changed."""
    if not prompt or not prompt.strip():
        return preset, []
    text = prompt.strip().lower()
    actions: List[str] = []
    p = preset

    matched = {tag for pattern, tag in _RULES if re.search(pattern, text)}

    if "widen-gold" in matched:
        p = _adjust_object(p, "gold balloon", widen_close=6, widen_dilate=3,
                           lower_v_to=30, lower_s_to=30)
        actions.append("Gold balloon: protect HSV widened, close+3, dilate+2")

    if "soften-edges" in matched:
        p = replace(p, edge_feather=max(p.edge_feather, 6))
        actions.append("Edge feather raised to 6 for natural blend")

    if "tighten-spill" in matched:
        p = replace(p, spill=max(p.spill, 0.65),
                       interior_spill=max(p.interior_spill, 0.75))
        actions.append("Despill strengthened (edge=0.65, interior=0.75)")

    if "stronger-wall-kill" in matched:
        p = replace(p,
                    r_dominance=max(p.r_dominance, 1.6),
                    lab_red_a=p.lab_red_a if p.lab_red_a > 0 and p.lab_red_a <= 130 else 130)
        actions.append("Wall-kill tightened: r_dominance≥1.6, lab_red_a=130")

    if "preserve-small-reds" in matched:
        p = replace(p, r_dominance=min(p.r_dominance or 99.0, 1.85),
                       min_trapped_size=max(p.min_trapped_size, 600))
        actions.append("Small-red protection raised; "
                       "min_trapped_size≥600, r_dominance≤1.85")

    if "widen-hair" in matched:
        p = _adjust_object(p, "dark hair", widen_close=2, widen_dilate=1,
                           lower_v_to=p.objects[0].hsv_lower[2] if p.objects else 0)
        actions.append("Hair: close+2, dilate+1")

    if "widen-fur" in matched:
        p = _adjust_object(p, "teal swing seat (fur)",
                           widen_close=4, widen_dilate=3, lower_s_to=40)
        actions.append("Teal fur: protect S widened, close+4, dilate+3")

    if "shadow-tolerance" in matched:
        p = replace(p, lab_red_a=min(p.lab_red_a or 130, 130),
                       protect_close=p.protect_close + 4)
        actions.append("Shadow tolerance: lab_red_a≤130, protect_close+4")

    if "highlight-tolerance" in matched:
        p = replace(p, protect_dilate=p.protect_dilate + 2,
                       interior_spill=max(p.interior_spill, 0.7))
        actions.append("Highlight tolerance: protect_dilate+2, interior_spill≥0.7")

    return p, actions


def _adjust_object(p: Preset, name: str,
                   widen_close: int = 0, widen_dilate: int = 0,
                   lower_v_to: int | None = None,
                   lower_s_to: int | None = None) -> Preset:
    new_objects = []
    for obj in p.objects:
        if obj.name != name:
            new_objects.append(obj)
            continue
        h_lo, s_lo, v_lo = obj.hsv_lower
        if lower_v_to is not None:
            v_lo = min(v_lo, lower_v_to)
        if lower_s_to is not None:
            s_lo = min(s_lo, lower_s_to)
        new_objects.append(ProtectedObject(
            name=obj.name,
            hsv_lower=(h_lo, s_lo, v_lo),
            hsv_upper=obj.hsv_upper,
            close_px=(obj.close_px or 9) + widen_close,
            dilate_px=(obj.dilate_px or 3) + widen_dilate,
            feather_px=obj.feather_px,
        ))
    return replace(p, objects=new_objects)
