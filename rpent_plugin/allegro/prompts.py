"""Lento's LIBERO system prompt, minimally edited for the Allegro hand.

We start from the exact prompt Lento was trained with and only rewrite the
gripper-specific sentences, so everything else (motion, Molmo pointing,
history layout) stays word-for-word what Lento already knows.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from robots.libero import prompt_bundle as _libero_bundle
from robots.libero.lento import prompts as _lento_prompts
from rpent.prompt.stateless_code import StatelessToolPresentation

# (old, new) pairs; every pair must match, so a changed upstream prompt fails loudly
_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "Control this LIBERO Panda through persistent Python cells.",
        "Control this Allegro four-finger hand on a floating wrist through persistent Python cells.",
    ),
    (
        "Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a\n"
        "fresh observation; move the wrist camera with move_pose to inspect another view.\n"
        "The public primitives are move_pose, move_delta, set_gripper, ground,\n"
        "and finish. gripper=0 or 'hold' preserves\n"
        "the actuator target/preload, not zero force. -1 opens; +1 closes.\n",
        "Use set_grasp(mode=..., aperture=1.0) to release. Each physical action returns a\n"
        "fresh observation; move the wrist camera with move_pose to inspect another view.\n"
        "The public primitives are move_pose, move_delta, set_grasp, ground,\n"
        "and finish. set_grasp(mode, aperture, force) shapes the hand: mode is pinch,\n"
        "tripod, power or lateral; aperture 0.0 closes and 1.0 opens; force is soft,\n"
        "medium or firm. The end-effector point is the grasp centre of the current mode\n"
        "(between thumb and fingertips), so move_pose targets place that point.\n"
        "The gripper argument of move_pose/move_delta still works: 'hold' or 0 keeps\n"
        "the hand as it is, -1 opens the current mode, +1 closes it.\n",
    ),
    (
        "choose gripper offset/orientation, approach with move_pose, refine with\n"
        "move_delta, close with set_gripper, and lift while holding.",
        "choose hand offset/orientation and grasp mode, approach with move_pose, refine\n"
        "with move_delta, close with set_grasp, and lift while holding.",
    ),
    (
        "Judge possession from images, finger positions and raw contact feedback yourself.\n"
        "Pad readings cover finger pads, not every robot contact; their absence alone\n"
        "does not prove an empty hand.",
        "Judge possession from images, finger closure and per-finger contact feedback yourself.\n"
        "Contact readings name the fingers touching objects (left = thumb, right = the\n"
        "other fingers); their absence alone does not prove an empty hand.",
    ),
    (
        "pitch=0 points tool Z down",
        "pitch=0 points tool Z (the palm normal) down",
    ),
    (
        "Yaw is world-Z heading of tool X, positive",
        "Yaw is world-Z heading of tool X (the finger direction), positive",
    ),
    (
        "- Carry with gripper='hold' (or numeric 0). set_gripper(+1, steps=...) closes\n"
        "  while retaining the current end-effector pose and can firm up a grip.\n"
        "  set_gripper(-1, steps=20) opens at the current pose; then retreat and inspect\n"
        "  support/placement. Omitted set_gripper steps means 5, not 20.",
        "- Carry with gripper='hold' (or numeric 0). set_grasp(mode, aperture=0.0, force)\n"
        "  closes while retaining the current wrist pose; repeat it with a higher force\n"
        "  to firm up a grip. set_grasp(mode, aperture=1.0) opens at the current pose;\n"
        "  then retreat and inspect support/placement. Choose the mode from the object:\n"
        "  pinch for small or thin items, tripod for small round items, power to wrap\n"
        "  bottles, cans and handles, lateral for flat items. Use the softest force that\n"
        "  holds without slip; slip=True or no contacts means re-grasp.",
    ),
    ("open the gripper just because", "open the hand just because"),
    ("needs a chosen gripper offset;", "needs a chosen hand offset;"),
)

# only present in one pointing mode (Molmo or pixel), so not required to match
_PIXEL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("for gripper clearance.", "for hand clearance."),
    ("choose gripper\noffset/orientation yourself.", "choose hand\noffset/orientation yourself."),
    ("Use move_pose/move_delta and set_gripper for", "Use move_pose/move_delta and set_grasp for"),
)

_SET_GRASP_DESCRIPTION = (
    "Hold the wrist pose and shape the hand: aperture 0 closes the grasp mode,\n"
    "1 opens it. Fingers stop on contact, then squeeze with the chosen force."
)


def _edit(text: str, pairs: tuple[tuple[str, str], ...], used: set[int], offset: int = 0) -> str:
    for i, (old, new) in enumerate(pairs):
        if old in text:
            text = text.replace(old, new)
            used.add(offset + i)
    return text


def _hand_tool_presentations(base: Mapping[str, StatelessToolPresentation]):
    explanation = base["move_delta"].property_descriptions["explanation"]
    out = {k: v for k, v in base.items() if k != "set_gripper"}
    out["set_grasp"] = StatelessToolPresentation(
        title="Grasp",
        description=_SET_GRASP_DESCRIPTION,
        clear_unspecified_property_descriptions=True,
        property_descriptions={
            "explanation": explanation,
            "mode": ("pinch: thumb+index tips; tripod: thumb+index+middle; power: whole "
                     "hand wraps the object; lateral: thumb against the index side."),
            "aperture": "0.0 closes, 1.0 opens fully; in between pre-shapes the hand.",
            "force": "Squeeze once fingers touch: soft, medium or firm.",
        },
    )
    return out


def stateless_code_prompt(variables: Mapping[str, object] | None = None):
    base = _lento_prompts.stateless_code_prompt(variables)
    pairs = _REPLACEMENTS + _PIXEL_REPLACEMENTS
    used: set[int] = set()
    sections = {k: _edit(v, pairs, used) if isinstance(v, str) else v for k, v in base.sections.items()}
    sections["CAPABILITIES"] = sections["CAPABILITIES"].replace("set_gripper", "set_grasp")
    fields = {"sections": sections, "tool_presentations": _hand_tool_presentations(base.tool_presentations)}
    for name in ("leading_guidance", "runtime_rules", "post_budget_guidance"):
        val = getattr(base, name)
        if isinstance(val, str):
            fields[name] = _edit(val, pairs, used)
    missing = [pairs[i][0][:60] for i in range(len(_REPLACEMENTS)) if i not in used]
    if missing:
        raise RuntimeError(f"Lento prompt changed upstream; unmatched hand edits: {missing}")
    edited = dataclasses.replace(base, **fields)
    leftover = [k for k, v in edited.sections.items() if isinstance(v, str) and "set_gripper" in v]
    if leftover:
        raise RuntimeError(f"set_gripper still mentioned in sections {leftover}")
    return edited


def code_system_prompt(variables: Mapping[str, object] | None = None) -> object:
    vars_ = variables or {}
    if vars_.get("code_api") != "lento" or vars_.get("planner") != "stateless":
        raise ValueError("the allegro robot supports only --code-api lento --planner stateless")
    return stateless_code_prompt(vars_)


system_prompt = _libero_bundle.system_prompt
user_prompt = _libero_bundle.user_prompt
