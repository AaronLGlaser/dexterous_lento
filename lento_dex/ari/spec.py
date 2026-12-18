"""Frozen spec of the Minimal-Complete Dexterous ARI (I*_dex).

Lento 1.0's four embodiment-agnostic primitives (ground, move_pose, move_delta,
finish) are passed through unchanged. set_gripper is replaced by
set_grasp(mode, aperture, force). Every step returns a compact execution
receipt that carries discretized tactile telemetry.

hand_adjust is deliberately left out for the 3-day sprint. None of the target
tasks need in-hand manipulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

GRASP_MODES: tuple[str, ...] = ("pinch", "tripod", "power", "lateral")
FORCE_LEVELS: tuple[str, ...] = ("soft", "medium", "firm")
FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring")

# Fingers that are expected to make contact in each mode. The tactile receipt
# reports actual contacts; this table is only used for success heuristics.
MODE_FINGERS: dict[str, tuple[str, ...]] = {
    "pinch": ("thumb", "index"),
    "tripod": ("thumb", "index", "middle"),
    "power": ("thumb", "index", "middle", "ring"),
    "lateral": ("thumb", "index"),
}

RECEIPT_STATUSES = ("ok", "error", "interrupted")


class ARIError(ValueError):
    """Raised for malformed primitive calls; surfaces as status='error'."""


@dataclass
class Receipt:
    status: str = "ok"
    grasp_mode: Optional[str] = None
    contacts: list[str] = field(default_factory=list)
    force_limit: bool = False
    slip: bool = False
    message: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in RECEIPT_STATUSES:
            raise ValueError(f"bad receipt status {self.status!r}")
        # canonical finger order keeps the token sequence deterministic
        self.contacts = [f for f in FINGERS if f in set(self.contacts)]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "status": self.status,
            "grasp_mode": self.grasp_mode,
            "contacts": list(self.contacts),
            "force_limit": bool(self.force_limit),
            "slip": bool(self.slip),
        }
        if self.message:
            d["message"] = self.message
        d.update(self.extra)
        return d

    def render(self) -> str:
        """Python-literal rendering, as fed back to the policy (True/False, not true/false)."""
        return repr(self.to_dict())


def validate_set_grasp(mode: Any, aperture: Any, force: Any) -> tuple[str, float, str]:
    if not isinstance(mode, str) or mode not in GRASP_MODES:
        raise ARIError(f"mode must be one of {list(GRASP_MODES)}, got {mode!r}")
    if isinstance(aperture, bool) or not isinstance(aperture, (int, float)):
        raise ARIError(f"aperture must be a float in [0.0, 1.0], got {aperture!r}")
    aperture = float(aperture)
    if not 0.0 <= aperture <= 1.0:
        raise ARIError(f"aperture must be in [0.0, 1.0], got {aperture}")
    if not isinstance(force, str) or force not in FORCE_LEVELS:
        raise ARIError(f"force must be one of {list(FORCE_LEVELS)}, got {force!r}")
    return mode, aperture, force


class DexBackend(Protocol):
    """What a simulator (or a real rig) has to implement to serve I*_dex."""

    def ground(self, *args: Any, **kwargs: Any) -> Any: ...
    def move_pose(self, *args: Any, **kwargs: Any) -> Receipt: ...
    def move_delta(self, *args: Any, **kwargs: Any) -> Receipt: ...
    def set_grasp(self, mode: str, aperture: float, force: str) -> Receipt: ...
    def finish(self, *args: Any, **kwargs: Any) -> Receipt: ...


class DexARI:
    """The callable surface exposed to the policy's Python cells.

    Validates arguments, forwards them to the backend, turns errors into
    receipts, and logs every step so trajectories can be serialized.
    """

    def __init__(self, backend: DexBackend) -> None:
        self.backend = backend
        self.log: list[dict[str, Any]] = []
        self.finished = False

    def _record(self, name: str, args: tuple, kwargs: dict, result: Any) -> Any:
        rendered = result.render() if isinstance(result, Receipt) else repr(result)
        self.log.append({"call": name, "args": list(args), "kwargs": dict(kwargs), "result": rendered,
                         "raw": result})  # "raw" is for in-process consumers; drop it when serializing
        return result

    def _guard(self, name: str, fn, *args: Any, **kwargs: Any) -> Any:
        if self.finished:
            return self._record(name, args, kwargs, Receipt(status="error", message="episode already finished"))
        try:
            out = fn(*args, **kwargs)
        except ARIError as e:
            out = Receipt(status="error", message=str(e))
        return self._record(name, args, kwargs, out)

    # --- Lento 1.0 primitives (verbatim pass-through) -----------------------
    def ground(self, *args: Any, **kwargs: Any) -> Any:
        return self._guard("ground", self.backend.ground, *args, **kwargs)

    def move_pose(self, *args: Any, **kwargs: Any) -> Receipt:
        return self._guard("move_pose", self.backend.move_pose, *args, **kwargs)

    def move_delta(self, *args: Any, **kwargs: Any) -> Receipt:
        return self._guard("move_delta", self.backend.move_delta, *args, **kwargs)

    def finish(self, *args: Any, **kwargs: Any) -> Receipt:
        out = self._guard("finish", self.backend.finish, *args, **kwargs)
        self.finished = True
        return out

    # --- new dexterous primitive -------------------------------------------
    def set_grasp(self, mode: str, aperture: float = 1.0, force: str = "medium") -> Receipt:
        def call() -> Receipt:
            m, a, f = validate_set_grasp(mode, aperture, force)
            return self.backend.set_grasp(m, a, f)

        return self._guard("set_grasp", call)

    def namespace(self) -> dict[str, Any]:
        """Globals for exec()-ing a policy cell."""
        return {
            "ground": self.ground,
            "move_pose": self.move_pose,
            "move_delta": self.move_delta,
            "set_grasp": self.set_grasp,
            "finish": self.finish,
        }


# Appended to Lento's system prompt in place of the set_gripper docs.
# TODO(align): copy Lento 1.0's exact wording for the four pass-through
# primitives from its prompt template on the GPU box, so they stay verbatim.
SET_GRASP_DOC = """\
set_grasp(mode, aperture, force) -> receipt
    Configure and actuate the dexterous hand.
    mode:     "pinch"   thumb-index precision grasp (small parts, pegs)
              "tripod"  thumb-index-middle (small or irregular objects)
              "power"   whole-hand wrap (cylinders, heavy objects)
              "lateral" thumb onto side of index (thin, flat objects)
    aperture: float in [0.0, 1.0]; 1.0 = fully open pre-shape, 0.0 = closed.
              Opening (aperture > current) releases; closing conforms to the
              object and stops each finger at contact.
    force:    "soft" | "medium" | "firm" grip force limit.
    The receipt reports which fingers touch the object, whether the force limit
    was reached, and whether slip is detected, e.g.
    {'status': 'ok', 'grasp_mode': 'pinch', 'contacts': ['thumb', 'index'], 'force_limit': True, 'slip': False}
    move_pose targets the active grasp mode's contact point (TCP), not the wrist.
"""
