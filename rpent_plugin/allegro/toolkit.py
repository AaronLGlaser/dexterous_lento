"""Lento's LIBERO toolkit with the gripper swapped for an Allegro hand.

Everything Lento already knows (move_pose / move_delta with Molmo targets,
ground, finish, data.*) is inherited unchanged from LentoLiberoToolkit. The
only primitive that changes: set_gripper -> set_grasp(mode, aperture, force).
The state snapshot reports the hand (grasp mode, per-finger closure) instead
of two gripper finger positions, and per-finger contacts come through the
existing pad-contact channel (left = thumb, right = other fingers).
"""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal

from pydantic import Field

from robots.libero.lento import observation as _obs_mod
from robots.libero.lento import surface as _surface
from robots.libero.lento.surface import ExplanationText, LentoLiberoToolkit
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled

GraspMode = Literal["pinch", "tripod", "power", "lateral"]
ForceLevel = Literal["soft", "medium", "firm"]
Aperture = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]

# The surface module consults these tables at call time (argument-error
# wrapping, available_primitives in the state). Swap the gripper for the hand.
_surface.LENTO_ACT_TOOLS = frozenset((_surface.LENTO_ACT_TOOLS - {"set_gripper"}) | {"set_grasp"})
_surface.LENTO_AVAILABLE_PRIMITIVES[:] = [
    "set_grasp" if n == "set_gripper" else n for n in _surface.LENTO_AVAILABLE_PRIMITIVES
]

# --- state snapshot: hand instead of gripper ------------------------------
_orig_capture = _obs_mod.LentoObservationCache.capture
_orig_robot = _obs_mod.LentoObservation.robot


def _capture_with_hand(self, *, control_steps=None):
    obs = _orig_capture(self, control_steps=control_steps)
    try:
        hand = self._env.raw_obs().get("robot0_hand")
    except Exception:
        hand = None
    if hand is not None:
        obs.robot_raw["robot0_hand"] = hand
    return obs


def _robot_with_hand(self) -> dict[str, Any]:
    out = _orig_robot(self)
    hand = self.robot_raw.get("robot0_hand")
    if hand is not None:
        out.pop("gripper_qpos_m", None)
        out["hand"] = {
            "grasp_mode": hand.get("grasp_mode"),
            "aperture_command": hand.get("aperture_command"),
            "force": hand.get("force"),
            "finger_closure": hand.get("finger_closure"),
        }
    return out


_obs_mod.LentoObservationCache.capture = _capture_with_hand
_obs_mod.LentoObservation.robot = _robot_with_hand


class AllegroLentoToolkit(LentoLiberoToolkit):
    """Lento surface for the Allegro hand: move_pose, move_delta, set_grasp, ground, finish."""

    def _init_primitives(self, *, runtime_kwargs: dict[str, Any], image_size: int) -> None:
        self._hand_env = runtime_kwargs["env"]  # raw LiberoEnvClient (RPC), before capture wrapping
        super()._init_primitives(runtime_kwargs=runtime_kwargs, image_size=image_size)

    def _register_lento_tools(self) -> None:
        if self._pointing_mode == "pixel":
            self.add_tool(self._move_pose_pixel)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_grasp)
            self.add_tool(self._ground_pixel)
        else:
            self.add_tool(self._move_pose_molmo)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_grasp)
            self.add_tool(self._ground_molmo)
        self.add_tool(self.finish)
        self.add_tool(self.data_state)
        self.add_tool(self.data_read)
        self.add_tool(self.observe)

    def _record_boundary_step(self, *, action_name: str, result_payload: dict[str, Any],
                              elapsed_s: float) -> None:
        """Per-step state log (states.json), with the hand state instead of gripper qpos."""
        try:
            obs = self._observations.get()
            robot = obs.robot()
            raw = obs.robot_raw
            with self._state.record_step(
                state={
                    "robot0_eef_pos": robot["eef_position_world_m"],
                    "robot0_eef_quat": robot["eef_quaternion_xyzw"],
                    "robot0_gripper_qpos": [float(v) for v in raw["robot0_gripper_qpos"]],
                    "robot0_hand": raw.get("robot0_hand"),
                    "observation_id": obs.observation_id,
                },
                terminated=bool(self._primitives.env.terminated or self._solved),
                truncated=bool(self._primitives.env.truncated),
                command={"action": action_name},
                result=result_payload,
                elapsed_s=round(elapsed_s, 4),
                extras={"task_language": self._task_language},
            ):
                pass
        except Exception as exc:
            _surface.logger.warning("failed to record Lento step %s: %s", action_name, exc)

    @tool
    def set_grasp(
        self,
        mode: GraspMode,
        aperture: Aperture = 0.0,
        force: ForceLevel = "medium",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Shape the hand at the current wrist pose: aperture 0 closes the chosen grasp mode, 1 opens it.

        Fingers stop where they touch the object and then squeeze with the
        chosen force. The receipt lists which fingers touch the object, whether
        a finger hit its force limit and whether the object slipped.

        Args:
            mode: pinch (thumb+index tips, small items), tripod (thumb+index+middle),
                power (whole hand wraps the object), lateral (thumb against index side).
            aperture: 0.0 closes, 1.0 opens fully; values between pre-shape the hand.
            force: soft, medium or firm squeeze once fingers touch.
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        self._acts_since_observe = True
        native_args = {"mode": mode, "aperture": float(aperture), "force": force}
        result: dict[str, Any] = {}
        cancelled = False
        try:
            self.raise_if_cancelled()
            out = self._hand_env._client.call(
                "env.set_grasp", kwargs=dict(native_args), timeout_s=120.0
            )
            obs = out["obs"]
            env = self._hand_env
            env.last_obs = obs
            env.check_done(out["terminated"], out["truncated"])
            self._primitives.set_obs(obs)
            if getattr(self._primitives, "_recording", False):
                self._primitives.record_frame(obs)
            execution = dict(out["receipt"])
            execution.update(
                name="set_grasp",
                terminated=bool(out["terminated"]),
                truncated=bool(out["truncated"]),
            )
            result.update(
                status="completed",
                native_tool="set_grasp",
                native_arguments=native_args,
                execution=execution,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
        finally:
            self._finalize_motion_capture(result, motion_attempted=True, cancelled=cancelled)

        return self._finalize_motion_response(
            action_name="set_grasp",
            result=result,
            started=started,
            fallback_observation_id=before.observation_id,
        )
