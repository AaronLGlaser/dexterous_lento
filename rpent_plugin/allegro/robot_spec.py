"""`--robot allegro`: Lento's LIBERO robot with our Allegro hand simulator.

Reuses robots.libero wholesale (CLI flags, config, Molmo/semantic-map wiring,
result files). Differences:
- the env server is lento_dex/rpent_env/env_server.py (Allegro scene), started
  here and handed to the LIBERO runtime as an external --env-endpoint;
- suites are allegro_* (see lento_dex.rpent_env.allegro_env.SUITES);
- the toolkit and prompt swap set_gripper for set_grasp.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Any

from robots.libero import robot_spec as _libero
from rpent.robots.prompt_bundle import PromptBundle
from rpent.utils.daemon import ProcessDaemon, pick_free_port

# resolve() follows the robots/allegro symlink back into the lento_dex repo
REPO = Path(os.environ.get("LENTO_DEX_REPO") or Path(__file__).resolve().parents[2])
ENV_SERVER = REPO / "lento_dex" / "rpent_env" / "env_server.py"

_orig_resolve_libero_type = _libero.resolve_libero_type


def _resolve_type(suite: str, requested: str | None) -> str:
    if str(suite).startswith("allegro_"):
        return "standard"
    return _orig_resolve_libero_type(suite, requested)


# robots.libero validates --suite against LIBERO's catalog; let allegro_* through
_libero.resolve_libero_type = _resolve_type


def _init_runtime(args, output_dir: Path, dashboard_events, components):
    from components.sim.libero.reset_seed import resolve_reset_protocol_id

    daemon = None
    if getattr(args, "env_endpoint", None) is None:
        host, port = "127.0.0.1", pick_free_port()
        protocol_id = resolve_reset_protocol_id(_libero._resolve_cli_reset_protocol(args))
        daemon = ProcessDaemon(
            name="allegro_env_server",
            cmd=[
                sys.executable, str(ENV_SERVER),
                "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed),
                "--max-episode-steps", str(args.max_episode_steps),
                "--transport", "http", "--host", host, "--port", str(port),
                "--parent-watch", "--reset-protocol-id", protocol_id,
            ],
            env_overrides={"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")},
            log_path=str(Path(output_dir) / "env_server.log"),
        )
        daemon.start()
        args.env_endpoint = f"http://{host}:{port}"
    try:
        daemons, runtime_kwargs = _libero._init_runtime(args, output_dir, dashboard_events, components)
    except BaseException:
        if daemon is not None:
            daemon.stop()
        raise
    return ([daemon] if daemon is not None else []) + list(daemons), runtime_kwargs


def get_robot_spec():
    from robots.allegro.prompts import code_system_prompt, system_prompt, user_prompt

    base = _libero.get_robot_spec()
    return dataclasses.replace(
        base,
        name="allegro",
        prompts=PromptBundle(system=system_prompt, user=user_prompt, code_system=code_system_prompt),
        init_runtime=_init_runtime,
        supports_exploration=False,
    )


def get_toolkit(*, runtime_kwargs: dict[str, Any], dashboard_events, config, mode: str = "evaluation",
                attempts_per_session: int = 0, state_output_dir=None):
    from robots.libero.lento.motion import DynamicMotionConfig
    from robots.allegro.toolkit import AllegroLentoToolkit

    del attempts_per_session
    code_api = config.task_desc.get("code_api") or config.prompt_vars.get("code_api", "default")
    if code_api != "lento":
        raise ValueError("--robot allegro needs --code-api lento")
    pointing_mode = config.task_desc.get("pointing_mode") or config.prompt_vars.get("pointing_mode", "pixel")
    raw_dm = config.task_desc.get("dynamic_motion") or config.prompt_vars.get("dynamic_motion")
    if isinstance(raw_dm, DynamicMotionConfig):
        dynamic_motion = raw_dm
    elif isinstance(raw_dm, dict):
        dynamic_motion = DynamicMotionConfig(
            coarse_step_clip=raw_dm.get("coarse_step_clip"),
            dynamic_feedforward=bool(raw_dm.get("dynamic_feedforward", False)),
            compact_grasp_prompt=bool(raw_dm.get("compact_grasp_prompt", False)),
        )
    else:
        dynamic_motion = DynamicMotionConfig()
    return AllegroLentoToolkit(
        runtime_kwargs=dict(runtime_kwargs),
        dashboard_events=dashboard_events,
        pointing_mode=pointing_mode,
        mode=mode,
        state_output_dir=state_output_dir,
        dynamic_motion=dynamic_motion,
    )
