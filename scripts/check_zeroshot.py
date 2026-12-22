"""Sanity check of the zero-shot tasks: build, settle, success false; teleport targets to the goal -> success."""
from pathlib import Path

import numpy as np
import imageio.v3 as iio
from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv
from lento_dex.sim.zeroshot_tasks import ZEROSHOT_ORDER

tiles = []
for ti, name in enumerate(ZEROSHOT_ORDER):
    oks = []
    for seed in range(5):
        env = AllegroLiberoEnv("allegro_zeroshot", ti, 100 + seed)
        sim, inst = env.sim, env.inst
        goal = inst.params["goal"]
        before = env.check_success()
        # move the hand away, then put each target at its goal pose
        env.step(np.array([0, 0, 1.0, 0, 0, 0, -1]))
        offsets = [np.array([-0.015, 0, 0]), np.array([0.02, 0.0, 0])]
        for k, t in enumerate(goal["targets"]):
            j = sim.m.body(t).jntadr[0]
            qa = sim.m.jnt_qposadr[j]
            if goal["kind"] == "pad":
                xy = inst.pad_pos + offsets[k][:2] * (len(goal["targets"]) > 1); z = goal["rest_z"][t]
            elif goal["kind"] == "on_object":
                sp = sim.d.xpos[sim.m.body(goal["support"]).id]; xy = sp[:2]; z = sp[2] + goal["support_half"] + goal["rest_z"][t]
            else:
                sp = sim.d.xpos[sim.m.body(goal["support"]).id]
                d = goal["radius"][t] + goal["radius"][goal["support"]] + 0.02
                xy = sp[:2] + np.array([0, d]) if abs(sp[1] + d) < 0.2 else sp[:2] - np.array([0, d]); z = goal["rest_z"][t]
            sim.d.qpos[qa:qa + 3] = [xy[0], xy[1], z + 0.002]
            sim.d.qvel[sim.m.jnt_dofadr[j]:sim.m.jnt_dofadr[j] + 6] = 0
        sim.step(int(1.0 / sim.dt))
        after = env.check_success()
        oks.append((before, after))
        if seed == 0:
            env2 = AllegroLiberoEnv("allegro_zeroshot", ti, 100)
            tiles.append(env2.render_camera("agentview", 320, 320)[::-1])
            print(name, "|", env2.inst.instruction)
            env2.close()
        if not after:
            print("   seed", seed, "report after teleport:", env.success_report())
        env.close()
    print(f"   success before: {sum(b for b, _ in oks)}/5 (want 0), after teleport: {sum(a for _, a in oks)}/5 (want 5)")
Path("outputs").mkdir(exist_ok=True)
iio.imwrite("outputs/zeroshot_scenes.png",
            np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0))
