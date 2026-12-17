# Lento-Dex

Extends Lento 1.0 from a parallel-jaw gripper to the Allegro hand with a
Minimal-Complete Dexterous ARI (I*_dex). Sim-only (MuJoCo). The full plan is in
`Lento-Dex Project Plan.pdf`.

## Layout

| Path | What |
|---|---|
| `lento_dex/ari/spec.py` | Frozen I*_dex: `set_grasp(mode, aperture, force)`, tactile `Receipt`, `DexARI` exec surface |
| `lento_dex/hand/synergy.py` | 1-DoF postural-synergy controller per grasp mode, per-finger halt on contact, force-limited squeeze |
| `lento_dex/sim/` | MuJoCo Allegro scene, tasks, slip detection (in progress) |
| `tests/` | `python -m pytest -q` |

## Sprint plan (3 days)

1. **Day 1:** ARI spec, Allegro scene, synergy controller, 4 tasks, scripted teacher
2. **Night 1 / Day 2:** randomized closed-loop rollouts on 8x3090, Lento-format export, QLoRA SFT overnight
3. **Day 3:** baseline vs. zero-shot VLM vs. Lento-Dex evaluation, videos, report
