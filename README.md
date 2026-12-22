# Lento-Dex

Lento-Dex lets [Lento 1.0](https://huggingface.co/RLinf/Lento-1.0), a 27B vision-language robot policy built for a two-finger gripper, control a 16-joint Allegro hand in MuJoCo simulation.

Lento controls a robot by writing short Python cells against five primitives. We replace one of them, `set_gripper`, with `set_grasp(mode, aperture, force)`, run a 500 Hz finger controller underneath, and fine-tune with LoRA plus one DAgger round on eight RTX 3090s.

**[Technical report (PDF)](docs/lento-dex-report.pdf)**

![The four grasp modes: pinch, tripod, power and lateral](docs/grasp_modes.png)

```python
r = robo.set_grasp(mode='tripod', aperture=0.0, force='medium',
                   explanation='Close to grip the red cube with thumb, index and middle fingertips.')
# receipt: {'grasp_mode': 'tripod', 'contacts': ['thumb', 'index', 'middle'],
#           'force_limit': True, 'slip': False, ...}
```

## Results

Successful episodes, simulation only. A dash means we have no complete, comparable run.

| Test | Lento 1.0 | Lento-Dex before DAgger | Lento-Dex |
|---|---|---|---|
| Training tasks, held-out setups | – | 23/35 | **32/35** |
| Six zero-shot hand tasks | 5/30 | – | **14/30** |
| LIBERO with the original gripper | 13/20 | – | 11/20 |

Lento 1.0 used the same hand interface and prompt in the zero-shot test, without any hand training.

New goals and two-grasp sequences with known objects mostly work (12/15). New object shapes mostly do not (2/15). The test sets are small, the lateral grasp has never worked, and touch and depth are idealised. The report covers these limits in detail.

## Model weights

No weights are stored in this repository.

| Weights | Where |
|---|---|
| Lento 1.0 (base model) | [`RLinf/Lento-1.0`](https://huggingface.co/RLinf/Lento-1.0) on Hugging Face |
| Lento-Dex LoRA adapter (after DAgger, 435 MB) | Not public yet. A download link will be added here. |

The adapter is two files, `adapter_config.json` and `adapter_model.safetensors`. The convention is to keep them in `checkpoints/lento-dex-v2-adapter/`, which git ignores. To get a model you can serve, merge the adapter into the base weights (runs on the CPU, about 52 GB of output). Set `BASE` at the top of the script to your Lento 1.0 folder first:

```bash
python scripts/thu/merge_lora.py checkpoints/lento-dex-v2-adapter /path/to/Lento-Dex-v2
```

## Run the simulation locally

This needs no GPU and no model weights. It requires Python 3.11 or newer.

```bash
pip install -e ".[dev,render]"
python -m pytest -q
python scripts/run_lento_teacher.py --episodes 4   # scripted teacher on the three training tasks
```

## Run the policy

The full pipeline also needs [RPent](https://github.com/RLinf/RPent/tree/dev/rpent-lento) (branch `dev/rpent-lento`), which executes the cells, and [RUAInfer](https://github.com/RLinf/RUAInfer), which serves Lento, Molmo and the segmenter.

The scripts in `scripts/thu/` are the ones we used on our own server. They are a reference, not a turnkey setup: **paths are hard-coded**, and they source an `env.sh` that is not included (it sets `PATH`, cache folders, the package index and the MuJoCo rendering backend). Adjust both before running anything.

1. Link the hand plugin into RPent: `ln -s "$PWD/rpent_plugin/allegro" <rpent>/robots/allegro`
2. Set the model paths in `configs/ruainfer/lento_3090_8gpu.yaml`. The `qwen27b` entry takes either Lento 1.0 or the merged Lento-Dex.
3. Start the servers with `serve_lento.sh`. This uses six 24 GB GPUs.
4. Run one episode with `run_lento_allegro.sh allegro_zeroshot 3 200`, or a whole test with the batch scripts below.

| Step | Script in `scripts/thu/` |
|---|---|
| Record teacher demonstrations | `run_teacher_batch.sh` |
| Record LIBERO replay with Lento 1.0 | `run_replay_batch.sh` |
| Collect DAgger labels | `run_dagger_batch.sh` |
| Train the LoRA adapter | `train_lora.sh` |
| Test on held-out setups | `run_eval_batch.sh` |
| Test on zero-shot tasks | `run_zeroshot_batch.sh` |
| Test the gripper on LIBERO | `run_libero_eval.sh` |

Between recording and training, `lento_dex/data/convert_rpent.py` turns recorded episodes into training samples. `select_sft.py` and `select_v2.py` then pick the training sets for the first round and the DAgger round.

## Layout

| Path | What lives there |
|---|---|
| `lento_dex/ari/spec.py` | The hand interface: grasp modes, force levels, receipt format |
| `lento_dex/hand/synergy.py` | Hand postures, grasp centres and the 500 Hz finger controller |
| `lento_dex/sim/` | MuJoCo scene, hand simulation, training and zero-shot tasks |
| `lento_dex/rpent_env/` | LIBERO-compatible environment and server |
| `lento_dex/teacher/` | Scripted teacher and DAgger labeller |
| `lento_dex/data/`, `lento_dex/train/` | Sample conversion, data selection and LoRA training |
| `rpent_plugin/allegro/` | RPent robot plugin: the `set_grasp` tool and the edited prompt |
| `scripts/` | Local tools: teacher benchmark, replay rendering, posture design |
| `scripts/thu/` | Server scripts for serving, data collection, training and testing |
| `assets/wonik_allegro/` | Allegro right hand model |

## Credits

Lento-Dex builds on Lento 1.0, RPent and RUAInfer by RLinf. The Allegro hand model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), under the license in `assets/wonik_allegro/LICENSE`. We include only the right hand.
