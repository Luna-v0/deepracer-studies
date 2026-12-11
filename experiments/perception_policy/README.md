# Perception policy: the decoupled front (frozen CNN → 29-dim MLP)

The policy half of the decoupled architecture. A frozen `PerceptionCNN`
(`artifacts/perception_jittered.pt`, v1 schema, 7 output channels) turns each
4-frame camera stack into the seven camera-recoverable channels; the
`CNNPerceptionFeatures` feature set builds the 22 onboard channels from those
**estimates** plus the clipped action history; a plain 256×2 ReLU MLP actor and
its critic see the resulting 29-dim vector. Only the MLP trains.

Nothing here is distillation and no privileged teacher is used: the reward is
`speed_band` with the tuned winner's weights, and the observation the actor
trains on is the same one the car will build from the CNN's output.

| piece | value |
|---|---|
| encoder | `artifacts/perception_jittered.pt` (frozen, 1.99 MB, 12→7 channels) |
| actor input | 29 = 7 CNN channels + 22 onboard |
| head | MLP 29→256→256→2 actor, 29→256→256→1 critic, ReLU |
| reward | `speed_band`, `w_prog .51, w_band .44, w_grip 2.92, w_off 6.31, w_lap 6.76, w_centre .11, v_lo 1.50, v_hi 2.64, v_cap 2.84` |
| condition | `simple_dr` (direction flip p=0.5), random start, every other DR axis nominal |
| tracks | fold 0: 47 train / 12 holdout, printed car tracks reserved |
| budget | 15M env steps, eval every 1.5M, early stop patience 3 / min 3M |
| eval | holdout keeps `direction` (`keep_dr=('direction',)`) |

## Running it

```sh
cd experiments/perception_policy
python runner.py check     # spec ids, 29-dim width
python runner.py probe     # live env: CNN → 29-dim state, finite
python runner.py smoke     # one tiny cell end to end
PPH_ENVS=352 python runner.py worker 0 2   # this host's seed
PPH_ENVS=512 python runner.py worker 1 2   # the L4's seed
```

`PPH_ENVS` sets the parallel env count (352 = the measured local camera
ceiling, 512 = the measured L4-safe size). `PPH_ROOT` moves the run root and
`PPH_CKPT` swaps the frozen encoder. Per-cell outcomes land in
`<root>/cells.jsonl`; every `eval_record.json` carries the spec, the per-track
holdout and the wall clock / steps-per-second.

## The artefact

The exported ONNX pair is written by `export_perception_cnn(..., schema="1")`
for the encoder and `build_feature_actor` for the head; the schema sidecar and
metadata travel with it. See `export.py` in this directory for the exact call
and the shapes it verifies.
