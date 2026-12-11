"""Export one trained perception cell to the car's two-model ONNX chain.

Runs in a genesis-free process (genesis and onnxruntime bundle clashing LLVM
symbols): the encoder half is ``export_perception_cnn(..., schema="1")``, the
head half is ``export_feature_actor`` with the campaign's 256x2 ReLU MLP. The
script then proves the schema round-trips and reports the input/output shapes
it actually found in the written graphs.

Usage::

    python export.py <run_dir> [out_dir]

where ``run_dir`` holds the cell's ``model.pt`` and ``eval_record.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import onnxruntime as ort
import torch

from deepracer_genesis.deploy.perception_onnx import (
    export_feature_actor,
    export_perception_cnn,
)
from deepracer_genesis.perception.schema import verify_artefact_schema

#: The campaign's fixed decision head (constants.FIXED_MLP), not the export default.
HIDDEN_DIMS: tuple[int, ...] = (256, 256)
ACTIVATION: str = "relu"
OBS_DIM: int = 29


def _io_shapes(path: str) -> dict:
    """Return the written graph's input and output names and shapes.

    Args:
        path: ONNX file to inspect.

    Returns:
        ``{"inputs": {name: shape}, "outputs": {name: shape}}`` with ``None``
        for any dynamic dimension.
    """
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return {
        "inputs": {i.name: list(i.shape) for i in session.get_inputs()},
        "outputs": {o.name: list(o.shape) for o in session.get_outputs()},
    }


def main(argv: list[str]) -> int:
    """Export one cell and print the schema check plus both graphs' shapes.

    Args:
        argv: ``[run_dir, out_dir?, checkpoint?]``; the checkpoint defaults to
            the cell's ``model.pt`` and is taken relative to ``run_dir``.

    Returns:
        0 when both halves exported, the schema verified and the shapes are the
        expected ``(1, 12, 120, 160)`` in / ``(1, 7)`` and ``(1, 29)`` in /
        ``(1, 2)`` out.
    """
    if not argv:
        print(__doc__)
        return 2
    run_dir = Path(argv[0])
    out_dir = Path(argv[1]) if len(argv) > 1 else run_dir / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = run_dir / (argv[2] if len(argv) > 2 else "model.pt")
    if not model.exists():
        print(f"missing {model}")
        return 2
    record = json.loads((run_dir / "eval_record.json").read_text())
    encoder = record["spec"]["env"]["feature_params"]["checkpoint"]
    images = export_perception_cnn(encoder, str(out_dir), schema="1")
    schema = verify_artefact_schema(images, str(out_dir / "perception_schema.json"))
    # The run's resolved action cap: the 22 onboard features divide the speed
    # command by it, so the card must state it rather than leave the car node to
    # assume one (None in the record means the physics default, 4.0 m/s).
    cap = ((record.get("onboard_feature_caps") or {})
           .get("speed_cmd_max_speed_mps"))
    actor = export_feature_actor(
        str(model), str(out_dir), obs_dim=OBS_DIM, hidden_dims=HIDDEN_DIMS,
        activation=ACTIVATION, max_speed=cap, speed_cmd_max_speed=cap,
        run_dir=str(run_dir))
    report = {
        "run_dir": str(run_dir),
        "actor_checkpoint": str(model),
        "encoder_checkpoint": str(encoder),
        "perception_onnx": images,
        "actor_onnx": actor,
        "schema_version": schema.schema_version,
        "schema_sha256": schema.digest(),
        "channels": list(schema.channel_names),
        "perception_io": _io_shapes(images),
        "actor_io": _io_shapes(actor),
    }
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    ok = (report["perception_io"]["inputs"] == {"FRONT_FACING_CAMERA":
                                                [1, 12, 120, 160]}
          and report["perception_io"]["outputs"] == {"perception": [1, 7]}
          and report["actor_io"]["inputs"] == {"state": [1, OBS_DIM]}
          and report["actor_io"]["outputs"] == {"action": [1, 2]})
    print("SHAPES_OK" if ok else "SHAPES_UNEXPECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
