"""realtrack_learned: a LEARNED camera-to-track projection for realtrack (prototype, 2026-11-09).

What it is: a small fully convolutional network, trained only on synthetic frames, that predicts for
every pixel of an outside-camera frame (a) what it shows (outside / mat margin / road / white line /
dash) and (b) the track-plane coordinates (metres, the track's design frame) of the floor point it
sees, with a per-pixel uncertainty. A geometric solver (`solve.py`: RANSAC homography, focal length
from the homography, pinhole + radial-k1 least squares, all on realtrack's Camera) turns those dense
correspondences into a realtrack `Camera`, so everything downstream of realtrack's calibration (LED
ray at z = h_led, (s, d), departures) is unchanged. This is design B of the study ("hybrid": learned
correspondences, geometric registration); designs A (global camera regression) and C (direct
car-position regression) are heads of the same trunk, kept for the comparison (`model.py`).

Three layouts (`tracks.py`): the walled quarter tile of the lab (realtrack's design frame), the Oval
track as changed by the user (the full stadium of physical_track/render_quarter.py, == genesis
`lab_twin_stadium`), and reinvent_base (genesis route, procedural look).

Training data (`synth.py`): the planar plan is rasterised once per layout and every frame is a
per-pixel remap of it through a randomly sampled camera (pose, focal length, principal point, radial
distortion), so the labels are exact by construction (tests/test_synth.py); appearance randomisation
(colours, textures, wrinkles, printed text, glare, shadows, blur, noise, JPEG, foam walls, a car,
people, desks, monitors) is applied on top. `data.py` pre-generates pools so every design trains on
the same frames.

Environment: the deepracer-studies venv (torch + OpenCV + SciPy); realtrack is imported read-only
from the sibling directory (`_paths.py`). realtrack's feature detector needs opencv-contrib
(ximgproc), which only realtrack's venv has, so "learned seed -> realtrack refine" runs there
(`refine_rt.py`). Outputs go to runs/ (git-ignored); images derived from real frames go to the scratch
directory ~/.cache/claude-agent-scratch/learned-projection/.

Commands (from tools/realtrack_learned; PY=../../.venv/bin/python, RTPY=../realtrack/.venv/bin/python,
D=~/.cache/claude-agent-scratch/learned-projection/data):
    $PY -m pytest -q                                              # generator-label, metric, solver tests
    $PY -m realtrack_learned.tracks runs/plans.png                # the three plans
    $PY -m realtrack_learned.synth --preview runs/preview         # contact sheet of synthetic frames
    $PY -m realtrack_learned.data $D/train --seed 1 --n 80000     # pools (val: --seed 2 --n 3000;
    $PY -m realtrack_learned.data $D/test_quarter --seed 38 --n 500 --car-p 0.7 --track quarter  # oval 35, reinvent 39)
    $PY -m realtrack_learned.train --design B --minutes 12 --out runs/B_main      # GPU only if >= 5 GB free
    $PY -m realtrack_learned.train --design B --minutes 10.5 --lr 1e-3 --init runs/B_main/model.pt --out runs/B_long
    $PY -m realtrack_learned.train --design A --steps 1200 --out runs/A_cmp       # (C_cmp, B_cmp alike)
    $PY -m realtrack_learned.train --design B --tracks oval,reinvent --steps 2400 --out runs/B_loto_quarter
    $PY -m realtrack_learned.evaluate rule  --ckpt runs/B_long/model.pt           # refusal rule from synthetic val
    $PY -m realtrack_learned.evaluate sim   --ckpt runs/B_long/model.pt --out runs/eval_B_long
    $PY -m realtrack_learned.evaluate real  --ckpt runs/B_long/model.pt --out runs/eval_B_long --overlays [--mask straight|arc]
    $PY -m realtrack_learned.evaluate frames --ckpt runs/B_long/model.pt --out runs/eval_B_long   # real frames with the car
    $PY -m realtrack_learned.evaluate sim --ckpt runs/B_loto_quarter/model.pt --head-for quarter=oval --out runs/eval_B_loto_quarter
    $RTPY -m realtrack_learned.refine_rt runs/eval_B_long/real_cameras.json      # learned seed -> realtrack refine
"""
