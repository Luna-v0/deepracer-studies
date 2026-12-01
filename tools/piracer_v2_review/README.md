PiRacer photo reconstruction
===========================

Read **REPORT.md** for the measured dimensions, uncertainty, overlay verdicts and
limitations. The assembly is an engineering reconstruction, not a photogrammetric
scan. The unphotographed camera installation and rear LED remain estimates.

Files
-----

- `piracer_params.yaml`: editable input. JSON syntax is valid YAML 1.2 and avoids
  installing PyYAML into Blender. Millimetres, except explicitly marked fields.
- `build_model.py`: parametric Blender generator. Exact supplied PiMount meshes
  retain their metric shape; their assembled pose is fitted. CAD dimensions in
  the parameter file document these fixed meshes; editing those descriptive
  numbers does not redesign the supplied STL.
- `out/piracer.blend`: self-contained scene with packed lighting/textures.
- `out/piracer.glb`: visual assembly, in metres (glTF Y-up conversion applies).
- `out/piracer_collision.stl`: compound collider, **metres**, 15 closed shells.
  STL has no unit metadata. Import at scale 1 when the simulator uses metres.
- `out/piracer_params.yaml`, `out/simulator_params.yaml`: resolved export parameters.
- `out/renders/`: stage panels, captioned strip, hero and clean technical views.
- `out/overlays/`: seven actual Blender/photo composites at 50% opacity.
- `out/analysis/`: annotations, camera poses, residuals, homographies and audits.

Coordinates
-----------

`base_link` is the rear-axle centre projected onto the ground. +X is forward, +Y
left, +Z up. Wheel track is between tyre centre planes. Wheel radius includes
pin tread. `camera_link` uses body-style axes, with positive pitch looking down;
`camera_optical_frame` uses optical +Z forward, +X right, +Y down.

Changing dimensions
-------------------

Edit `dimensions.<name>.value` in `piracer_params.yaml`. Primary controls include
wheelbase, front/rear track, wheel radius/width, tub width/length/underside/rail,
deck datum/offset/pitch, camera XYZ/pitch, PCB dimensions and board spacers.
Cosmetic internal components use `assembly_illustrative`; their positions and
sizes never enter the photo fit. Derived plate-top height, wheel diameter,
overall width, clearance and simulator fields are refreshed on export. Photo
camera poses are the original reconstruction: after changing car dimensions,
those overlays demonstrate the change rather than a new fit.

Mass and steering lock are deliberately null. Measure them before configuring
dynamics. The collision STL excludes electronics/cables and uses conservative
solid tyres, a tub hull, plates and segmented upright/bracket. Its closed shells
overlap; it is a compound collision shape, not a boolean-unioned manufacturing
solid. Apply convex decomposition if required by your physics engine.

Offline rebuild
---------------

Run from this directory. No installation or network access is used.

```bash
UV_CACHE_DIR=out/runtime/cache uv run --offline python prepare_photos.py
UV_CACHE_DIR=out/runtime/cache uv run --offline python annotations.py
UV_CACHE_DIR=out/runtime/cache uv run --offline python measure.py --crosscheck
UV_CACHE_DIR=out/runtime/cache uv run --offline python make_params.py
UV_CACHE_DIR=out/runtime/cache uv run --offline python measurement_audit.py
UV_CACHE_DIR=out/runtime/cache uv run --offline python run_blender.py build_model.py -- --mode all
UV_CACHE_DIR=out/runtime/cache uv run --offline python compose_figures.py
UV_CACHE_DIR=out/runtime/cache uv run --offline python verify_exports.py
```

For changes to parameters alone, run the final three commands. `--mode build`
creates exports, seven camera renders and four technical views; `--mode finish`
creates exports and the four presentation renders. `--quick` reduces samples.
The launcher invokes `nice -n 10 /usr/bin/blender -b -t 8 -P ...`, empties
`CUDA_VISIBLE_DEVICES`, selects CPU Cycles/OIDN and gives Blender isolated writable
home/config/cache/temp folders below `out/runtime/`.

The annotated measurements and side-wall shadow review are intentionally explicit
and reproducible. `sensitivity.py` repeats the bundle leaving each photo out;
`radial_check.py` checks whether adding a radial coefficient is justified.
`prepare_photos.py` also regenerates triangle arrays from the supplied binary STLs.
It never changes the inputs. Photo #1 is excluded from car calibration.

Assets and attribution
----------------------

The supplied studio HDRI and wood table material are Poly Haven CC0 assets;
see `inputs/assets_cc0/SOURCES.md`. The PiMount STL files and measured body-pin
constants were supplied by the user. No community vehicle or board meshes were
used. The Pi 4 and HAT use nominal public PCB dimensions; component layouts,
connector detail, cooling hardware and the absent camera variant are illustrative.
