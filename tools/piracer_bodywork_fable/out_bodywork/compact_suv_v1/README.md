# compact_suv_v1 (Fable 5.2, 2026-11-10): compact SUV / crossover bodies E and F (round 6)
Report: /mnt/hd/Repos/maintenance/dissertation/physical-pi-car/reports/2026-11-10-bodywork-compact-suv-fable.md
- `build_suv.py` one parametric builder (`--concept E|F|chassis`); `realcar_lib.py` and `mass_common.py` = unchanged copies from ../cybertruck_v1 (checks, rig, mass basis); `run_final.sh` the exact commands; `make_sheet.py` -> `compact_suv_sheet.png`. Logs: ../../runtime/logs/suv_*.
- `E/`, `F/`: `stl/` (print orientation, mm), `bodywork_only.glb`, `bodywork_assembly.glb`, `suv.blend`, `checks.json`, `mass_common.json`, `renders/`, `variant_fable/`, `variant_roll4/`, `all_1p6_study/`. `chassis/renders/`: the bare car model.
- E: camera moved straight back behind the windscreen header (same height); F: camera moved down into the upper grille (lens 83 mm above the ground).
CAD concept only; nothing printed or verified on the real car; no logos or lettering; joints and the camera brackets' plate interfaces are not designed.
