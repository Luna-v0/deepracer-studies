# real_car_v2 (Fable 5.2, 2026-11-10): "more like a real car"
Report: /mnt/hd/Repos/maintenance/dissertation/physical-pi-car/reports/2026-11-10-bodywork-real-car-fable.md
- `build_realcar.py` parametric builder (A compact two-box 4x4 with the camera moved behind the windshield top; B Kombi, no hardware change). Imports the round-3 helpers from `../car_look_v1` read-only.
- `run_final.sh` the exact commands (astra with renders, fable + roll4 variants, thin-skin mass study); logs in `../../runtime/logs/realcar_*`.
- `mass_common.py` common-basis mass + STL re-read; `summarize.py` key numbers; `make_sheet.py` -> `real_car_sheet.png`.
- `<A|B>/`: `stl/` (print orientation, mm), `body_parts_on_car_mm.stl`, `bodywork_on_car_mm.stl`, `bodywork_only.glb`, `bodywork_assembly.glb`, `realcar.blend`, `checks.json`, `mass_common.json`, `renders/`; `variant_fable/`, `variant_roll4/`, `thin_skin_study/` (1.2 / 1.6 mm skin, mass only).
CAD concepts only: nothing printed, nothing verified on the real car. Joints between parts and the real plate interface of the camera bracket are not designed.
