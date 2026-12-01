# What the PiRacer camera would see with each body concept (Genesis render test, 2026-11-04)

Question (the user, 2026-11-04): *"my concern is that it will be visible on the camera"*. This folder renders, for the bare car, the clean shell
(styled_v1) and every car-look concept that exists, the image the car's camera produces on the user's own stadium track, marks the pixels where the
body is the nearest surface, and counts them. Everything was rendered in the user's Genesis simulator (rasterizer, GPU); Blender was not needed.
Generated 2026-11-05 06:03 by `make_readme.py` from `metrics_astra.json` (every number below is read from the last run).

## Short answer

- **Family C bodies (Opus C1-C3, Fable C1-C2, Astra C3-C4, styled_v1): 8 of 8 show no body pixel at all** in the 120 x 80 deg pinhole view they were
  designed against (0.00% of the image, bottom rows and edges free). The cut-outs match the designers' own numbers (independent ray check, below).
- **Family H bodies (Opus H1-H3, Fable H1-H2): a fixed hood band at the bottom of the image**: 0.0-9.9 deg at the centre column, which is **12.7-15.4% of the 640x480 image**
  (12.5-15.8% of the 160x120 policy image, 38-46% of the lower third, 100% of the bottom 10 rows). It hides the first part of the floor
  (nearest visible floor point moves from 90 mm to 90-130 mm ahead of the lens) and covers 31-36% (straight) / 40-47% (corner entry) of the lane-line pixels
  the camera would otherwise see, because the nearest dashes are the biggest things in the image.
- **It depends on the lens, which is not identified.** With a narrow lens (Camera Module 2, 62 x 49 deg) **no concept shows any body at all** (hood
  top edge is 30 deg below the axis, that lens stops at 24). With a very wide equidistant lens at the same nominal 120 x 80 deg, the C bodies
  clip the four image corners (4.3-6.2% of the image) and the H bodies add 17.1-20.2% in total (hood band plus upper corners), because the rectilinear
  mouths are only guaranteed out to +-65 x +-45 deg (corner ray about 67 deg off axis) and that fisheye reaches 72 deg in the corners.
- **Camera pitch matters as much as the body**: the pitch (15.97 deg) is the CAD face angle, not measured (sd 8 deg in the model). A C body keeps the 120 x 80
  view clean only for about -5/+5 deg of pitch error (it was cut with 5 deg of margin); at -8 deg 3.1-7.3% and at +8 deg 3.5-6.5% of the image becomes body (table below).
- **Astra H3 and H4 cannot be judged yet**: their on-car STLs (written 16:18) have no opening in front of the lens (the camera sits inside closed geometry:
  100% body; checked a second way with trimesh ray casts: all rays blocked at x = 247 / 254 mm). Re-run `./run_all.sh` when Astra's run finishes.

## One line per concept (pinhole 120 x 80, the design basis; fisheye and Camera Module 2 for comparison)

- **clean shell styled_v1 (Fable)**: clean (no body pixel). Fisheye assumption: 5.7%. Camera Module 2: 0.0%.
- **Opus C1 van**: clean (no body pixel). Fisheye assumption: 4.4%. Camera Module 2: 0.0%.
- **Opus C2 rally-raid buggy**: clean (no body pixel). Fisheye assumption: 4.3%. Camera Module 2: 0.0%.
- **Opus C3 compact hatch**: clean (no body pixel). Fisheye assumption: 4.4%. Camera Module 2: 0.0%.
- **Opus H1 crew-cab pickup**: hood band 9.1 deg (14.4% of image); first 126 mm of floor ahead of the lens hidden, 34% / 44% of the lane-line pixels covered (straight / corner). Fisheye assumption: 18.2%. Camera Module 2: 0.0%.
- **Opus H2 hot-rod gasser**: hood band 9.0 deg (14.2% of image); first 126 mm of floor ahead of the lens hidden, 34% / 44% of the lane-line pixels covered (straight / corner). Fisheye assumption: 18.0%. Camera Module 2: 0.0%.
- **Opus H3 coupe-SUV**: hood band 9.1 deg (14.5% of image); first 126 mm of floor ahead of the lens hidden, 34% / 44% of the lane-line pixels covered (straight / corner). Fisheye assumption: 18.3%. Camera Module 2: 0.0%.
- **Fable C1 kei microbus**: clean (no body pixel). Fisheye assumption: 6.2%. Camera Module 2: 0.0%.
- **Fable C2 retro bubble**: clean (no body pixel). Fisheye assumption: 6.2%. Camera Module 2: 0.0%.
- **Fable H1 rally hot hatch**: hood band 9.9 deg (15.4% of image); first 130 mm of floor ahead of the lens hidden, 36% / 47% of the lane-line pixels covered (straight / corner). Fisheye assumption: 20.1%. Camera Module 2: 0.0%.
- **Fable H2 boxy off-roader**: hood band 9.9 deg (15.4% of image); first 130 mm of floor ahead of the lens hidden, 36% / 47% of the lane-line pixels covered (straight / corner). Fisheye assumption: 20.2%. Camera Module 2: 0.0%.
- **Astra C3 forward utility coupe**: clean (no body pixel). Fisheye assumption: 4.4%. Camera Module 2: 0.0%.
- **Astra C4 vector supercar wedge**: clean (no body pixel). Fisheye assumption: 4.4%. Camera Module 2: 0.0%.
- **Astra H3 classic retro coupe**: hood band 8.0 deg (12.7% of image); first 120 mm of floor ahead of the lens hidden, 31% / 40% of the lane-line pixels covered (straight / corner). Fisheye assumption: 17.1%. Camera Module 2: 0.0%.
- **Astra H4 grand long-hood GT**: image corners/edges clipped (15.4% of image). Fisheye assumption: 19.1%. Camera Module 2: 0.0%.

| concept | verdict, pinhole 120x80 (what the bodies were designed against) | body % if the lens is the assumed 120x80 fisheye | body % if the lens is a Camera Module 2 | body %, pinhole 120x80 on the 119 mm-lens car set |
|---|---|---|---|---|
| clean shell styled_v1 (Fable) | clean (no body pixel) | 5.7% | 0.0% | 0.0% |
| Opus C1 van | clean (no body pixel) | 4.4% | 0.0% | 0.0% |
| Opus C2 rally-raid buggy | clean (no body pixel) | 4.3% | 0.0% | 0.0% |
| Opus C3 compact hatch | clean (no body pixel) | 4.4% | 0.0% | 0.0% |
| Opus H1 crew-cab pickup | hood band 9.1 deg (14.4% of image) | 18.2% | 0.0% | 14.2% (band 9.0 deg) |
| Opus H2 hot-rod gasser | hood band 9.0 deg (14.2% of image) | 18.0% | 0.0% | 14.2% (band 9.0 deg) |
| Opus H3 coupe-SUV | hood band 9.1 deg (14.5% of image) | 18.3% | 0.0% | 15.7% (band 10.9 deg) |
| Fable C1 kei microbus | clean (no body pixel) | 6.2% | 0.0% | 0.0% |
| Fable C2 retro bubble | clean (no body pixel) | 6.2% | 0.0% | 0.0% |
| Fable H1 rally hot hatch | hood band 9.9 deg (15.4% of image) | 20.1% | 0.0% | 15.2% (band 9.7 deg) |
| Fable H2 boxy off-roader | hood band 9.9 deg (15.4% of image) | 20.2% | 0.0% | 15.2% (band 9.7 deg) |
| Astra C3 forward utility coupe | clean (no body pixel) | 4.4% | 0.0% | - |
| Astra C4 vector supercar wedge | clean (no body pixel) | 4.4% | 0.0% | - |
| Astra H3 classic retro coupe | hood band 8.0 deg (12.7% of image) | 17.1% | 0.0% | - |
| Astra H4 grand long-hood GT | image corners/edges clipped (15.4% of image) | 19.1% | 0.0% | - |

"Body %" is the share of the 640 x 480 image whose nearest surface is the body mesh. All numbers: `tables_astra.md` (full tables), `metrics_astra.json`, `metrics_astra.csv`.

## What was done (method)

1. **Simulator**: Genesis 1.3.2 from `/home/lunav0/.SecretProjects/deepracer-genesis/.venv` (read-only use, nothing in that repo was touched), `gs.renderers.Rasterizer`, GPU
   (RTX 4060 Ti, idle: 2 MiB used before the first run; each render takes about 0.3 s; no training). Entity-level segmentation gives the body mask directly:
   a pixel is "body" when the nearest surface at that pixel belongs to the body entity (not the car, not the track).
2. **Track**: the user's own printed stadium (`tools/realtrack/twin/lara_stadium.npy`, the route of `physical_track/render_quarter.py`: 0.66 m asphalt, 4 cm white borders,
   yellow dashes 19.3 cm), meshed with genesis' own `build_track_mesh` (`make_track.py`) on a green ground plane, as in the training scene. Two poses, heading +x, on the centre line:
   **straight** (rear axle at x = 0.60 m of the 2.5 m straight; the U-bend begins 1.9 m ahead) and **corner entry** (rear axle at x = 1.85 m; the left-hand U-bend begins
   0.42 m ahead of the lens).
3. **Car and camera**: car model v3 (`piracer_merged.glb`, converted to the vehicle frame by `prep_models.py`, the camera's own parts removed so the lens does not see its barrel).
   Default (astra) set: lens at x 228.8, y 0.0, z 133.1 mm, pitch 15.97 deg down, roll/yaw 0 (`simulator_params.yaml`; the bodies were built to this pose;
   Opus's `C1_on_car_mm.stl` etc.). Second set (Fable): lens at x 218.5, z 119.0 mm, pitch 15.9 deg, using each designer's `*_fable` STL (Astra exported none, so no 119 mm row for Astra).
   Note: the brief called 119 mm the model value; the model's default is the 133 mm set, 119 mm is the Fable set. Both were run.
4. **Body pass**: the car + body are rendered with the camera at the lens pose (near plane 0.5 mm), once per concept. The body is bolted to the car, so this image does not depend
   on where the car is: **the body mask is identical on the straight and in the corner** (and under suspension movement, which moves camera and body together). Track passes
   (no car) are rendered at the two poses; the view is the composite (the car is always in front of the flat ground), "nobody" is the same composite with the car parts only.
5. **Lens models**: Genesis only has a pinhole, so both passes are rendered as very wide square pinhole images (146 deg, 3072 x 3072; a 90 deg 2048 x 2048 one for the narrow lens),
   then remapped with `lens.py` into 640 x 480 at 2x supersampling and area-averaged. A mask pixel is a pixel with at least 50% body coverage.
   - `pin120x80`: the designers' keep-out pyramid read as an image: +-60 deg horizontally and +-40 deg vertically at the edge midpoints, rectilinear (straight lines stay straight).
     120:80 is not 4:3, so pixels are anamorphic; this is exactly the shape the bodies were checked against (120 x 80 deg).
   - `fish120x80` (**assumption**, labelled as such everywhere): equidistant ("f-theta") fisheye with the same +-60/+-40 deg at the edge midpoints; the corners then sit at 72 deg off axis.
     Not a measured lens; it only shows what "a wide lens stretches things toward the corners" costs.
   - `cm2_62x49` (**assumption**): rectilinear, square pixels, horizontal 62.2 deg (vertical comes out at 48.7), the Raspberry Pi Camera Module 2 / IMX219 stock lens.
6. **What the policy sees**: the car's node delivers 640 x 480 RGB, resized `cv2.INTER_AREA` to **160 x 120 RGB, no crop, no grayscale, float32 = uint8/255**
   (`dr-onnx/dr_onnx/preprocess.py`, `physical-pi-car/README.md` camera_resize). The sim trains on 160 x 120 RGB natively with a 90 deg *vertical* pinhole, default 5 deg down
   (`docs/concepts/renderers.md`), which is not this car's camera. Every view is also saved at 160 x 120 (`policy160/`) and the percentages are given at both sizes.
7. **Metrics** (`run_camera_test.py`): body % of the image, of the lower third (rows 320-479), of the bottom 10 rows (at 640 x 480 and at 160 x 120), top/bottom body rows, the angle of the
   top of the body in the centre column (below the optical axis, and above/below the horizontal), hood band (rows covered contiguously from the bottom edge, in degrees of the lens' vertical angle),
   whether the mask touches the left/right/top edges, and the floor that is hidden: flat-floor cells (2 mm grid, 0-60 cm ahead of the lens, +-40 cm sideways) are projected through the lens and
   tested against the masks; lane-line pixels (white borders, yellow dashes) are counted in the no-body frame and compared with the mask. The lens-independent "body-free cone" (table at the end)
   is measured on the wide source render.

## Camera facts used, and what is not known

- **Which camera/lens is fitted is not recorded anywhere I could read** (model README: "Pi module unknown", `piracer_params.yaml`: "Actual camera variant unspecified", camera PCB modelled as a
  Camera Module 2 nominal 25 x 24 mm). The upstream car software supports only Camera Module 2 (IMX219) and 3 (IMX708) (`physical-pi-car/docs/raspberry_pi.md`); the 120 x 80 deg design FOV was the
  brief's "widest plausible" fallback. The DeepRacer Evo used in the lab (not this car) measured 64.8 x 43.6 deg with strong barrel distortion (fisheye fit f = 600 px, k1 = -0.157, k2 = -0.058;
  `dr-onnx/facts.md`, 2026-10-16): a lens like that is much closer to `cm2_62x49` than to the 120 x 80 deg design cone.
- Lens pose and pitch are CAD values with large uncertainty (model sd: lens height 15 mm, pitch 8 deg, lens height disputed 111-136 mm). Pitch is therefore swept below; height by the two car sets.
- Bodies used (STL as found at run time; **Fable and Astra were still writing files while this ran: re-run `./run_all.sh` to refresh**):

| concept | file | file time |
|---|---|---|
| clean shell styled_v1 (Fable) | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/out_bodywork/styled_v1/bodywork_on_car_mm.stl` | 2026-11-04 11:15:44 |
| Opus C1 van | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/C1/C1_on_car_mm.stl` | 2026-11-04 20:33:10 |
| Opus C2 rally-raid buggy | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/C2/C2_on_car_mm.stl` | 2026-11-04 19:42:39 |
| Opus C3 compact hatch | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/C3/C3_on_car_mm.stl` | 2026-11-04 19:47:46 |
| Opus H1 crew-cab pickup | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/H1/H1_on_car_mm.stl` | 2026-11-04 19:54:27 |
| Opus H2 hot-rod gasser | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/H2/H2_on_car_mm.stl` | 2026-11-04 20:00:04 |
| Opus H3 coupe-SUV | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/H3/H3_on_car_mm.stl` | 2026-11-04 20:04:58 |
| Fable C1 kei microbus | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/out_bodywork/car_look_v1/C1/bodywork_on_car_mm.stl` | 2026-11-04 20:02:54 |
| Fable C2 retro bubble | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/out_bodywork/car_look_v1/C2/bodywork_on_car_mm.stl` | 2026-11-04 20:02:51 |
| Fable H1 rally hot hatch | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/out_bodywork/car_look_v1/H1/bodywork_on_car_mm.stl` | 2026-11-04 20:03:07 |
| Fable H2 boxy off-roader | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/out_bodywork/car_look_v1/H2/bodywork_on_car_mm.stl` | 2026-11-04 20:02:53 |
| Astra C3 forward utility coupe | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/car_look_v1/C3/bodywork_on_car_mm.stl` | 2026-11-05 00:34:53 |
| Astra C4 vector supercar wedge | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/car_look_v1/C4/bodywork_on_car_mm.stl` | 2026-11-05 00:36:40 |
| Astra H3 classic retro coupe | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/car_look_v1/H3/bodywork_on_car_mm.stl` | 2026-11-05 00:37:43 |
| Astra H4 grand long-hood GT | `/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/car_look_v1/H4/bodywork_on_car_mm.stl` | 2026-11-05 00:38:30 |

## Results

### Pinhole 120 x 80 deg (the design basis), default car set

| concept | body % | lower third % | bottom 10 rows % (640 / 160) | 160x120 body % | rows (top..bottom) | centre column from (deg below axis / elevation) | hood band centre / max (deg) | touches L / R / top | lane-line px hidden % (straight / corner) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| bare car (no body) | 0 | 0 | 0 / 0 | 0 | - | - | - | - | 0 / 0 | reference |
| clean shell styled_v1 (Fable) | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Opus C1 van | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Opus C2 rally-raid buggy | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Opus C3 compact hatch | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Opus H1 crew-cab pickup | 14.38 | 43.1 | 100 / 100 | 14.17 | 410..479 | 30.9 / -47 | 9.1 / 9.3 | Y / Y / n | 34 / 44 | hood band 9.1 deg (14.4% of image) |
| Opus H2 hot-rod gasser | 14.17 | 42.5 | 100 / 100 | 14.17 | 412..479 | 31.0 / -47 | 9.0 / 9.0 | Y / Y / n | 34 / 44 | hood band 9.0 deg (14.2% of image) |
| Opus H3 coupe-SUV | 14.46 | 43.4 | 100 / 100 | 14.45 | 410..479 | 30.9 / -47 | 9.1 / 9.3 | Y / Y / n | 34 / 44 | hood band 9.1 deg (14.5% of image) |
| Fable C1 kei microbus | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Fable C2 retro bubble | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Fable H1 rally hot hatch | 15.42 | 46.2 | 100 / 100 | 15.83 | 406..479 | 30.1 / -46 | 9.9 / 9.9 | Y / Y / n | 36 / 47 | hood band 9.9 deg (15.4% of image) |
| Fable H2 boxy off-roader | 15.42 | 46.2 | 100 / 100 | 15.83 | 406..479 | 30.1 / -46 | 9.9 / 9.9 | Y / Y / n | 36 / 47 | hood band 9.9 deg (15.4% of image) |
| Astra C3 forward utility coupe | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Astra C4 vector supercar wedge | 0.00 | 0.0 | 0 / 0 | 0.00 | - | - | 0.0 / 0.0 | n / n / n | 0 / 0 | clean (no body pixel) |
| Astra H3 classic retro coupe | 12.71 | 38.1 | 100 / 100 | 12.50 | 419..479 | 32.0 / -48 | 8.0 / 8.0 | Y / Y / n | 31 / 40 | hood band 8.0 deg (12.7% of image) |
| Astra H4 grand long-hood GT | 15.40 | 46.2 | 100 / 100 | 15.82 | 406..479 | 31.9 / -48 | 0.0 / 9.9 | Y / Y / n | 36 / 47 | image corners/edges clipped (15.4% of image) |

Columns: "hood band centre / max" is the contiguous body height from the bottom edge in degrees of the lens' vertical angle at the centre column / its largest over all columns; "lane-line px hidden" is the
share of the white+yellow pixels of the no-body frame that are body in the view. Edge touching "Y" for a hood band only means the band spans the full width.

Floor hidden (flat floor ahead of the lens):

| concept | nearest ground visible on the centre line, mm ahead of the lens (no body -> with body) | ground hidden by the body in the 0-60 cm x +-40 cm zone, cm2 (% of visible) | lane lines hidden in that zone, % (straight) |
|---|---|---|---|
| bare car (no body) | 90 -> 90 | 0 (0.0%) | 0.0 |
| clean shell styled_v1 (Fable) | 90 -> 90 | 0 (0.0%) | 0.0 |
| Opus C1 van | 90 -> 90 | 0 (0.0%) | 0.0 |
| Opus C2 rally-raid buggy | 90 -> 90 | 0 (0.0%) | 0.0 |
| Opus C3 compact hatch | 90 -> 90 | 0 (0.0%) | 0.0 |
| Opus H1 crew-cab pickup | 90 -> 126 | 174 (4.5%) | 5.5 |
| Opus H2 hot-rod gasser | 90 -> 126 | 174 (4.5%) | 5.5 |
| Opus H3 coupe-SUV | 90 -> 126 | 174 (4.5%) | 5.5 |
| Fable C1 kei microbus | 90 -> 90 | 0 (0.0%) | 0.0 |
| Fable C2 retro bubble | 90 -> 90 | 0 (0.0%) | 0.0 |
| Fable H1 rally hot hatch | 90 -> 130 | 196 (5.1%) | 6.1 |
| Fable H2 boxy off-roader | 90 -> 130 | 196 (5.1%) | 6.1 |
| Astra C3 forward utility coupe | 90 -> 90 | 0 (0.0%) | 0.0 |
| Astra C4 vector supercar wedge | 90 -> 90 | 0 (0.0%) | 0.0 |
| Astra H3 classic retro coupe | 90 -> 120 | 142 (3.7%) | 4.6 |
| Astra H4 grand long-hood GT | 90 -> 90 | 196 (5.0%) | 6.1 |

### Other lens models (assumptions), default car set

Percentages of the 640 x 480 image (full tables, ground numbers and all columns in `tables_astra.md`; sheets `camera_view_sheet_fisheye.png`, `camera_view_sheet_cm2.png`):

| concept | fisheye 120x80: body % / bottom 10 rows % / hood band deg | Camera Module 2 62x49: body % |
|---|---|---|
| clean shell styled_v1 (Fable) | 5.7 / 42 / 0.0 | 0.00 |
| Opus C1 van | 4.4 / 34 / 0.0 | 0.00 |
| Opus C2 rally-raid buggy | 4.3 / 33 / 0.0 | 0.00 |
| Opus C3 compact hatch | 4.4 / 34 / 0.0 | 0.00 |
| Opus H1 crew-cab pickup | 18.2 / 100 / 9.2 | 0.00 |
| Opus H2 hot-rod gasser | 18.0 / 96 / 9.0 | 0.00 |
| Opus H3 coupe-SUV | 18.3 / 99 / 9.2 | 0.00 |
| Fable C1 kei microbus | 6.2 / 42 / 0.0 | 0.00 |
| Fable C2 retro bubble | 6.2 / 42 / 0.0 | 0.00 |
| Fable H1 rally hot hatch | 20.1 / 100 / 9.8 | 0.00 |
| Fable H2 boxy off-roader | 20.2 / 100 / 9.8 | 0.00 |
| Astra C3 forward utility coupe | 4.4 / 34 / 0.0 | 0.00 |
| Astra C4 vector supercar wedge | 4.4 / 34 / 0.0 | 0.00 |
| Astra H3 classic retro coupe | 17.1 / 100 / 8.0 | 0.00 |
| Astra H4 grand long-hood GT | 19.1 / 100 / 0.0 | 0.00 |

Reading: under the fisheye assumption the clean C bodies are not clean: all four corners are clipped (the mouths are rectilinear pyramids, the fisheye corner rays are 72 deg off axis, the pyramid corner is at
about 67 deg). Under the Camera Module 2 assumption every concept that has a mouth is clean (0.00%), including the H hoods: the hood's top edge is 31 deg below the axis and that lens stops at 24 deg; it would only start to see a hood if the camera pitch were more than 5 deg steeper than modelled (0.8-5.0% of the image at +8 deg).

### Car set with the 119 mm lens (Fable set), pinhole 120 x 80 deg

Same masks, rendered with the lens at z = 119 mm and the `*_fable` STLs (`renders_fableCar/`, `camera_view_sheet_lens119mm.png`, `tables_fable.md`):

| concept | body % | hood band (deg) | min body-free half-angle below the axis (deg) |
|---|---|---|---|
| clean shell styled_v1 (Fable) | 0.00 | 0.0 | 44.2 |
| Opus C1 van | 0.00 | 0.0 | 46.0 |
| Opus C2 rally-raid buggy | 0.00 | 0.0 | 40.2 |
| Opus C3 compact hatch | 0.00 | 0.0 | 41.3 |
| Opus H1 crew-cab pickup | 14.17 | 9.0 | 31.1 |
| Opus H2 hot-rod gasser | 14.18 | 9.0 | 31.1 |
| Opus H3 coupe-SUV | 15.66 | 10.9 | 29.1 |
| Fable C1 kei microbus | 0.00 | 0.0 | 44.2 |
| Fable C2 retro bubble | 0.00 | 0.0 | 44.2 |
| Fable H1 rally hot hatch | 15.21 | 9.7 | 30.3 |
| Fable H2 boxy off-roader | 15.21 | 9.7 | 30.3 |

A body-free angle below the axis under 40 deg means the 120 x 80 view is touched (H bodies: the hood band, by design). C values just above 40 deg leave almost no margin on this set
(Opus C2/C3 here; Opus's own checks report 0.19 / 1.32 deg of margin for them on the Fable car, and the C family was asked for 5 deg).

### Camera pitch sensitivity (default car set)


#### pinhole 120x80 (design pyramid): body % of the 640x480 image (centre hood band in deg) when the real camera pitch differs from the model's 15.97 deg

| concept | -8 deg | -5 deg | +0 deg (model) | +5 deg | +8 deg |
|---|---|---|---|---|---|
| clean shell styled_v1 (Fable) | 7.3 | 2.3 | 0.0 | 1.2 (0.8) | 5.5 (3.8) |
| Opus C1 van | 3.1 | 0.0 | 0.0 | 0.0 | 3.6 (2.1) |
| Opus C2 rally-raid buggy | 3.1 | 0.0 | 0.0 | 0.0 | 3.9 (2.7) |
| Opus C3 compact hatch | 3.1 | 0.0 | 0.0 | 0.0 | 3.6 (2.1) |
| Opus H1 crew-cab pickup | 5.3 (1.1) | 6.8 (4.1) | 14.4 (9.1) | 21.1 (14.1) | 24.8 (17.1) |
| Opus H2 hot-rod gasser | 5.0 (1.0) | 6.7 (4.0) | 14.2 (9.0) | 20.4 | 23.8 |
| Opus H3 coupe-SUV | 5.4 (1.1) | 7.0 (4.1) | 14.5 (9.1) | 21.2 (14.1) | 22.4 |
| Fable C1 kei microbus | 7.3 | 2.3 | 0.0 | 1.5 (0.8) | 6.5 (3.8) |
| Fable C2 retro bubble | 7.3 | 2.3 | 0.0 | 1.5 (0.8) | 6.5 (3.8) |
| Fable H1 rally hot hatch | 10.4 (1.8) | 10.2 (4.8) | 15.4 (9.9) | 22.0 (14.9) | 25.6 (17.8) |
| Fable H2 boxy off-roader | 10.4 (1.8) | 10.2 (4.8) | 15.4 (9.9) | 22.1 (14.9) | 25.6 (17.8) |
| Astra C3 forward utility coupe | 3.5 | 0.0 | 0.0 | 0.0 | 3.5 |
| Astra C4 vector supercar wedge | 3.5 | 0.0 | 0.0 | 0.0 | 3.5 (0.8) |
| Astra H3 classic retro coupe | 3.5 | 5.2 (2.9) | 12.7 (8.0) | 19.6 | 23.5 |
| Astra H4 grand long-hood GT | 6.6 | 7.9 (2.8) | 15.4 | 22.0 | 25.6 |

#### Pi Camera Module 2, stock lens (assumed): body % of the 640x480 image (centre hood band in deg) when the real camera pitch differs from the model's 15.97 deg

| concept | -8 deg | -5 deg | +0 deg (model) | +5 deg | +8 deg |
|---|---|---|---|---|---|
| clean shell styled_v1 (Fable) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Opus C1 van | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Opus C2 rally-raid buggy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Opus C3 compact hatch | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Opus H1 crew-cab pickup | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 (1.5) |
| Opus H2 hot-rod gasser | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 (1.4) |
| Opus H3 coupe-SUV | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 (1.5) |
| Fable C1 kei microbus | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fable C2 retro bubble | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fable H1 rally hot hatch | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 (2.2) |
| Fable H2 boxy off-roader | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 (2.2) |
| Astra C3 forward utility coupe | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Astra C4 vector supercar wedge | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Astra H3 classic retro coupe | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 |
| Astra H4 grand long-hood GT | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 |


### Body-free cone (lens independent: where, around the optical axis, the body starts)

| concept | body-free cone half-angle (deg, any direction) | first body below the axis (deg) | first body above the axis (deg) | first body to the side (L / R, deg) | file time |
|---|---|---|---|---|---|
| clean shell styled_v1 (Fable) | 43.7 | 44.2 | 43.7 | 64.2 / 64.2 | 2026-11-04 11:15:44 |
| Opus C1 van | 45.9 | 45.9 | 46.3 | 66.0 / 66.0 | 2026-11-04 20:33:10 |
| Opus C2 rally-raid buggy | 45.4 | 45.4 | 46.3 | 66.0 / 66.1 | 2026-11-04 19:42:39 |
| Opus C3 compact hatch | 46.0 | 45.9 | 46.3 | 66.0 / 66.2 | 2026-11-04 19:47:46 |
| Opus H1 crew-cab pickup | 30.9 | 30.9 | 46.2 | 66.0 / 66.0 | 2026-11-04 19:54:27 |
| Opus H2 hot-rod gasser | 31.1 | 31.1 | 46.2 | 66.1 / 66.2 | 2026-11-04 20:00:04 |
| Opus H3 coupe-SUV | 30.9 | 30.9 | 46.2 | 66.0 / 66.1 | 2026-11-04 20:04:58 |
| Fable C1 kei microbus | 43.7 | 44.2 | 43.7 | 64.2 / 64.2 | 2026-11-04 20:02:54 |
| Fable C2 retro bubble | 43.7 | 44.2 | 43.7 | 64.2 / 64.2 | 2026-11-04 20:02:51 |
| Fable H1 rally hot hatch | 30.2 | 30.2 | 43.7 | 64.2 / 64.2 | 2026-11-04 20:03:07 |
| Fable H2 boxy off-roader | 30.2 | 30.2 | 43.7 | 64.2 / 64.2 | 2026-11-04 20:02:53 |
| Astra C3 forward utility coupe | 46.0 | - | - | 66.0 / 66.0 | 2026-11-05 00:34:53 |
| Astra C4 vector supercar wedge | 46.0 | 52.1 | - | 66.0 / 66.0 | 2026-11-05 00:36:40 |
| Astra H3 classic retro coupe | 32.0 | 32.0 | - | 66.0 / 66.0 | 2026-11-05 00:37:43 |
| Astra H4 grand long-hood GT | 30.2 | 31.8 | - | 66.0 / 66.0 | 2026-11-05 00:38:30 |


## What is simulated, and what is not

- Simulated: exact mesh geometry of the body and car v3 at the model's lens pose, flat shading, the user's track, 120 x 80 deg and two assumed lens models, 640 x 480 and the policy's 160 x 120 area downsample.
- **Not simulated**: glare and reflections (a glossy window or a shiny inner wall in front of the lens would add pixels; Opus/Fable describe an open, matte-black mouth), vignetting, the real lens' distortion and the real
  FOV (no measurement exists; the two non-pinhole models are assumptions), exposure/white balance, rolling shutter, dust. The body colour in the renders (dark red) and the car (grey) are arbitrary: only geometry counts.
- **Pinhole unless stated**: the 120 x 80 pinhole is the designers' keep-out pyramid, not a lens that exists.
- **Static body**: the same pixels are covered all the time; suspension moves camera and body together. Body flex, print tolerance, mounting play and a body that sits 2 mm differently are not modelled.
- Camera roll/yaw and lateral offset were not swept (model: roll 0 sd 5 deg, yaw 0 sd 3 deg, y 0 sd 6 mm); pitch and lens height (two sets) were.
- The mouth cut-outs use the lens centre; the optical centre inside a real lens barrel may be a few mm behind the point used here (a 1 mm shift is below the 5 deg design margin for every concept).
- **Fable's own `checks.json`** gives the hood band of H1/H2 as 8.7 deg of 80; this test measures 9.9 deg (centre column of the current STL, which Fable rewrote at 19:44; their `checks.json` is from 19:52, so the
  definitions differ rather than the file). Opus's H1 value (9.17) agrees with this test (9.1). Both are inside the 10 deg limit.
- A policy trained on unmasked images will see the hood band as a new constant feature (a dark band across the bottom 12.7-15.4% of the image): any H concept needs the same mask (or crop) in the sim's camera
  pipeline for training and for the on-car preprocessing; the percentages above are what that mask must cover.

## What to measure on the real car (settles the lens and the pitch)

1. **Read the module name** (30 seconds, decides most of this): on the Pi, `grep -E 'dtoverlay|camera_auto_detect' /boot/firmware/config.txt` and `rpicam-hello --list-cameras` (or `libcamera-hello --list-cameras`).
   It prints the sensor (`imx219` = Camera Module 2, `imx708` = Module 3, `imx708_wide` = Module 3 Wide) and the modes. Write down any extra lens or "wide" marking on the board.
2. **A frame with a ruler grid, from the car's own camera, as the policy gets it**: print a flat grid (25 mm squares, at least 12 x 9 squares, e.g. an A3 checkerboard at 100%), glue it to a rigid board, stand
   the board vertical on the table. Put the car (camera in its mounted position, **no body**, wheels on the table) with the lens axis square to the board, the lens **250 mm** from the board (measure lens-to-board with a ruler, +-2 mm) and the
   board centred. Grab one raw 640 x 480 frame through the car's camera node (the same path the policy uses, no crop, resize off) and one at 160 x 120. Straight board lines that bow toward the corners = fisheye (then a second frame at 120 mm to read
   the outer squares). Note on the sheet: board square size, lens-to-board distance, lens height above the table (the disputed 111-136 mm).
3. **A floor frame for pitch and the lower FOV edge**: lay a tape measure along the floor straight ahead of the car, with 5 cm cross marks, and photograph from the same camera pose: the nearest mark that appears at the bottom image row gives the true lower
   FOV edge (the model predicts 90 mm ahead of the lens for 120 x 80 deg and the Camera Module 2 gives about 158 mm); the horizon row (or a known-height target at 1 m) gives the pitch. Two numbers, +-1 deg.
4. **With a body printed (or a card mock-up of the hood band at the measured height/angle)**, repeat step 3: the row where the hood edge meets the floor marks should match the `centre column from ... deg below axis` column here.
   Photograph in the same light with a glossy and a matte mouth to see whether reflections add pixels.

## Files

- `camera_view_sheet.png` main contact sheet (pinhole 120x80); `camera_view_sheet_fisheye.png`, `camera_view_sheet_cm2.png` the two other lens models; `*_lens119mm.png` the same on the 119 mm-lens car set.
- `renders/<lens>/<concept>_{straight,corner}_{view,nobody,mask,diff}.png` (640 x 480; `policy160/*_view160.png` at the policy size; `car_self/` the car's own pixels, always 0 here). `renders_fableCar/` the 119 mm set;
  `renders_pitch{-8,-5,+5,+8}/` the same images for the pitch sweep (pinhole and Camera Module 2 only).
- The four best single images: `renders/pin120x80/opus_C1_corner_view.png` (clean mouth, corner entry), `renders/pin120x80/fable_H1_corner_view.png` (hood band) with its `..._corner_diff.png`,
  `renders/fish120x80/styled_v1_corner_view.png` (clean shell, corner clipping under the assumed fisheye) and `renders/pin120x80/opus_H1_straight_mask.png` (what a fixed hood mask must cover).
- `metrics_astra.json|csv`, `metrics_fable.json`, `metrics_astra_pitch{-8,-5,+5,+8}.json`, `tables_astra.md`, `tables_fable.md`, `validate_mask.json`, `run_*.log`.
- Code: `lens.py` (lens models), `run_camera_test.py` (Genesis passes + metrics), `make_sheet.py`, `make_readme.py`, `validate_mask.py` (independent ray check), `make_track.py`, `prep_models.py`, `run_all.sh`.
  Re-run: `systemd-run --user --unit=camtest-final --working-directory=$PWD ./run_all.sh` (about 8 minutes).

## Checks run

- **Independent mask check**: 900-1500 rays per case from the lens through the same lens model, cast against the body STL with trimesh (no Genesis) and compared with the mask PNG:

| concept | lens | rays | agreement, random pixels | agreement, 3 px band around the mask edge |
|---|---|---|---|---|
| Opus H1 crew-cab pickup | pin120x80 | 1500 | 99.9% | 93.5% |
| Opus H1 crew-cab pickup | fish120x80 | 1500 | 100.0% | 98.0% |
| Fable H1 rally hot hatch | pin120x80 | 1500 | 99.8% | 100.0% |
| Fable H1 rally hot hatch | fish120x80 | 1500 | 99.8% | 96.7% |
| clean shell styled_v1 (Fable) | pin120x80 | 900 | 100.0% | n/a (empty mask) |
| clean shell styled_v1 (Fable) | fish120x80 | 1500 | 100.0% | 98.3% |
| Opus C2 rally-raid buggy | pin120x80 | 900 | 100.0% | n/a (empty mask) |
| Opus C2 rally-raid buggy | fish120x80 | 1500 | 100.0% | 99.8% |
| Astra C3 forward utility coupe | pin120x80 | 900 | 100.0% | n/a (empty mask) |
| Astra C3 forward utility coupe | fish120x80 | 1500 | 100.0% | 98.5% |

- Opus's own hood-band numbers (9.17 / 8.99 / 9.34 deg) and mouth margins are reproduced by the pixels (Opus H1 9.1, H2 9.0, H3 9.1 deg; C1's mouth starts at 45.9 deg below the axis for a 45.3 deg design cut).
- Every image on the sheets and the single views, masks and diffs were opened and looked at (see the report).
