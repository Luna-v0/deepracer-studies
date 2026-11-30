# realtrack

Automatic evaluation of DeepRacer runs on the lab track from the outside phone camera: the car's
blue tail LED is tracked in every frame and projected onto a metric model of the track, giving the
car's path in track coordinates, per-run scores, a leaderboard across sessions, a per-frame table
for system identification, and a genesis twin of the track.

Everything is open source (OpenCV, NumPy, SciPy, pandas, pyarrow, matplotlib, PyYAML; OCR uses the
system `tesseract` binary). CPU only.

## After a session: one command

```bash
cd tools/realtrack
uv sync                                   # once
rsync -a lcc:Deepracer/stats/runs/ ~/deepracer-runs/          # the kit's telemetry + RUNS.md
scp lcc:Deepracer/models/models.json ~/deepracer-runs/
uv run realtrack ingest "/mnt/nas/MyPhotos/deepracer/Physical test" \
    --telemetry ~/deepracer-runs --models ~/deepracer-runs/models.json --jobs 3
```

Already-processed videos are processed again (their background is cached); add `--only 20261018`
to restrict to one day. Results go to `runs/` (git-ignored) and the leaderboard is rebuilt from
every session found there: `runs/leaderboard.md` (+ `.csv`, `_by_session.csv`,
`_by_throttle.csv`, `attempts_all.csv`).

Other commands:

| command | what |
|---|---|
| `realtrack rescore --telemetry ... --models ...` | re-run everything after the decode pass (occlusion, metric positions, attempts, alignment, latency, scores, figures) from the saved `raw_detections.parquet` |
| `realtrack leaderboard` | rebuild the leaderboard only |
| `realtrack calibrate <video>` | register one video to the track design, print every check, write an overlay |
| `realtrack pick <video>` + `realtrack calibrate <video> --clicks <file>` | manual fallback: click the white lines / dashes / tape crosses |
| `realtrack twin` | export the genesis track twin to `twin/` |
| `realtrack ingest/calibrate ... --distortion k1\|k1k2 [--free-pp]` | OPTIONAL lens model in the per-video fit (default off; see "Lens model") |
| `realtrack ingest/rescore ... --ref-offset-long M [--ref-offset-lat M]` | OPTIONAL reference point ahead of the LED (default 0; see "Reference point") |
| `realtrack sections [--refresh] [--show VIDEO]` | per-section metrics: `sections.csv` per video, `runs/sections_all.csv`, `runs/sections_agg.csv` (see "Per-section metrics") |
| `realtrack check-distortion VIDEO... \| --survey \| --joint VIDEO...` | re-fit from the cached background with / without distortion and report the effect on (s, d) and the metrics |
| `realtrack check-offset VIDEO... --offsets 0.10 0.15` | the effect of an ASSUMED LED -> car-centre offset |
| `realtrack ingest/rescore ... --footprint [--departure-rule footprint]` | OPTIONAL footprint on/off-track test (car rectangle oriented by the heading; see "Footprint on / off-track test") |
| `realtrack check-footprint [VIDEO...]` | footprint vs LED-point departures on cached runs (all videos by default) with a sensitivity sweep |
| `realtrack accuracy --synthetic` / `--marks marks.csv --frames ... --calib ...` | marked-pose accuracy test of the projection (see "Accuracy test") |
| `realtrack sysid --telemetry ~/deepracer-runs [--n-boot 200] [--n-perturb 200]` | command -> response system ID over every scored video with a command log (see below) |

## System ID (`realtrack sysid`)

Joins every scored video with its kit run (`R*/R*_servo.csv` or `_e2e.csv`) or car-kit maneuver
(`maneuvers/<run_id>/commands.csv`, with `maneuvers/calibration_runs.csv` for its wall time) and
writes `runs/sysid/`: `sysid.md` (each genesis knob next to the measured value and its 90 %
cluster-bootstrap interval), `sysid.json` (every fit), `steering_response.png`,
`speed_vs_throttle.png`, `alignment.png`, `data_map.png` and the sample tables. Alignment without a
sync event: the GO anchor (motion onset from rest) where accepted, else the boot wall clock shifted
by the median GO - wall offset, then a per-run steering cross-correlation inside that clock's error.
There is no absolute latency (the anchor's own delay is unknown). The steering map is fitted with
and without L/R locks; the locks are only identified where the samples reach them (`coverage_u`).
`--h-led-alt` repeats every fit at other LED heights (default base +-3 cm: 0.06 and 0.12 m; the base height is `geometry.H_LED_M`).

What the numbers do and do not support (the tool writes the same wording into `sysid.md` and the `claims` field of
`sysid.json`):

- **Steering bias**: about -4.7 deg to the right at u = 0, with the range given by the video bootstrap *plus* the
  alignment-error perturbation (`--n-perturb`: every run's alignment is re-drawn from its own timing error and the
  steering map refitted; the range is widened to include the extrapolation to no timing error). The sampling-only
  bootstrap interval is not the uncertainty. The independent check is the two alignment-free car-straight runs
  (u = 0 exactly): -4.4 and -5.0 deg. Their limits: one placement, one direction ("there"), about 1.7 s each, so
  two samples without an error bar.
- **L/R gain ratio and the full-lock angles are unmeasured.** The fits give numbers, but timing error alone turns a
  symmetric car into an apparent ratio far from 1 on right-heavy commands (a synthetic weave: about 2; the test setup:
  0.8-1.2), the other fits of the same data span 0.6-7, and only 56 / 49 samples reach
  |u| > 0.6. Use the 09-16 tape (full lock L 16.6, R 13.8 deg at throttle 0.35) until car-radius L/R runs exist.
- **Throttle -> speed**: T0 = 0.251 is a *running* deadband of a car that is already moving (attempts enter the fit at
  the first speed > 0.15 m/s, so a car that stalled never enters); it is not a threshold from rest. The car-straight
  squares sit about 20-25 % above the fit line (their medians include the 0.67 s ramp). The car at throttle 0.40
  is about 0.8-1.1 m/s, not 0.92 [0.84, 1.00] (that interval is sampling only).
- **Alignment**: 19 runs are aligned but only 4 have their own accepted steering-response peak; 15 take the prior
  L0 = -0.18 s (the median of 3 accepted GO runs). The 0.24 s wall-clock scatter comes from n = 6 runs (5 morning boots);
  the one afternoon run among them (R36, the -1.53 s outlier) is the only evidence for the afternoon wall-clock runs
  (R33, R39, R40, R48). Treat 0.24 s as a low-confidence estimate.
- `realtrack sysid --alignment-only` adds the perturbation to a saved `sysid.json` (no other refit), rewrites
  `sysid.md` and the figures; `--figures-only` redraws the figures only.

## What it does per video

1. **Background**: per-pixel median of 41 frames (removes the car and moving people).
2. **Calibration (re-fit for every video)**: the track DESIGN
   (`~/.SecretProjects/physical_track/render_quarter.py`: a stadium, R_MID 1.17 m, 0.66 m asphalt,
   0.04 m white lines, a 1.25 m half-straight, 8 dashes per quarter) is registered to the image: a
   pinhole camera (focal length + pose; square pixels, centred principal point, no lens distortion
   unless `--distortion` asks for it, see "Lens model") is fitted with a
   robust loss to the skeletons of the detected white lines and to the yellow dash centroids (each
   dash to its nearest design dash, which fixes the position along the track). Initialisation:
   the known placements in `calib/`, else a search seeded by the long straight's two edge lines.
   Checks written to `metrics.json`: residuals in px, road-mask IoU, the lane width per station
   near vs far, straightness of the straight's lines, a hold-out refit without the inner line,
   dash spacing vs design, a free-radius refit (as-built radius), ECC registration to a rendered
   top-down template, and the track-agnostic constant-width self-calibration. A video whose fit is
   bad is **refused** (`status: calibration_failed`); a moved camera is detected by aligning the
   video's background with each known placement's reference image.
3. **LED tracking**: every frame; the LED is found at 960 px width (a saturated blue core is
   required, LED-coloured background pixels are ignored), refined at full resolution. A frame is
   invalid when a hand is on the car (within 1 car length of the LED more than 3 % new
   skin-coloured pixels or 30 % foreground, or 30 % foreground within 2 car lengths; tuned on 30
   labelled frames, `OCC_*` in pipeline.py; it catches ~8 of 10 hand frames), on an implausible jump, or when the position is past the tile's walls (a carried
   car projects there), or faster than 2.2 m/s (carried by hand close to the floor). An operator
   walking next to the car is NOT an occlusion.
4. **Metric position**: the LED's viewing ray is intersected with the plane z = h_led (default
   0.09 m = `geometry.H_LED_M`, the user's ruler measurement of 2026-11-09 -- whether it is the LED's centre
   or its top is to be confirmed; 0.12 m was assumed before; `--h-led`), not the floor: ignoring the height would put the car 0.03-0.23 m too far
   from the camera (median 0.10 m on the valid frames of the 41 videos at 0.09 m; was 0.04-0.30 m, median 0.14 m at 0.12 m; column `parallax_m`).
5. **Track coordinates (s, d)**, attempts (placed -> driving -> picked up), kinematics, telemetry
   alignment, command->response latency, scores (definitions in `realtrack/attempts.py`).

## Track frame and coordinates

Design frame, metres: corner C at the origin; the tile's straight along +x at y = 1.17 from x = 0
to the far wall at x = 1.25; the arc from 90 deg to the U-bend apex (-1.17, 0) at 180 deg.
`s` = arc length along the centreline, 0 at the U-bend apex, increasing **counter-clockwise**
(far wall -3.088 -> straight/arc joint -1.838 -> apex 0). `d` = lateral offset, **positive toward
the infield**; white-line centres at d = +-0.35, outer edges at +-0.37. A departure is
|d| > 0.37 - 0.10 (car half-width) = 0.27 for >= 0.15 s.

## Per-frame table (`frames.parquet` / `frames.csv`), one row per video frame

| column | unit | meaning |
|---|---|---|
| frame, t_video_s | -, s | frame index and presentation timestamp (variable frame rate, ~30 fps) |
| t_car_s | s | the same instant on the car's clock, seconds since the run's first command (NaN if not aligned) |
| led_u_px, led_v_px | px | LED centroid, full resolution |
| detected, occluded, jump, carried, valid | bool | LED found / a hand on the car / implausible jump / > 2.2 m/s (carried) / usable |
| fg_near_px, fg_frac_r1, fg_frac_r2, skin_frac_r1, car_footprint_px | px, -, -, -, px | foreground blob at the LED, foreground fractions within 1 / 2 car lengths and skin fraction within 1 car length (the hand test), the car's projected box |
| attempt | - | attempt id (-1 outside attempts) |
| x_m, y_m | m | LED position at z = h_led, design frame |
| x_floor_m, y_floor_m, parallax_m | m | the ray's floor intersection and its distance to (x, y): the error if the LED height were ignored |
| s_m, d_m | m | track coordinates of the LED |
| x_ref_m, y_ref_m, s_ref_m, d_ref_m | m | the car's REFERENCE point (LED + the reference offset along the heading, see "Reference point"); equal to x_m, y_m, s_m, d_m when no offset is set. `on_track` / `off_track`, the attempt scores and `sections.csv` use these |
| footprint_off, footprint_max_abs_d_m, footprint_min_abs_d_m, footprint_worst_corner, footprint_worst_d_m, footprint_heading_rad, footprint_heading_src | bool, m, m, FL/FR/RR/RL, m, rad, 0/1/2 | only with `--footprint`: any corner of the car rectangle beyond the line (`footprint_off`), the largest / smallest corner \|d\|, the corner with the largest and its signed d, the heading used and where it came from (0 none, 1 the LED velocity, 2 held from the last valid heading). Untested frames (no heading yet, or not valid) have `footprint_off` False and NaN distances |
| ref_offset_applied | bool | the offset was applied in this frame (False where the heading is undefined, < 0.15 m/s, or when no offset is set) |
| on_track, off_track | bool | \|d\| <= / > 0.27 |
| x_smooth_m, y_smooth_m | m | smoothed position |
| heading_rad, heading_raw_rad | rad | direction of travel (world frame, CCW +) |
| speed_mps, speed_raw_mps | m/s | |
| yaw_rate_radps, yaw_rate_raw_radps | rad/s | + = turning left |
| curvature_1pm, curvature_raw_1pm | 1/m | path curvature, + = turning left |
| accel_long_mps2, accel_lat_mps2, jerk_mps3 | | from the smoothing fit |
| steer_cmd, throttle_cmd, cmd_age_s | -, -, s | the last command received at that instant (zero-order hold) and its age |
| steer_cmd_lagged | - | the command at t - (estimated steering latency) |

Filters (`realtrack/kinematics.py`): RAW = central differences of the raw positions. SMOOTHED =
local cubic fitted in time (a Savitzky-Golay filter for non-uniform samples, zero phase): +-0.15 s
for position/speed/heading, +-0.25 s for yaw rate/curvature/jerk; heading and curvature are NaN
below 0.15 m/s. Windows never cross an attempt boundary.

Telemetry alignment (`metrics.json` -> `alignment`): the car clock is not wall clock. The GO
anchor puts the run's first command at the moment the car, at rest and visible, starts to move
(`fine: true`, ~0.05 s). It is checked against the wall clock (`*_servo.csv` mtime as fetched by
`car-kit`, kept by `rsync -a`, minus the session and a 9 s fetch delay; +-1 s) and replaced by it
when they disagree by > 2.5 s (`fine: false`: commands per frame are then only good to ~1 s, and
no latency or (command, response) pairs are computed). Copy the telemetry with `rsync -a`, not
`scp`, or the mtimes are lost.

Latency (`metrics.json` -> `latency`): the lag maximising the correlation of the commanded steering
with the measured curvature / yaw rate (and throttle with speed), 90 % interval by bootstrap over
attempts, fine-aligned runs only. **It is relative to the GO anchor** (which itself contains the
command -> first motion delay). An absolute latency needs a sync event both clocks see (e.g. the
kit blinking the tail LED at GO and logging the car time).

## Placement calibrations (`calib/`)

`calib/<placement>.json` + `.jpg` (reference background): camera (f, pose, centre, height), the
fit residuals and the checks. They are created automatically for each new camera placement; a
video in a known placement still gets its own fit, and reports its agreement with the placement.
The camera id field is a hook for more cameras (one shared track frame).

## Manual overrides (`overrides.yaml`)

Per video stem: `model`, `throttle`, `run` (or null for an unlogged run; a maneuver's run_id),
`align_video_t`, `skip`, `placement` (use that saved placement as is, no per-video fit),
`ref_offset_long_m` / `ref_offset_lat_m` / `ref_offset_source` (the reference point of that run, see
"Reference point").

## Lens model (optional; default unchanged)

By default the camera is a pinhole (focal length + pose, principal point at the image centre) and the
phone is assumed to have removed the lens distortion. `--distortion k1` (or `k1k2`) and `--free-pp` add,
to the per-video fit only, radial distortion on the normalised coordinates, `x_d = x_n (1 + k1 r^2 + k2 r^4)`
(k1 > 0 pincushion, < 0 barrel), and a free principal point. The pinhole registration is done first and
the extended fit starts from it; the extended camera is kept when it is valid and does not fit worse
(`metrics.json` -> `calibration.distortion` has both fits). Border pixels farther than 6 px from the
pinhole fit are left out of the extended fit (a free k1 would bend to wall / monitor pixels). k1, k2 are
written to the camera dict only when non-zero, so calibrations without them are unchanged and old
`calib/*.json` load as before; `Camera.pinhole()` drops them, `Camera.undistort_px()` undoes them.
`H_floor`, ECC and selfcal are the pinhole camera.

What `realtrack check-distortion` found on the 2026-10-17 morning videos (R21 112927, R22 113344, R23 113815,
R32 121318; `runs/checks/distortion_check.md`, `distortion_survey.md`, `distortion_joint.md`):

- k1 lowers the border-line residual (median 0.62-0.77 -> 0.39-0.49 px) and the dash residual (R23 1.9 -> 0.8,
  R32 2.1 -> 0.65 px) and lands the held-out inner line closer to its design offset in 3 of 4 videos. k1 is
  +0.07 on the two 4K placements, +0.16 on the two 720p videos, and +0.057 shared by six independent 4K placements
  of that session; the other sessions give 0.00-0.02.
- The **principal point is not identified** from one view of the planar track (it ends on the +-5 % bound in 3 of 4
  videos); fitted jointly over six placements with k1 it stays at the image centre (offset (-0.3, +4.4) px).
  `--free-pp` is for experiments only.
- k2 is not identified on one placement either (R21, R22 end on the bound).
- The change of the LED's (s, d) over the clean full-arc passes is at most 0.5 cm in d and 1.2 cm in s (2.3 cm at the
  far end of R32), speeds change by < 1 % and mean |d| by < 0.2 cm; no departure or clean-pass decision changed.
  The default stays the pinhole fit.

## Reference point (LED vs car centre)

The LED marks the REAR of the car. `ref_offset_long_m` (m ahead of the LED along the heading) and
`ref_offset_lat_m` (m to the left of the heading) define the car's reference point; both default to 0, so the
reference point is the LED until someone measures the offset. Set them per run in `overrides.yaml`
(`ref_offset_long_m`, `ref_offset_lat_m`, `ref_offset_source: "measured 2026-11-12"` or `"ASSUMED"`) or for every run
with `--ref-offset-long` / `--ref-offset-lat` (`ingest`, `rescore`). The offset is applied after the heading is known: the
heading is the direction of the LED's smoothed velocity and is undefined below 0.15 m/s, where the LED position is kept.
`frames.parquet` / `.csv` get `x_ref_m, y_ref_m, s_ref_m, d_ref_m, ref_offset_applied`; `on_track` / `off_track`, the
attempt scores (departures, clean pass, completion, mean |d|) and `sections.csv` use the reference point; the kinematics
(speed, heading, jerk) stay those of the LED, and `valid` / the walls test stay LED-based. Reversing would flip the sign
(the heading cannot tell). `metrics.json` -> `ref_offset` records what was applied. `realtrack check-offset` quantifies
the effect of an assumed offset on cached runs.

## Footprint on / off-track test (optional; default unchanged)

The default departure rule is a point rule: the reference point's |d| > 0.37 - 0.10 = 0.27 m for >= 0.15 s, i.e. a fixed car
half-width that ignores the heading; an angled car's front corner crosses the line before the LED does. `--footprint` puts the car's
rectangle on the track at every frame, oriented by the heading (the smoothed direction of the LED's velocity; below 0.15 m/s the last
valid heading of the attempt is held, `--footprint-max-hold S` limits that; before the first heading a frame is not tested), and calls a
frame OFF when any corner is beyond |d| `--footprint-limit` for THAT corner's own (x, y): `outer` = the outer edge of the white line,
0.37 m (default), `centre` = the line centre 0.35 m, or a number. A footprint departure is OFF for >= 0.15 s, as for the point rule.
`--footprint-points wheels` tests the four outer wheel contact points instead of the body corners.

Position of the rectangle: it extends `front` ahead of and `rear` behind the reference point. `--footprint-anchor rear` = the LED is at the
rear edge of the body (rear 0, front L); `centre` = the reference point is the car centre (use it once the reference offset is the measured
LED -> centre distance); `auto` (default) = `centre` when a reference offset is set, else `rear`.

Dimensions, from the URDF / mesh assets of the AWS DeepRacer Evo and **not measured on the lab car**
(`deepracer-genesis/deepracer_genesis/assets/urdf/deepracer/deepracer_processed.urdf`; the same joint origins and the same meshes are in
`deepracer-env/simulation/urdf/deepracer/deepracer_single_cam.urdf`): length 0.3242 m and width 0.1877 m of the body shell
(`meshes/deepracer/car_body_link_v3.STL` bounding box), width over the wheels 0.1962 m (rear axle y = +-0.08105 plus half the 0.034 m wheel;
the default `--footprint-width`), wheelbase 0.163974 m (also `physics/limits.py` WHEELBASE_M), the shell 0.0767 m behind the rear axle and
0.0835 m ahead of the front axle. Where the LED sits on the car is not known (assumed: at the rear edge on the centre line); measure it.

Outputs next to the departure columns: per frame the `footprint_*` columns above; per DRIVE attempt (`attempts.csv`, `attempts_all.csv`)
`footprint_departure` (a run of OFF frames >= 0.15 s), `footprint_n_departures`, `footprint_first_off_t` (video time of the first), `footprint_off_frames`,
`footprint_max_abs_d_m`, `footprint_nohead_frames`, `footprint_lead_s` (the point rule's first departure time minus the footprint's, when both),
`footprint_departures` (list). They change no decision: `n_departures`, `bend_clean`, `completion`, the leaderboard and `on_track` / `off_track`
stay the point rule's, unless `--departure-rule footprint`, which makes the footprint departures the ones those scores use (`departures_rule`, and
`led_n_departures` keeps the point rule's count). `metrics.json` -> `footprint` records the settings. `realtrack check-footprint` compares the two rules on
cached runs and sweeps the dimensions, the LED position and heading noise (`runs/checks/footprint_check.md`).

## Per-section metrics (`sections.csv`)

The visible tile is cut into sections of `--section-width` (default 0.5 m) of s, aligned to the arc/straight joint
(s = -1.838 is an edge; edges run from it in steps of the width toward both ends; the two end sections are what is left).
Default edges (m): -3.088 | -2.838 | -2.338 | -1.838 | -1.338 | -0.838 | -0.338 | 0.000, i.e. section 0 = [-3.088, -2.838)
(0.25 m) ... section 6 = [-0.338, 0.000] (0.34 m); sections 0-2 are the straight, 3-6 the arc. A frame past either end of the tile
goes into the end section. Written by `ingest` / `rescore` / `realtrack sections`:

- `<run>/<video>/sections.csv`: one row per (attempt, section) with at least one valid frame, every attempt;
- `runs/sections_all.csv`: all of them with `session, model, throttle, run`;
- `runs/sections_agg.csv`: DRIVE attempts with a direction pooled per run (`level = run`: run, video, model, direction) and per
  model and direction (`level = model`); every section is listed for every group (`n_covered = 0` where nothing was driven).

| column | meaning |
|---|---|
| video, attempt, drive, direction, section, part | the attempt (placed -> driving -> picked up), whether it is a drive attempt, its direction (CCW / CW), the section index and `straight` / `arc` |
| s_lo_m, s_hi_m, length_m | the section's edges and length |
| n_valid | valid frames of the attempt in the section (every speed) |
| n_moving | of those, the frames faster than `--section-min-speed` (default 0.10 m/s; 0 = all): the base of every statistic below, a parked car is not driving through the section |
| n_required, covered | frames needed (`--section-min-frames`, default 8 for a full-width section, proportionally fewer, at least 3, for the shorter end sections) and `n_moving >= n_required` |
| s_extent_m | span of s of the moving frames (small = the car loitered) |
| off_track_frames | moving frames with \|d\| > 0.27 |
| abs_d_mean_m, abs_d_max_m, d_mean_m | mean and max of \|d\| and the signed mean d (+ = infield) of the reference point |
| speed_mean_mps | mean speed of the moving frames |
| jerk_rms_mps3, n_jerk | rms of the path jerk (magnitude of the third derivative of the LED path) |
| steer_rate_rms_1ps, n_steer | rms of d(steer command)/dt between consecutive frames: only for runs whose command log is aligned to the video by the GO anchor (`alignment.fine`), else empty (the commands would land in the wrong sections) |

`sections_agg.csv` columns: `level, run, video, model, direction, section, part, s_lo_m, s_hi_m, length_m, n_attempts` (attempts with a
valid frame there), `n_covered`, `covered` (`n_covered >= 1`), `n_valid`, `n_moving` (of the covered attempts), `abs_d_mean_m` / `d_mean_m` /
`speed_mean_mps` (weighted by n_moving), `abs_d_max_m` (max over attempts), `d_mean_sd_between_attempts_m` (spread of the attempts' mean d),
`jerk_rms_mps3` / `steer_rate_rms_1ps` (pooled rms), `off_track_frames`.

## Accuracy test (marked poses)

`realtrack/accuracy.py` is the analysis of an independent accuracy test: tape marks at known (s, d) on the mat, the LED held
exactly above each mark at the LED height, a few seconds of video per mark, several camera placements. `standard_marks()` gives the
12 marks (seven on the arc, five on the straight, d = 0 / +0.20 / -0.20 m four times each, every s at a dash or gap centre so it can
be measured from the print). `marks.csv`: `mark, s_m, d_m` (or `x_m, y_m`), `t0_s, t1_s` (video time window with the LED on the mark),
optional `h_led_m` (measured). `realtrack accuracy --marks marks.csv --frames <run>/frames.parquet --calib <run>/metrics.json` writes the
per-mark error (design frame, (s, d), along / across the line of sight), per-region statistics, the LED height the data imply and the
proposed acceptance verdict (`DEFAULT_CRITERIA`: d bias 1 cm, d rms 1.5 cm, d max 2.5 cm, s rms 2.5 cm, s max 4 cm, p95 error 3 cm).
`realtrack accuracy --synthetic` runs the same analysis on synthetic data (known camera, pixel noise, a camera fitted from the design,
unmodelled lens distortion or a wrong LED height): the self-test and the noise floor of the method.

## Limits of a single camera

Only the walled quarter tile exists physically and only what the camera sees is measured (the
2026-10 placements see 2.4-3.1 m of the 3.09 m tile). Hands on the car, the LED hidden behind the
car body, and the far end (3-4 m away: ~1 cm per px) limit what is measured. The LED marks the rear
of the car, not its centre (see "Reference point": the offset is a parameter, 0 until measured); heading
comes from the LED's velocity, so it is undefined when the car is slow.
