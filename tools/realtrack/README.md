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
`--h-led-alt` repeats every fit at other LED heights (the height is not measured).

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
   pinhole camera (focal length + pose; square pixels, centred principal point) is fitted with a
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
   0.12 m, `--h-led`), not the floor: ignoring the height would put the car 0.1-0.3 m too far
   from the camera (column `parallax_m`).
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
| s_m, d_m | m | track coordinates |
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
`align_video_t`, `skip`, `placement` (use that saved placement as is, no per-video fit).

## Limits of a single camera

Only the walled quarter tile exists physically and only what the camera sees is measured (the
2026-10 placements see 2.4-3.1 m of the 3.09 m tile). Hands on the car, the LED hidden behind the
car body, and the far end (3-4 m away: ~1 cm per px) limit what is measured. The LED marks the rear
of the car, not its centre; heading comes from the LED's velocity, so it is undefined when the car
is slow.
