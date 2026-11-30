"""Validation for the S_HPO objective: old score vs proposal Eq 3.1 on disk runs.

Recomputes, per real run, the old objective (completion + 5e-4 * progress,
mean over held-out tracks) and the proposal's S_HPO (mean_speed / (1 + c *
halts/episodes) per track, c = 10 = HALT_PENALTY_C, mean over held-out
tracks), and prints the ranking change. Pure JSON: runs on plain python3;
with the genesis venv it also cross-checks against the live
``experiments.scripts.hpo_prelim.score`` (guarded import).

The speed is read from the scored blocks' ``speed`` field (per-block mean
m/s, episode-weighted in pool_track). All on-disk safe_recipe blocks and
hpo_prelim eval records checked carry a speed, so the c-in-{1, 10, 100}
sensitivity check runs on the existing data without new training; a block
without speed scores 0.0 under the speed-based S_HPO.

Usage: python3 experiments/scripts/validate_shpo.py   (from the studies root)
"""
from __future__ import annotations

import glob
import json
import os

STUDIES = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
RECIPE = os.path.join(STUDIES, "runs", "safe_recipe_20261111", "scores")
HPO_FINAL = os.path.join(
    STUDIES, "runs", "hpo_prelim", "hpo_prelim_feature_final"
)
HELD = ("Bowtie_track", "New_York_Track", "thunder_hill_open", "arctic_open")
FINAL_CKPT = "008978432"
PROGRESS_WEIGHT = 5e-4
#: proposal Eq 3.1 halt penalty c (hpo_prelim.HALT_PENALTY_C mirrored here so
#: the script stays import-free; section C cross-checks against the live score)
HALT_PENALTY_C = 10.0
MISSING: list[str] = []


def pool_track(blocks: list[dict]) -> dict:
    """Pool a scored track's blocks into one metrics dict, episode-weighted.

    Args:
        blocks: The JSON's per-block records ({episodes, halts, flips,
            completion, progress_m, speed, ...}).

    Returns:
        {episodes, halts, flips, completion_rate, mean_progress_m,
        mean_speed_mps} summed / episode-weighted; rates are 0.0 and the
        speed 0.0 when a field or episode is absent.
    """
    eps = sum(int(b.get("episodes", 0) or 0) for b in blocks)
    halts = sum(int(b.get("halts", 0) or 0) for b in blocks)
    flips = sum(int(b.get("flips", 0) or 0) for b in blocks)
    for b in blocks:
        for k in ("halts", "flips", "episodes", "completion", "progress_m",
                  "speed"):
            if k not in b:
                MISSING.append(k)
    if eps == 0:
        return dict(episodes=0, halts=halts, flips=flips,
                    completion_rate=0.0, mean_progress_m=0.0,
                    mean_speed_mps=0.0)
    comp = sum(float(b.get("completion", 0.0)) * int(b.get("episodes", 0) or 0)
               for b in blocks) / eps
    prog = sum(float(b.get("progress_m", 0.0)) * int(b.get("episodes", 0) or 0)
               for b in blocks) / eps
    speed = sum(float(b.get("speed", 0.0)) * int(b.get("episodes", 0) or 0)
                for b in blocks) / eps
    return dict(episodes=eps, halts=halts, flips=flips,
                completion_rate=comp, mean_progress_m=prog,
                mean_speed_mps=speed)


def old_score(m: dict) -> float:
    """The replaced objective: completion + 5e-4 * mean progress."""
    return (m.get("completion_rate", 0.0) or 0.0) + PROGRESS_WEIGHT * (
        m.get("mean_progress_m", 0.0) or 0.0
    )


def new_score(m: dict) -> float:
    """The proposal Eq 3.1 S_HPO for one track (same formula as hpo_prelim.score)."""
    speed = m.get("mean_speed_mps")
    speed = float(speed) if speed is not None else 0.0
    eps = int(m.get("episodes", 0) or 0)
    if eps <= 0:
        return speed
    return speed / (1.0 + HALT_PENALTY_C * int(m.get("halts", 0) or 0) / eps)


def score_cell(path: str) -> dict:
    """One scored cell (arm, seed, car) -> pooled held-out metrics and both objectives."""
    d = json.load(open(path))
    arm = os.path.basename(os.path.dirname(path))
    car = os.path.basename(path).split(".")[1]
    tracks = {t: pool_track(d[t]) for t in HELD if t in d}
    for t in HELD:
        if t not in d:
            MISSING.append(f"track:{t}")
    n = len(tracks) or 1
    mean_comp = sum(m["completion_rate"] for m in tracks.values()) / n
    eta = sum(m["halts"] / m["episodes"] if m["episodes"] else 0.0
              for m in tracks.values()) / n
    phi = sum(m["flips"] / m["episodes"] if m["episodes"] else 0.0
              for m in tracks.values()) / n
    old = sum(old_score(m) for m in tracks.values()) / n
    new = sum(new_score(m) for m in tracks.values()) / n
    return dict(run=f"{arm}/{car}", arm=arm.rsplit("_s", 1)[0],
                seed=int(arm.rsplit("_s", 1)[1]), car=car,
                mean_comp=mean_comp, eta=eta, phi=phi, old=old, new=new,
                per_track={t: (m["episodes"], m["halts"], m["flips"],
                               m["completion_rate"], m["mean_progress_m"],
                               m["mean_speed_mps"])
                           for t, m in tracks.items()})


def ranks(cells: list[dict], key: str) -> dict[str, int]:
    """Descending ranks (1 = best), ties broken by run name; ties flagged."""
    order = sorted(cells, key=lambda c: (-c[key], c["run"]))
    out = {c["run"]: i + 1 for i, c in enumerate(order)}
    return out


def tie_note(cells: list[dict], key: str) -> str:
    """One-line tie summary: largest exactly-equal-value group under ``key``."""
    vals: dict[float, int] = {}
    for c in cells:
        vals[round(c[key], 10)] = vals.get(round(c[key], 10), 0) + 1
    v, n = max(vals.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    return f"largest exact tie: {n} cells at {v:.4f}"


def print_table(rows: list[dict], with_rank: bool) -> None:
    head = (f"{'run':22s} {'meanC':>6s} {'eta':>7s} {'phi':>7s} "
            f"{'old':>7s} {'S_HPO':>7s}")
    if with_rank:
        head += f" {'rk_old':>6s} {'rk_new':>6s} {'d':>4s}"
    print(head)
    for c in rows:
        line = (f"{c['run']:22s} {c['mean_comp']:6.3f} {c['eta']:7.4f} "
                f"{c['phi']:7.4f} {c['old']:7.4f} {c['new']:7.4f}")
        if with_rank:
            line += (f" {c['r_old']:6d} {c['r_new']:6d} "
                     f"{c['r_old'] - c['r_new']:+4d}")
        print(line)


def main() -> None:
    """Run the two validation sections and the live-formula cross-check."""
    cells = []
    for group in ("stage4", "stage4ref", "stage1"):
        for p in sorted(glob.glob(
            f"{RECIPE}/{group}/*/{FINAL_CKPT}.*.on.json"
        )):
            if group == "stage1" and "/safe_wide_s" not in p:
                continue  # stage1 keeps only safe_wide (the rest = other arms)
            cells.append((group, score_cell(p)))

    print("=== A. safe_recipe_20261111, final ckpt, offsets on, held-out tracks ===")
    print("    ranking within each car over the stage4 family (safe_wide s1-10 "
          "re-roll + safe_wide0 s21-25)")
    fam = [c for g, c in cells if g in ("stage4", "stage4ref")]
    for car in ("matched", "trc", "zerolat", "arm01"):
        sub = [c for c in fam if c["car"] == car]
        ro, rn = ranks(sub, "old"), ranks(sub, "new")
        for c in sub:
            c["r_old"], c["r_new"] = ro[c["run"]], rn[c["run"]]
        sub.sort(key=lambda c: c["r_new"])
        moved = sum(1 for c in sub if c["r_old"] != c["r_new"])
        best_old = next(c for c in sub if c["r_old"] == 1)
        best_new = sub[0]
        print(f"\n-- car {car}: {moved}/{len(sub)} cells change rank; "
              f"old #1 {best_old['run']} -> new #1 {best_new['run']}")
        print(f"   old: {tie_note(sub, 'old')} | "
              f"S_HPO: {tie_note(sub, 'new')}")
        print_table(sub, with_rank=True)
        for arm in ("safe_wide", "safe_wide0"):
            a = [c for c in sub if c["arm"] == arm]
            print(f"   mean {arm:11s} old {sum(c['old'] for c in a)/len(a):.4f}"
                  f"  S_HPO {sum(c['new'] for c in a)/len(a):.4f}")

    extra = [c for g, c in cells if g == "stage1"]
    if extra:
        print("\n-- stage1 safe_wide (same seeds, older scorer run) --")
        print_table(sorted(extra, key=lambda c: (c["car"], c["seed"])),
                    with_rank=False)

    print("\n=== B. hpo_prelim/hpo_prelim_feature_final eval_record holdouts ===")
    fins = []
    for p in sorted(glob.glob(f"{HPO_FINAL}/*/eval_record.json")):
        hold = json.load(open(p)).get("holdout") or {}
        tracks = {t: m for t, m in hold.items() if t in HELD}
        n = len(tracks) or 1
        counters = any("halts" in m for m in tracks.values())
        fins.append(dict(
            run=os.path.basename(os.path.dirname(p)),
            mean_comp=sum(m.get("completion_rate", 0.0) or 0.0
                          for m in tracks.values()) / n,
            eta=sum((m["halts"] / m["episodes"]) if m.get("episodes") else 0.0
                    for m in tracks.values()) / n if counters else float("nan"),
            phi=float("nan") if not counters else sum(
                (m["flips"] / m["episodes"]) if m.get("episodes") else 0.0
                for m in tracks.values()) / n,
            old=sum(old_score(m) for m in tracks.values()) / n,
            new=sum(new_score(m) for m in tracks.values()) / n,
        ))
    if fins:
        ro, rn = ranks(fins, "old"), ranks(fins, "new")
        for c in fins:
            c["r_old"], c["r_new"] = ro[c["run"]], rn[c["run"]]
        fins.sort(key=lambda c: c["r_new"])
        moved = sum(1 for c in fins if c["r_old"] != c["r_new"])
        print(f"    these eval_records hold mean_speed_mps but no halt "
              f"counters, so the halt rate falls back to 0: S_HPO here is the "
              f"per-track mean speed, mean over held-out tracks (eta/phi = "
              f"nan, old is the completion+progress form). {moved}/{len(fins)} "
              f"change rank.")
        print_table(fins, with_rank=True)

    print("\n=== C. cross-check against the live hpo_prelim.score() ===")
    try:
        from experiments.scripts.hpo_prelim import score
        worst = 0.0
        for _, c in cells:
            for eps, h, f, comp, prog, spd in c["per_track"].values():
                m = dict(episodes=eps, halts=h, flips=f, mean_speed_mps=spd,
                         completion_rate=comp, mean_progress_m=prog)
                worst = max(worst, abs(score(m) - new_score(m)))
        probe = score({"episodes": 0})
        probe2 = score(dict(mean_speed_mps=2.0, episodes=64, halts=8))
        print(f"    import OK; max |live - standalone| = {worst:.3e}; "
              f"score({{'episodes': 0}}) = {probe} (no speed: 0.0); "
              f"score(2 m/s, 64 eps, 8 halts) = {probe2:.6f} "
              f"(expect {2.0 / (1 + 10 * 8 / 64):.6f})")
    except Exception as e:  # noqa: BLE001 - plain python3 has no genesis deps
        print(f"    live check skipped ({type(e).__name__}: {e})")

    if MISSING:
        uniq = sorted(set(MISSING))
        print(f"\n    warning: fields/tracks missing in {len(MISSING)} places: "
              f"{uniq[:10]}")


if __name__ == "__main__":
    main()
