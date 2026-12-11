"""Settings for the arch-comparison curvature and HPO-transfer analysis.

Data only: paths, campaign roots, descriptor thresholds and output locations.
"""

from pathlib import Path

#: Studies-repo root, resolved from this file (four levels below the root).
REPO_ROOT: Path = Path(__file__).resolve().parents[3]

#: Campaign roots under ``runs/arch_comparison`` that hold finished feature runs.
CAMPAIGNS: tuple[str, ...] = ("feature", "feature_keepdr")

#: Per-campaign holdout protocol: the knob the evaluation kept active.
PROTOCOLS: dict[str, str] = {"feature": "nominal", "feature_keepdr": "keepdr"}

#: Extra per-track record written by the keep-dr rescore pass (feature campaign).
RESCORE_RECORD: str = "eval_record_keepdr.json"

#: Where figures, tables and the printed report land.
OUT_DIR: Path = REPO_ROOT / "runs" / "arch_comparison" / "analysis"

#: Sharp-curve threshold: centreline radius under this many metres is a hairpin.
R_TIGHT_M: float = 1.0

#: Corner threshold: radius under this many metres is a corner worth counting.
R_CORNER_M: float = 2.5

#: Descriptor -> human label, in report order. Every one is per track.
DESCRIPTORS: dict[str, str] = {
    "k_abs_p95": "|k| p95 (1/m)",
    "k_abs_max": "max |k| (1/m)",
    "k_abs_mean": "mean |k| (1/m)",
    "tight_runs": f"hairpin runs (r < {R_TIGHT_M:g} m)",
    "tight_len_frac": "share of length in hairpins",
    "corner_runs": f"corner runs (r < {R_CORNER_M:g} m)",
    "len_m": "centreline length (m)",
    "half_width_m": "mean half width (m)",
}

#: Outcome columns read off the holdout telemetry, in report order.
OUTCOMES: dict[str, str] = {
    "clean": "clean completion",
    "completion": "completion (any halt)",
    "exit_rate": "off-track exit rate",
    "timeout_rate": "timeout rate",
    "speed": "mean speed (m/s)",
    "exits_per_100m": "exits per 100 m",
}

#: Permutation draws for every p-value in the report.
N_DRAWS: int = 20000

#: Bootstrap resamples behind every confidence interval in the report.
BOOT_DRAWS: int = 4000

#: RNG seed for the permutation tests and bootstraps.
SEED: int = 20261210
