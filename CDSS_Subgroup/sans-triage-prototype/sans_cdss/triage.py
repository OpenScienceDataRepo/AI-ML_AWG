# Rule-based SANS triage. Tiers = NASA categories (Brunstetter 2023; Gew 2026).
# Actions are my drafts -> need clinician review.
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .parameters import TRIAGE_THRESHOLDS

TIER_NAMES = {0: "No SANS signs", 1: "Earliest indication", 2: "Clinically concerning", 3: "Acute functional impact"}
DRAFT_ACTIONS = {
    0: "Continue routine schedule (FD30, FD90, R-30).",
    1: "Increase surveillance: add interim OCT; review trend at next exam; notify flight surgeon at routine conference.",
    2: "Flight surgeon + ground ophthalmology review (timing TBD by clinicians); consider countermeasures per flight surgeon; "
       "flag for post-flight lumbar puncture (NASA: within 7-14 days of return).",
    3: "Urgent escalation to flight surgeon; functional vision testing; mission-impact assessment.",
}


def thresholds(**overrides):
    thr = {k: v[0] for k, v in TRIAGE_THRESHOLDS.items()}
    bad = set(overrides) - set(thr)
    if bad:
        raise KeyError(f"Unknown threshold(s): {sorted(bad)}")
    return {**thr, **overrides}


@dataclass
class TriageResult:
    tier: int
    tier_name: str
    reasons: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    action: str = ""
    raw_tier: int = 0


def _evaluate_rules(obs, T):
    """Evaluate Tier 1-3 rule buckets and return raw_tier and deduplicated multi-tier reasons."""
    R = {1: [], 2: [], 3: []}
    dtrt, shift = obs["dtrt_obs"], obs["refr_shift_D"]

    # Tier 3 (functional impact)
    if obs["visual_field_loss"]:
        R[3].append("Visual field loss (e.g., enlarged blind spot)")
    if obs["distorted_central_vision"]:
        R[3].append("Distorted central vision")
    if shift >= T("beyond_correction_D"):
        R[3].append(f"Refractive shift {shift:+.2f} D beyond available correction "
                    f"(>= {T('beyond_correction_D'):+.2f} D, ASSUMED limit)")

    # Tier 2 (clinically concerning)
    if dtrt >= T("dtrt_concerning_um"):
        R[2].append(f"dTRT {dtrt:.0f} um >= {T('dtrt_concerning_um')} um")
    if obs["frisen_ge1"]:
        R[2].append("Frisen grade >= 1 on fundus imaging")
    if obs["macular_folds"]:
        R[2].append("Chorioretinal folds near the macula")
    if obs["gf_moderate"]:
        R[2].append("Moderate globe flattening")

    # Tier 1 (earliest indication — deduplicated when stricter Tier 2/3 counterparts fire)
    if T("dtrt_earliest_um") <= dtrt < T("dtrt_concerning_um"):
        R[1].append(f"dTRT {dtrt:.0f} um >= {T('dtrt_earliest_um')} um")
    if obs["folds_present"] and not obs["macular_folds"]:
        R[1].append("Chorioretinal folds present")
    if obs["globe_flattening"] and not obs["gf_moderate"]:
        R[1].append("Globe flattening present")
    if T("hyperopic_shift_D") <= shift < T("beyond_correction_D"):
        R[1].append(f"Hyperopic shift {shift:+.2f} D >= {T('hyperopic_shift_D'):+.2f} D")

    raw_tier = max([t for t in (3, 2, 1) if R[t]], default=0)
    return raw_tier, R


def triage(obs, fd30_dtrt=None, thr=None, min_tier=0, allow_fd30_window_fallback=True):
    """Evaluate a single exam; preserves non-redundant multi-tier clinical reasons and optional tier floor."""
    T = (thr or thresholds()).__getitem__
    raw_tier, R = _evaluate_rules(obs, T)
    tier = max(raw_tier, int(min_tier))

    reasons = R[3] + R[2] + R[1]
    if tier > raw_tier:
        reasons.append(f"Maintained at Tier {tier} from prior escalation (clinical hysteresis)")

    # Flags: warnings only, never change tier (Carter 2026)
    flags = []
    lo, hi = T("fd30_window_days")
    if fd30_dtrt is None and allow_fd30_window_fallback and lo <= obs["flight_day"] <= hi:
        fd30_dtrt = obs["dtrt_obs"]
    if fd30_dtrt is not None and pd.notna(fd30_dtrt) and tier < 2:
        if fd30_dtrt > T("fd30_progression_um"):
            flags.append(f"Progression risk: FD30 dTRT {fd30_dtrt:.0f} um > {T('fd30_progression_um')} um "
                         "(Carter 2026: ~58% reach >= 55 um by FD150)")
        elif fd30_dtrt >= T("dtrt_earliest_um"):
            flags.append(f"Moderate progression risk: FD30 dTRT {fd30_dtrt:.0f} um in 20-{T('fd30_progression_um')} um "
                         "(Carter 2026: ~34% reach >= 55 um by FD150)")
        else:
            flags.append(f"Low progression risk: FD30 dTRT < {T('dtrt_earliest_um')} um (Carter 2026: ~2% reach >= 55 um)")

    if obs.get("reports_blurred_vision") and tier <= 1 and obs["refr_shift_D"] < T("hyperopic_shift_D"):
        flags.append("Astronaut reports blurred vision without significant hyperopic shift: check refraction / other causes")

    return TriageResult(tier, TIER_NAMES[tier], reasons, flags, DRAFT_ACTIONS[tier], raw_tier=raw_tier)


def triage_sessions(sessions, thr=None, enforce_monotonic=True):
    """Triage longitudinal exams with canonical FD30 flag lock-in and confirmation-based hysteresis.

    Confirmation-based hysteresis prevents single-exam OCT noise spikes from permanently locking
    Tier 2+, while maintaining confirmed Tier 2+ escalation (objective structural/fundus/functional
    sign OR >= 2 consecutive Tier 2+ exams) until 2 consecutive exams fall below threshold.
    """
    thr = thr or thresholds()
    T = thr.__getitem__
    out = sessions.sort_values(["astronaut_id", "flight_day"]).copy()
    lo, hi = thr["fd30_window_days"]

    # Identify canonical FD30 exam (closest to day 30 within [lo, hi]) per astronaut
    in_win = out[out.flight_day.between(lo, hi)].copy()
    in_win["_dist30"] = (in_win["flight_day"] - 30).abs()
    fd30_df = (in_win.sort_values(["astronaut_id", "_dist30", "flight_day"])
                     .groupby("astronaut_id", as_index=True)[["flight_day", "dtrt_obs"]]
                     .first())
    fd30_day_map = fd30_df["flight_day"].to_dict()
    fd30_val_map = fd30_df["dtrt_obs"].to_dict()

    res = []
    current_astro = None
    confirmed_tier = 0
    consec_t2plus = 0
    consec_t3 = 0
    consec_below = 0

    for _, row in out.iterrows():
        aid = row["astronaut_id"]
        if aid != current_astro:
            current_astro = aid
            confirmed_tier = 0
            consec_t2plus = 0
            consec_t3 = 0
            consec_below = 0

        raw_tier, _ = _evaluate_rules(row, T)
        has_objective_t2plus = bool(
            row["visual_field_loss"]
            or row["distorted_central_vision"]
            or row["refr_shift_D"] >= T("beyond_correction_D")
            or row["frisen_ge1"]
            or row["macular_folds"]
            or row["gf_moderate"]
        )

        consec_t2plus = consec_t2plus + 1 if raw_tier >= 2 else 0
        consec_t3 = consec_t3 + 1 if raw_tier >= 3 else 0

        if enforce_monotonic:
            if raw_tier >= 3 and consec_t3 >= 2:
                confirmed_tier = 3
            elif raw_tier >= 2 and (has_objective_t2plus or consec_t2plus >= 2):
                confirmed_tier = max(confirmed_tier, 2)

            if confirmed_tier >= 2 and raw_tier < confirmed_tier:
                consec_below += 1
                if consec_below >= 2:
                    confirmed_tier = raw_tier if raw_tier >= 2 else 0
                    consec_below = 0
            else:
                consec_below = 0

            min_t = confirmed_tier if confirmed_tier >= 2 else 0
        else:
            min_t = 0

        canon_day = fd30_day_map.get(aid)
        if canon_day is not None and row["flight_day"] >= canon_day:
            fd30_arg = float(fd30_val_map[aid])
        else:
            fd30_arg = np.nan

        r = triage(
            row,
            None if np.isnan(fd30_arg) else fd30_arg,
            thr,
            min_tier=min_t,
            allow_fd30_window_fallback=False,
        )
        res.append((r.raw_tier, r.tier, r.tier_name, "; ".join(r.reasons), "; ".join(r.flags), fd30_arg))

    cols = ["raw_tier", "tier", "tier_name", "reasons", "flags", "fd30_dtrt"]
    for col in cols:
        if col in out.columns:
            out = out.drop(columns=[col])

    out[cols] = pd.DataFrame(res, columns=cols, index=out.index)
    return out


def explain(obs, fd30_dtrt=None, thr=None, min_tier=None):
    """Generate human-readable triage explanation consistent with triage_sessions()."""
    has_key = lambda k: hasattr(obs, "__contains__") and k in obs
    if min_tier is None and has_key("tier"):
        min_tier = int(obs["tier"])
    allow_fallback = True
    if fd30_dtrt is None and has_key("fd30_dtrt"):
        allow_fallback = False
        if pd.notna(obs["fd30_dtrt"]):
            fd30_dtrt = float(obs["fd30_dtrt"])
    r = triage(
        obs,
        fd30_dtrt,
        thr,
        min_tier=min_tier or 0,
        allow_fd30_window_fallback=allow_fallback,
    )
    return "\n".join([f"Tier {r.tier}: {r.tier_name}"]
                     + [f"  because: {x}" for x in r.reasons]
                     + [f"  flag:    {x}" for x in r.flags]
                     + [f"  draft action: {r.action}"])
