# Rule-based SANS triage. Tiers = NASA categories (Brunstetter 2023; Gew 2026).
# Actions are my drafts -> need clinician review.
from dataclasses import dataclass, field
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
    # copy of the cut-offs, e.g. thresholds(dtrt_concerning_um=45); defaults never change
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


def triage(obs, fd30_dtrt=None, thr=None):
    # check every rule, record why it fired; final tier = highest tier with a reason
    T = (thr or thresholds()).__getitem__
    R = {1: [], 2: [], 3: []}
    dtrt, shift = obs["dtrt_obs"], obs["refr_shift_D"]

    # tier 3
    if obs["visual_field_loss"]:
        R[3].append("Visual field loss (e.g., enlarged blind spot)")
    if obs["distorted_central_vision"]:
        R[3].append("Distorted central vision")
    if shift >= T("beyond_correction_D"):
        R[3].append(f"Refractive shift {shift:+.2f} D beyond available correction "
                    f"(>= {T('beyond_correction_D'):+.2f} D, ASSUMED limit)")
    # tier 2
    if dtrt >= T("dtrt_concerning_um"):
        R[2].append(f"dTRT {dtrt:.0f} um >= {T('dtrt_concerning_um')} um")
    if obs["frisen_ge1"]:
        R[2].append("Frisen grade >= 1 on fundus imaging")
    if obs["macular_folds"]:
        R[2].append("Chorioretinal folds near the macula")
    if obs["gf_moderate"]:
        R[2].append("Moderate globe flattening")
    # tier 1 (deduplicated against stricter Tier 2/3 counterparts)
    if T("dtrt_earliest_um") <= dtrt < T("dtrt_concerning_um"):
        R[1].append(f"dTRT {dtrt:.0f} um >= {T('dtrt_earliest_um')} um")
    if obs["folds_present"] and not obs["macular_folds"]:
        R[1].append("Chorioretinal folds present")
    if obs["globe_flattening"] and not obs["gf_moderate"]:
        R[1].append("Globe flattening present")
    if T("hyperopic_shift_D") <= shift < T("beyond_correction_D"):
        R[1].append(f"Hyperopic shift {shift:+.2f} D >= {T('hyperopic_shift_D'):+.2f} D")

    tier = max([t for t in (3, 2, 1) if R[t]], default=0)
    reasons = R[3] + R[2] + R[1]

    # flags: warnings only, never change tier (Carter 2026)
    flags = []
    lo, hi = T("fd30_window_days")
    if fd30_dtrt is None and lo <= obs["flight_day"] <= hi:
        fd30_dtrt = dtrt
    if fd30_dtrt is not None and tier < 2:
        if fd30_dtrt > T("fd30_progression_um"):
            flags.append(f"Progression risk: FD30 dTRT {fd30_dtrt:.0f} um > {T('fd30_progression_um')} um "
                         "(Carter 2026: ~58% reach >= 55 um by FD150)")
        elif fd30_dtrt >= T("dtrt_earliest_um"):
            flags.append(f"Moderate progression risk: FD30 dTRT {fd30_dtrt:.0f} um in 20-{T('fd30_progression_um')} um "
                         "(Carter 2026: ~34% reach >= 55 um by FD150)")
        else:
            flags.append(f"Low progression risk: FD30 dTRT < {T('dtrt_earliest_um')} um (Carter 2026: ~2% reach >= 55 um)")

    if dtrt >= T("dtrt_concerning_um") and obs.get("vf_tested") is False:
        flags.append("Visual field testing not yet performed despite concerning dTRT: schedule perimetry")

    if obs.get("reports_blurred_vision") and tier <= 1 and shift < T("hyperopic_shift_D"):
        flags.append("Astronaut reports blurred vision without significant hyperopic shift: check refraction / other causes")

    return TriageResult(tier, TIER_NAMES[tier], reasons, flags, DRAFT_ACTIONS[tier])


def triage_sessions(sessions, thr=None):
    # triage every exam; carries each astronaut's canonical FD30 dTRT forward for the flag
    import pandas as pd
    thr = thr or thresholds()
    out = sessions.sort_values(["astronaut_id", "flight_day"]).copy()
    lo, hi = thr["fd30_window_days"]
    in_win = out[out.flight_day.between(lo, hi)].copy()
    in_win["_dist30"] = (in_win["flight_day"] - 30).abs()
    fd30_rows = in_win.sort_values(["astronaut_id", "_dist30", "flight_day"]).groupby("astronaut_id").first()
    fd30_val = fd30_rows["dtrt_obs"].to_dict()
    fd30_day = fd30_rows["flight_day"].to_dict()
    res = []
    for _, row in out.iterrows():
        aid = row["astronaut_id"]
        c_day = fd30_day.get(aid)
        ref_dtrt = fd30_val.get(aid) if (c_day is not None and row["flight_day"] >= c_day) else None
        r = triage(row, ref_dtrt, thr)
        res.append((r.tier, r.tier_name, "; ".join(r.reasons), "; ".join(r.flags)))
    out[["tier", "tier_name", "reasons", "flags"]] = pd.DataFrame(res, index=out.index)
    return out


def explain(obs, fd30_dtrt=None, thr=None):
    r = triage(obs, fd30_dtrt, thr)
    return "\n".join([f"Tier {r.tier}: {r.tier_name}"]
                     + [f"  because: {x}" for x in r.reasons]
                     + [f"  flag:    {x}" for x in r.flags]
                     + [f"  draft action: {r.action}"])
