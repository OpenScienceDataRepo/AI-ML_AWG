"""Rule-based SANS triage.

Tiers = NASA SANS categories (Brunstetter 2023; Gew 2026).
Draft actions need clinician review. Not clinical guidance.

Author: Vishnu Avanthsa (contact: see README). OSDR AI/ML AWG, CDSS subgroup.
"""
from dataclasses import dataclass, field

import pandas as pd

from .parameters import TRIAGE_THRESHOLDS

TIER_NAMES = {
    0: "No SANS signs",
    1: "Earliest indication",
    2: "Clinically concerning",
    3: "Acute functional impact",
}

DRAFT_ACTIONS = {
    0: "Continue routine schedule (FD30, FD90, R-30).",
    1: "Increase surveillance: add interim OCT; review trend at next exam; "
    "notify flight surgeon at routine conference.",
    2: "Flight surgeon + ground ophthalmology review (timing TBD by "
    "clinicians); consider countermeasures per flight surgeon; flag for "
    "post-flight lumbar puncture (NASA: within 7-14 days of return).",
    3: "Urgent escalation to flight surgeon; functional vision testing; "
    "mission-impact assessment.",
}


def thresholds(**overrides):
    """Return the triage cut-offs, optionally with some values changed.

    The published defaults in parameters.TRIAGE_THRESHOLDS are never
    modified; a new dict is returned.

    Args:
        **overrides: Cut-off name and new value, e.g.
            thresholds(dtrt_concerning_um=45).

    Returns:
        dict: Cut-off name -> value.

    Raises:
        KeyError: If an override name is not a known cut-off.
    """
    cutoffs = {name: entry[0] for name, entry in TRIAGE_THRESHOLDS.items()}
    unknown = set(overrides) - set(cutoffs)
    if unknown:
        raise KeyError(f"Unknown threshold(s): {sorted(unknown)}")
    return {**cutoffs, **overrides}


@dataclass
class TriageResult:
    """Triage outcome for one exam.

    Attributes:
        tier (int): 0-3, the highest tier with at least one rule fired.
        tier_name (str): Label from TIER_NAMES.
        reasons (list[str]): Rules that fired at the final tier only.
        flags (list[str]): Warnings that never change the tier (FD30
            progression risk, blurred vision without signs).
        action (str): Draft action for the tier (DRAFT_ACTIONS); needs
            clinician review.
    """

    tier: int
    tier_name: str
    reasons: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    action: str = ""


def triage(obs, fd30_dtrt=None, thr=None):
    """Triage one exam: check every rule, record why it fired.

    Args:
        obs (pandas.Series | dict): One exam row from
            generator.make_sessions. Needs dtrt_obs, refr_shift_D,
            flight_day, frisen_ge1, folds_present, macular_folds,
            globe_flattening, gf_moderate, visual_field_loss,
            distorted_central_vision; reports_blurred_vision is optional.
        fd30_dtrt (float | None): Measured dTRT (um) at the FD30 exam, for
            the progression flag on later exams. If None and this exam is
            in the FD30 window, this exam's dTRT is used.
        thr (dict | None): Cut-offs from thresholds(); None = published
            defaults.

    Returns:
        TriageResult: Final tier = highest tier with at least one reason.
    """
    cutoff = thr or thresholds()
    reasons = {1: [], 2: [], 3: []}
    dtrt = obs["dtrt_obs"]
    shift = obs["refr_shift_D"]

    # tier 3
    if obs["visual_field_loss"]:
        reasons[3].append("Visual field loss (e.g., enlarged blind spot)")
    if obs["distorted_central_vision"]:
        reasons[3].append("Distorted central vision")
    if shift >= cutoff["beyond_correction_D"]:
        reasons[3].append(
            f"Refractive shift {shift:+.2f} D beyond available correction "
            f"(>= {cutoff['beyond_correction_D']:+.2f} D, ASSUMED limit)"
        )
    # tier 2
    if dtrt >= cutoff["dtrt_concerning_um"]:
        reasons[2].append(
            f"dTRT {dtrt:.0f} um >= {cutoff['dtrt_concerning_um']} um"
        )
    if obs["frisen_ge1"]:
        reasons[2].append("Frisen grade >= 1 on fundus imaging")
    if obs["macular_folds"]:
        reasons[2].append("Chorioretinal folds near the macula")
    if obs["gf_moderate"]:
        reasons[2].append("Moderate globe flattening")
    # tier 1
    if dtrt >= cutoff["dtrt_earliest_um"]:
        reasons[1].append(
            f"dTRT {dtrt:.0f} um >= {cutoff['dtrt_earliest_um']} um"
        )
    if obs["folds_present"]:
        reasons[1].append("Chorioretinal folds present")
    if obs["globe_flattening"]:
        reasons[1].append("Globe flattening present")
    if shift >= cutoff["hyperopic_shift_D"]:
        reasons[1].append(
            f"Hyperopic shift {shift:+.2f} D >= "
            f"{cutoff['hyperopic_shift_D']:+.2f} D"
        )

    tier = max([level for level in (3, 2, 1) if reasons[level]], default=0)

    # flags: warnings only, never change tier (Carter 2026)
    flags = []
    window_start, window_end = cutoff["fd30_window_days"]
    in_fd30_window = window_start <= obs["flight_day"] <= window_end
    if fd30_dtrt is None and in_fd30_window:
        fd30_dtrt = dtrt
    if fd30_dtrt is not None and tier < 2:
        if fd30_dtrt > cutoff["fd30_progression_um"]:
            flags.append(
                f"Progression risk: FD30 dTRT {fd30_dtrt:.0f} um > "
                f"{cutoff['fd30_progression_um']} um "
                "(Carter 2026: ~58% reach >= 55 um by FD150)"
            )
        elif fd30_dtrt < cutoff["dtrt_earliest_um"]:
            flags.append(
                f"Low progression risk: FD30 dTRT < "
                f"{cutoff['dtrt_earliest_um']} um "
                "(Carter 2026: ~2% reach >= 55 um)"
            )
    if obs.get("reports_blurred_vision") and tier == 0:
        flags.append(
            "Astronaut reports blurred vision without objective SANS "
            "signs: check refraction / other causes"
        )

    return TriageResult(
        tier,
        TIER_NAMES[tier],
        reasons.get(tier, []),
        flags,
        DRAFT_ACTIONS[tier],
    )


def triage_sessions(sessions, thr=None):
    """Triage every exam, carrying each astronaut's FD30 dTRT forward.

    Args:
        sessions (pandas.DataFrame): Output of generator.make_sessions.
        thr (dict | None): Cut-offs from thresholds(); None = defaults.

    Returns:
        pandas.DataFrame: sessions sorted by astronaut and day, plus
        columns tier, tier_name, reasons ("; "-joined) and flags.
    """
    thr = thr or thresholds()
    out = sessions.sort_values(["astronaut_id", "flight_day"]).copy()
    window_start, window_end = thr["fd30_window_days"]
    in_window = out[out.flight_day.between(window_start, window_end)]
    fd30_by_astro = in_window.groupby("astronaut_id")["dtrt_obs"].first()
    results = []
    for _, row in out.iterrows():
        if row["flight_day"] > window_end:
            fd30_dtrt = fd30_by_astro.get(row["astronaut_id"])
        else:
            fd30_dtrt = None
        result = triage(row, fd30_dtrt, thr)
        results.append(
            (
                result.tier,
                result.tier_name,
                "; ".join(result.reasons),
                "; ".join(result.flags),
            )
        )
    out[["tier", "tier_name", "reasons", "flags"]] = pd.DataFrame(
        results, index=out.index
    )
    return out


def explain(obs, fd30_dtrt=None, thr=None):
    """Readable printout of one exam's tier, reasons, flags, draft action.

    Args:
        obs, fd30_dtrt, thr: Same as triage().

    Returns:
        str: Multi-line explanation, e.g. "Tier 2: Clinically concerning"
        followed by "because:" and "flag:" lines.
    """
    result = triage(obs, fd30_dtrt, thr)
    lines = [f"Tier {result.tier}: {result.tier_name}"]
    lines += [f"  because: {reason}" for reason in result.reasons]
    lines += [f"  flag:    {flag}" for flag in result.flags]
    lines += [f"  draft action: {result.action}"]
    return "\n".join(lines)
