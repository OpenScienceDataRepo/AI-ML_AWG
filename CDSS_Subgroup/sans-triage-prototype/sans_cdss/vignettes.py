"""Blinded case vignettes for clinicians to grade. Answer key kept separate.

Author: Vishnu Avanthsa (contact: see README). OSDR AI/ML AWG, CDSS subgroup.
"""
import pandas as pd


def _text(row, astro):
    """Write a plain-English vignette for one exam (no tier shown).

    Args:
        row (namedtuple): One exam (from DataFrame.itertuples) with the
            columns of triage.triage_sessions.
        astro (pandas.Series): The matching astronaut row.

    Returns:
        str: One paragraph: history, then dTRT, refraction, fundus, OCT,
        ultrasound, symptoms/function and IOP.
    """
    frisen_text = (
        "Frisen grade >= 1 disc edema."
        if row.frisen_ge1
        else "no Frisen-gradable disc edema."
    )
    findings = [
        "Change in peripapillary total retinal thickness (dTRT) from "
        f"preflight: {row.dtrt_obs:+.0f} um.",
        f"Refraction change from preflight: {row.refr_shift_D:+.2f} D "
        "(spherical equivalent).",
        "Fundus: " + frisen_text,
    ]
    if row.macular_folds:
        findings.append(
            "OCT: chorioretinal folds extending toward the macula."
        )
    elif row.folds_present:
        findings.append("OCT: peripapillary chorioretinal folds.")
    else:
        findings.append("OCT: no chorioretinal folds.")
    if row.globe_flattening:
        severity = "moderate" if row.gf_moderate else "mild"
        findings.append(
            f"Ultrasound: {severity} posterior globe flattening."
        )
    else:
        findings.append("Ultrasound: no globe flattening.")
    symptoms = [
        text
        for text, present in (
            ("reports blurred near vision", row.reports_blurred_vision),
            ("reports distorted central vision",
             row.distorted_central_vision),
            ("visual field testing shows an enlarged blind spot",
             row.visual_field_loss),
        )
        if present
    ]
    if symptoms:
        findings.append("Symptoms/function: " + "; ".join(symptoms) + ".")
    else:
        findings.append(
            "Symptoms/function: no complaints; visual field not tested."
        )
    findings.append(f"IOP {row.iop_mmhg:.0f} mmHg.")
    sex_word = "male" if astro.sex == "M" else "female"
    history = (
        "prior spaceflight" if astro.prior_flight
        else "no prior spaceflight"
    )
    head = (
        f"{int(astro.age)}-year-old {sex_word} astronaut ({history}), "
        f"flight day {row.flight_day} of {astro.mission_days}."
    )
    return head + " " + " ".join(findings)


def build_packet(triaged, astronauts, per_tier=10, seed=7):
    """Build the blinded clinician packet and its separate answer key.

    Takes each astronaut's worst exam, samples up to per_tier per tier,
    and shuffles them.

    Args:
        triaged (pandas.DataFrame): Output of triage.triage_sessions.
        astronauts (pandas.DataFrame): Output of make_astronauts.
        per_tier (int): Cases to sample from each tier.
        seed (int): Random seed for sampling and shuffling.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: (packet with case_id,
        vignette and empty clinician_tier / clinician_comment columns;
        answer key with engine_tier and reasons; keep the key private).
    """
    by_id = astronauts.set_index("astronaut_id")
    worst = triaged.loc[triaged.groupby("astronaut_id")["tier"].idxmax()]
    picks = pd.concat([
        group.sample(min(per_tier, len(group)), random_state=seed)
        for _, group in worst.groupby("tier")
    ])
    picks = picks.sample(frac=1, random_state=seed).reset_index(drop=True)
    picks["case_id"] = [f"V{idx + 1:02d}" for idx in range(len(picks))]
    packet = pd.DataFrame(dict(
        case_id=picks.case_id,
        vignette=[
            _text(row, by_id.loc[row.astronaut_id])
            for row in picks.itertuples()
        ],
        clinician_tier="",
        clinician_comment="",
    ))
    key = picks[
        ["case_id", "astronaut_id", "flight_day", "tier", "reasons"]
    ].rename(columns={"tier": "engine_tier"})
    return packet, key
