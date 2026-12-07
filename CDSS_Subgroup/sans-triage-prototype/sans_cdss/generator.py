"""Synthetic astronauts -> in-flight exams.

Astronaut table = hidden truth. Exam table = what you'd measure (truth +
noise). One "worst eye" per astronaut. Synthetic only.

Author: Vishnu Avanthsa (contact: see README). OSDR AI/ML AWG, CDSS subgroup.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .parameters import value as param

DENSE_SCHEDULE = (10, 30, 60, 90, 120, 150)  # Macias 2020 exam windows
REFRACTION_NOISE_SD = 0.125  # D, per exam (modelling constant)


def _gamma(mean, std_dev):
    """Build a gamma distribution from a mean and SD.

    Args:
        mean (float): Target mean (must be > 0).
        std_dev (float): Target standard deviation (must be > 0).

    Returns:
        scipy.stats.rv_frozen: Gamma with shape (mean/std_dev)^2
        and scale std_dev^2/mean.
    """
    return stats.gamma(a=(mean / std_dev) ** 2, scale=std_dev**2 / mean)


def make_astronauts(n_astronauts=1000, seed=0):
    """Make synthetic astronauts (hidden true state).

    Args:
        n_astronauts (int): Number of astronauts to generate.
        seed (int): Random seed; the same seed gives the same cohort.

    Returns:
        pandas.DataFrame: One row per astronaut. Columns are described in
        docs/PROFILE_VARIABLES.md (age, sex, mission_days, cup volume,
        risk alleles, true peak dTRT, onset days for each sign, etc.).
    """
    rng = np.random.default_rng(seed)
    n_astro = n_astronauts

    age = np.clip(
        rng.normal(param("age_mean"), param("age_sd"), n_astro), 30, 62
    )
    age = age.round()
    sex = np.where(rng.random(n_astro) < param("p_male"), "M", "F")
    mission_days = rng.normal(
        param("mission_days_mean"), param("mission_days_sd"), n_astro
    )
    mission_days = np.clip(mission_days, 120, 365).round().astype(int)
    prior_flight = rng.random(n_astro) < param("p_prior_flight")

    # risk factors -> z-scores
    cup_dist = _gamma(param("cup_volume_mean"), param("cup_volume_sd"))
    cup_volume = np.clip(cup_dist.rvs(size=n_astro, random_state=rng), 0, 0.85)
    cup_cdf = np.clip(cup_dist.cdf(cup_volume), 1e-6, 1 - 1e-6)
    z_cup = stats.norm.ppf(cup_cdf)
    risk_alleles = rng.binomial(
        2, param("p_mtrr66_risk_allele"), n_astro
    ) + rng.binomial(2, param("p_shmt1_1420_risk_allele"), n_astro)
    z_gen = (risk_alleles - risk_alleles.mean()) / risk_alleles.std()

    # hidden ODE susceptibility = cup + genes + noise (variance kept at 1)
    rho_cup, rho_gen = param("rho_cup_ode"), param("rho_genetic_ode")
    residual_sd = np.sqrt(1 - rho_cup**2 - rho_gen**2)
    z_ode = (
        rho_cup * z_cup
        + rho_gen * z_gen
        + residual_sd * rng.standard_normal(n_astro)
    )

    # plateau dTRT (um) and how fast it gets there
    dtrt_peak = param("dtrt_shift") + np.exp(
        param("dtrt_lognorm_mu") + param("dtrt_lognorm_sigma") * z_ode
    )
    tau = param("dtrt_tau_days") * np.exp(
        rng.normal(0, param("dtrt_tau_logsd"), n_astro)
    )
    has_ode = dtrt_peak >= 20

    # folds (more likely with ODE)
    p_folds = np.where(
        has_ode, param("p_folds_if_ode"), param("p_folds_if_no_ode")
    )
    folds = rng.random(n_astro) < p_folds
    folds_onset = np.where(folds, rng.uniform(30, 150, n_astro), np.inf)
    macular = folds & (rng.random(n_astro) < param("p_macular_given_folds"))
    macular_onset = np.where(
        macular, folds_onset + rng.uniform(0, 60, n_astro), np.inf
    )
    distortion = macular & (
        rng.random(n_astro) < param("p_distortion_given_macular")
    )

    # globe flattening (more likely with ODE)
    p_gf = np.where(has_ode, param("p_gf_if_ode"), param("p_gf_if_no_ode"))
    has_gf = rng.random(n_astro) < p_gf
    gf_onset = np.where(has_gf, rng.uniform(30, 120, n_astro), np.inf)
    gf_moderate = has_gf & (rng.random(n_astro) < param("p_gf_moderate"))

    # final hyperopic shift (D), bigger with GF
    refr_final = rng.normal(
        param("refr_shift_base_mean"), param("refr_shift_base_sd"), n_astro
    )
    gf_extra = rng.normal(
        param("refr_shift_gf_mean"), param("refr_shift_gf_sd"), n_astro
    )
    refr_final += np.where(has_gf, gf_extra, 0)

    # fixed per-person dice so findings don't flicker between exams
    u_frisen, u_vf, u_symptom, u_report = (
        rng.random(n_astro) for _ in range(4)
    )

    # context only
    iop_pre = np.clip(
        rng.normal(param("iop_pre_mean"), param("iop_pre_sd"), n_astro), 8, 30
    )
    choroid_pre = np.clip(
        rng.normal(
            param("choroid_pre_mean"), param("choroid_pre_sd"), n_astro
        ),
        100,
        450,
    )

    return pd.DataFrame(
        dict(
            astronaut_id=[f"SYN-{idx:04d}" for idx in range(n_astro)],
            age=age,
            sex=sex,
            mission_days=mission_days,
            prior_flight=prior_flight,
            cup_volume_mm3=cup_volume.round(3),
            risk_alleles=risk_alleles,
            dtrt_peak_true=dtrt_peak,
            tau_days=tau,
            folds=folds,
            folds_onset=folds_onset,
            macular_folds=macular,
            macular_onset=macular_onset,
            distortion=distortion,
            globe_flattening=has_gf,
            gf_onset=gf_onset,
            gf_moderate=gf_moderate,
            refr_shift_final=refr_final,
            u_frisen=u_frisen,
            u_vf=u_vf,
            u_symptom=u_symptom,
            u_report=u_report,
            iop_pre=iop_pre,
            choroid_pre=choroid_pre,
        )
    )


def true_dtrt(astro, day):
    """True dTRT on a flight day: exponential rise to the plateau.

    Args:
        astro (pandas.Series | dict): One astronaut row from
            make_astronauts (needs dtrt_peak_true and tau_days).
        day (float | numpy.ndarray): Flight day(s).

    Returns:
        float | numpy.ndarray: True dTRT in um,
        peak * (1 - exp(-day / tau)).
    """
    return astro["dtrt_peak_true"] * (1 - np.exp(-day / astro["tau_days"]))


def session_days(mission_days, schedule="dense"):
    """List the exam days for one mission.

    Args:
        mission_days (int): Mission length in days.
        schedule (str): "dense" = FD10, 30, 60, 90, 120, 150 + R-30;
            "routine" = FD30, FD90 + R-30.

    Returns:
        list[int]: Flight days of each exam. Scheduled days within 5 days
        of R-30 are dropped; R-30 is always last.
    """
    return_minus_30 = mission_days - 30
    base_days = (30, 90) if schedule == "routine" else DENSE_SCHEDULE
    kept = [day for day in base_days if day < return_minus_30 - 5]
    return kept + [return_minus_30]


def _observe(astro, day, rng):
    """Simulate one exam: true values plus measurement noise.

    Args:
        astro (pandas.Series): One astronaut row from make_astronauts.
        day (int): Flight day of the exam.
        rng (numpy.random.Generator): Source of measurement noise.

    Returns:
        dict: One exam row (see docs/PROFILE_VARIABLES.md, "Exam" table).
    """
    dtrt_now = true_dtrt(astro, day)
    if dtrt_now >= 55:
        p_frisen = param("p_frisen_given_dtrt55")
    elif dtrt_now >= 20:
        p_frisen = param("p_frisen_given_dtrt20")
    else:
        p_frisen = param("p_frisen_given_low")
    refr_now = astro["refr_shift_final"] * min(1.0, day / 90)  # ~90 d build
    p_symptom = (
        param("p_symptom_if_shift")
        if refr_now >= 0.5
        else param("p_symptom_base")
    )
    has_symptom = astro["u_symptom"] < p_symptom
    has_vf_loss = dtrt_now >= 100 and astro["u_vf"] < param(
        "p_vf_loss_if_dtrt100"
    )
    choroid_rise = param("choroid_delta_mean") * (1 - np.exp(-day / 30))
    return dict(
        astronaut_id=astro["astronaut_id"],
        flight_day=int(day),
        dtrt_true=round(dtrt_now, 1),
        # OCT noise
        dtrt_obs=round(dtrt_now + rng.normal(0, param("oct_noise_sd_um")), 1),
        frisen_ge1=bool(astro["u_frisen"] < p_frisen),
        folds_present=bool(day >= astro["folds_onset"]),
        macular_folds=bool(day >= astro["macular_onset"]),
        distorted_central_vision=bool(
            astro["distortion"] and day >= astro["macular_onset"]
        ),
        globe_flattening=bool(day >= astro["gf_onset"]),
        gf_moderate=bool(astro["gf_moderate"] and day >= astro["gf_onset"]),
        # refraction noise
        refr_shift_D=round(refr_now + rng.normal(0, REFRACTION_NOISE_SD), 2),
        visual_field_loss=bool(has_vf_loss),
        reports_blurred_vision=bool(
            has_symptom and astro["u_report"] < param("p_report")
        ),
        iop_mmhg=round(
            astro["iop_pre"]
            + param("iop_inflight_delta")
            + rng.normal(0, 1.0),
            1,
        ),
        choroid_um=round(
            astro["choroid_pre"] + choroid_rise + rng.normal(0, 8), 1
        ),
    )


def make_sessions(astronauts, schedule="dense", seed=1):
    """Simulate every exam for every astronaut.

    Args:
        astronauts (pandas.DataFrame): Output of make_astronauts.
        schedule (str): "dense" or "routine" (see session_days).
        seed (int): Random seed for measurement noise.

    Returns:
        pandas.DataFrame: One row per exam (astronaut_id, flight_day,
        true and measured dTRT, findings, refraction, context).
    """
    rng = np.random.default_rng(seed)
    exams = [
        _observe(astro, day, rng)
        for _, astro in astronauts.iterrows()
        for day in session_days(astro["mission_days"], schedule)
    ]
    return pd.DataFrame(exams)


def remeasure(astronauts, sessions, seed=99):
    """Re-draw OCT and refraction noise for the same eyes (test-retest).

    Categorical findings (folds, Frisen, globe flattening) are kept as is.

    Args:
        astronauts (pandas.DataFrame): Output of make_astronauts.
        sessions (pandas.DataFrame): Output of make_sessions.
        seed (int): Random seed for the new noise.

    Returns:
        pandas.DataFrame: Copy of sessions with new dtrt_obs and
        refr_shift_D.
    """
    rng = np.random.default_rng(seed)
    by_id = astronauts.set_index("astronaut_id")
    out = sessions.copy()
    oct_noise = rng.normal(0, param("oct_noise_sd_um"), len(out))
    out["dtrt_obs"] = (out["dtrt_true"] + oct_noise).round(1)
    out["refr_shift_D"] = [
        round(
            by_id.loc[astro_id, "refr_shift_final"] * min(1.0, day / 90)
            + rng.normal(0, REFRACTION_NOISE_SD),
            2,
        )
        for astro_id, day in zip(out["astronaut_id"], out["flight_day"])
    ]
    return out
