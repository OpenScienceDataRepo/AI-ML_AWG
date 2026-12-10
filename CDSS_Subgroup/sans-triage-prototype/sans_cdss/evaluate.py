"""Checks: realism vs literature, tier summaries, noise robustness,
threshold what-ifs, Cohen's kappa.

Author: Vishnu Avanthsa (contact: see README). OSDR AI/ML AWG, CDSS subgroup.
"""
import numpy as np
import pandas as pd

from . import triage as tri
from .parameters import value as param


def validate_generator(astronauts, sessions):
    """Compare the synthetic cohort to the literature.

    Args:
        astronauts (pandas.DataFrame): Output of make_astronauts.
        sessions (pandas.DataFrame): Output of make_sessions.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]:
        (prevalence table, time-course table, cup-volume table). Each row
        has the synthetic value next to the published one and its source.
        Prevalences and the Carter 2026 29-55 um progression row were
        tuned (calibration checks); the other progression rows, FD10/FD150
        means and the FD30-FD150 correlation were not (independent
        checks).
    """
    # 1) prevalence (tuned -> confirms calibration only)
    worst = sessions.groupby("astronaut_id").agg(
        dtrt=("dtrt_true", "max"),
        folds=("folds_present", "any"),
        gf=("globe_flattening", "any"),
        refr=("refr_shift_D", "max"),
        frisen=("frisen_ge1", "any"),
    )
    prev = pd.DataFrame(
        [
            ("dTRT >= 20 um (earliest-indication ODE)",
             (worst.dtrt >= 20).mean(), param("target_prev_ode20"),
             "Brunstetter 2023"),
            ("dTRT >= 55 um (clinically concerning ODE)",
             (worst.dtrt >= 55).mean(), param("target_prev_ode55"),
             "Macias 2020 intro: 16-19%"),
            ("Chorioretinal folds", worst.folds.mean(),
             param("target_prev_folds"),
             "Brunstetter 2023; Ferguson 2023: 17%"),
            ("Globe flattening", worst.gf.mean(), param("target_prev_gf"),
             "Brunstetter 2023"),
            ("Hyperopic shift >= +0.75 D", (worst.refr >= 0.75).mean(),
             param("target_prev_hyperopic"), "Brunstetter 2023"),
            ("Frisen grade >= 1", worst.frisen.mean(), 0.17,
             "Valencia 2023: 17% of images"),
        ],
        columns=["finding", "synthetic", "published", "source"],
    )

    # 2) time course: only the 29-55 um progression row was tuned (v0.3);
    # other rows, means and correlation -> independent checks
    by_day = sessions.pivot_table(
        index="astronaut_id", columns="flight_day", values="dtrt_obs"
    )
    fd30, fd150 = by_day.get(30), by_day.get(150)
    both = fd30.notna() & fd150.notna()
    fd30, fd150 = fd30[both], fd150[both]

    def mean_at(day):
        return sessions.loc[sessions.flight_day == day, "dtrt_obs"].mean()

    def progressed(mask):
        return (fd150[mask] >= 55).mean()

    traj = pd.DataFrame(
        [
            ("Mean dTRT, FD10 (um)", mean_at(10),
             "11.9 (95% CI 6.6-17.3)", "Macias 2020"),
            ("Mean dTRT, FD150 (um)", mean_at(150),
             "27.6 (Macias, n=11); 38.2 (Pardon, n=31)",
             "Macias 2020; Pardon 2022"),
            ("Correlation dTRT FD30 vs FD150",
             np.corrcoef(fd30, fd150)[0, 1], "0.89 (0.80-0.94)",
             "Carter 2026"),
            ("P(FD150 >= 55 | FD30 < 20)", progressed(fd30 < 20),
             "2% (1-15%)", "Carter 2026"),
            ("P(FD150 >= 55 | FD30 20-55)",
             progressed((fd30 >= 20) & (fd30 < 55)), "34% (19-60%)",
             "Carter 2026"),
            ("P(FD150 >= 55 | FD30 29-55)",
             progressed((fd30 > 29) & (fd30 < 55)), "58% (37-90%)",
             "Carter 2026"),
        ],
        columns=["check", "synthetic", "published", "source"],
    )

    # 3) cup volume effect (Pardon 2022)
    by_id = astronauts.set_index("astronaut_id")
    big_cup = by_id.cup_volume_mm3 >= 0.3
    cup = pd.DataFrame(
        [
            ("P(peak dTRT > 19.4 | cup >= 0.3 mm3)",
             (by_id.dtrt_peak_true[big_cup] > 19.4).mean(),
             "0% (none of ~31 crew)"),
            ("P(peak dTRT > 19.4 | cup < 0.3 mm3)",
             (by_id.dtrt_peak_true[~big_cup] > 19.4).mean(), "most"),
        ],
        columns=["check", "synthetic", "published (Pardon 2022)"],
    )
    return prev, traj, cup


def tier_summary(triaged):
    """Count and share of astronauts by their worst (highest) tier.

    Args:
        triaged (pandas.DataFrame): Output of triage.triage_sessions.

    Returns:
        pandas.DataFrame: Index "tier - name", columns n and share.
    """
    final = triaged.groupby("astronaut_id")["tier"].max()
    out = final.value_counts().sort_index().rename("n").to_frame()
    out["share"] = out["n"] / out["n"].sum()
    out.index = [f"{level} - {tri.TIER_NAMES[level]}" for level in out.index]
    return out


def tier_by_day(triaged, days=(10, 30, 60, 90, 120, 150)):
    """Share of exams in each tier, by flight day.

    Args:
        triaged (pandas.DataFrame): Output of triage.triage_sessions.
        days (tuple[int]): Flight days to include.

    Returns:
        pandas.DataFrame: Rows = flight day, columns = tier names,
        values = share of that day's exams (rows sum to 1).
    """
    subset = triaged[triaged.flight_day.isin(days)]
    return pd.crosstab(
        subset.flight_day, subset.tier, normalize="index"
    ).rename(columns=tri.TIER_NAMES)


def criterion_drivers(triaged):
    """Share of each tier explained by each rule, at each worst exam.

    Args:
        triaged (pandas.DataFrame): Output of triage.triage_sessions.

    Returns:
        pandas.DataFrame: Columns tier, reason (numbers replaced by #),
        share_of_tier. Shares within a tier can sum to more than 1
        because several rules can fire on one exam.
    """
    worst = triaged.loc[triaged.groupby("astronaut_id")["tier"].idxmax()]
    rows = []
    for tier, group in worst[worst.tier > 0].groupby("tier"):
        reasons = group["reasons"].str.split("; ").explode()
        reasons = reasons.str.replace(
            r"[-+]?\d+(\.\d+)? (um|D)", r"# \2", regex=True
        )
        for reason, count in reasons.value_counts().items():
            rows.append(dict(tier=tier, reason=reason,
                             share_of_tier=count / len(group)))
    return pd.DataFrame(rows)


def test_retest(triaged, astronauts, remeasure_fn):
    """Re-measure every exam with fresh noise and re-triage.

    Args:
        triaged (pandas.DataFrame): Output of triage.triage_sessions.
        astronauts (pandas.DataFrame): Output of make_astronauts.
        remeasure_fn (callable): generator.remeasure, or any function
            (astronauts, sessions) -> sessions with new noise.

    Returns:
        dict: exam_level_agreement (float), exam_level_kappa (float,
        quadratic-weighted) and crosstab (pandas.DataFrame, A vs B).
    """
    triage_cols = ["tier", "tier_name", "reasons", "flags"]
    retest = tri.triage_sessions(
        remeasure_fn(astronauts, triaged.drop(columns=triage_cols))
    )
    keys = ["astronaut_id", "flight_day", "tier"]
    paired = triaged[keys].merge(
        retest[keys], on=["astronaut_id", "flight_day"],
        suffixes=("_a", "_b"),
    )
    return dict(
        exam_level_agreement=(paired.tier_a == paired.tier_b).mean(),
        exam_level_kappa=cohen_kappa(
            paired.tier_a, paired.tier_b, weights="quadratic"
        ),
        crosstab=pd.crosstab(
            paired.tier_a, paired.tier_b,
            rownames=["measurement A"], colnames=["measurement B"],
        ),
    )


def threshold_sensitivity(sessions, earliest=(10, 15, 20, 25, 30),
                          concerning=(45, 50, 55, 60, 65)):
    """Re-run triage across dTRT cut-offs.

    Args:
        sessions (pandas.DataFrame): Output of make_sessions.
        earliest (tuple[int]): Tier 1 dTRT cut-offs to try (um).
        concerning (tuple[int]): Tier 2 dTRT cut-offs to try (um).

    Returns:
        pandas.DataFrame: One row per pair, with pct_reclassified (worst
        tier differs from the 20/55 baseline) and pct_tier2plus.
    """
    baseline = tri.triage_sessions(sessions).groupby("astronaut_id").tier
    baseline = baseline.max()
    rows = []
    for early_um in earliest:
        for concern_um in concerning:
            cutoffs = tri.thresholds(
                dtrt_earliest_um=early_um, dtrt_concerning_um=concern_um
            )
            final = tri.triage_sessions(sessions, thr=cutoffs)
            final = final.groupby("astronaut_id").tier.max()
            rows.append(dict(
                earliest_um=early_um,
                concerning_um=concern_um,
                pct_reclassified=100 * (final != baseline).mean(),
                pct_tier2plus=100 * (final >= 2).mean(),
            ))
    return pd.DataFrame(rows)


def cohen_kappa(rater_a, rater_b, weights=None, categories=(0, 1, 2, 3)):
    """Cohen's kappa between two raters.

    Args:
        rater_a, rater_b (array-like): Tiers from each rater, same order.
        weights (str | None): None = unweighted; "quadratic" for ordered
            tiers (bigger disagreements count more).
        categories (tuple[int]): All possible tiers.

    Returns:
        float: Kappa (1 = perfect agreement, 0 = chance level).
    """
    n_cat = len(categories)
    index_of = {cat: idx for idx, cat in enumerate(categories)}
    observed = np.zeros((n_cat, n_cat))
    for tier_a, tier_b in zip(np.asarray(rater_a), np.asarray(rater_b)):
        observed[index_of[tier_a], index_of[tier_b]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(1), observed.sum(0))
    row_idx, col_idx = np.indices((n_cat, n_cat))
    if weights is None:
        weight = (row_idx != col_idx).astype(float)
    else:
        weight = ((row_idx - col_idx) ** 2) / (n_cat - 1) ** 2
    return 1 - (weight * observed).sum() / (weight * expected).sum()
