# Checks: realism vs literature, tier summaries, noise robustness, threshold what-ifs, kappa.
import numpy as np
import pandas as pd

from .parameters import value as P
from . import triage as tri


def validate_generator(astronauts, sessions):
    # 1) prevalence (exam-level Frisen matched to exam-level literature benchmark)
    mx = sessions.groupby("astronaut_id").agg(
        dtrt=("dtrt_true", "max"), folds=("folds_present", "any"), gf=("globe_flattening", "any"),
        refr=("refr_shift_D", "max"))
    prev = pd.DataFrame([
        ("dTRT >= 20 um (earliest-indication ODE)", (mx.dtrt >= 20).mean(), P("target_prev_ode20"), "Brunstetter 2023"),
        ("dTRT >= 55 um (clinically concerning ODE)", (mx.dtrt >= 55).mean(), P("target_prev_ode55"), "Macias 2020 intro: 16-19%"),
        ("Chorioretinal folds", mx.folds.mean(), P("target_prev_folds"), "Brunstetter 2023; Ferguson 2023: 17%"),
        ("Globe flattening", mx.gf.mean(), P("target_prev_gf"), "Brunstetter 2023"),
        ("Hyperopic shift >= +0.75 D", (mx.refr >= 0.75).mean(), P("target_prev_hyperopic"), "Brunstetter 2023"),
        ("Frisen grade >= 1 (per-exam share)", sessions["frisen_ge1"].mean(), 0.17, "Valencia 2023: 17% of images"),
    ], columns=["finding", "synthetic", "published", "source"])

    # 2) time course (Carter rows NOT tuned -> independent check; FD150 reflects mission_days >= 186)
    piv = sessions.pivot_table(index="astronaut_id", columns="flight_day", values="dtrt_obs")
    x, y = piv.get(30), piv.get(150)
    mean_at = lambda d: sessions.loc[sessions.flight_day == d, "dtrt_obs"].mean()
    if x is not None and y is not None:
        ok = x.notna() & y.notna()
        x_ok, y_ok = x[ok], y[ok]
        n_150 = int(ok.sum())
        corr_30_150 = float(np.corrcoef(x_ok, y_ok)[0, 1]) if n_150 >= 2 else np.nan
        p_lt20 = float((y_ok[x_ok < 20] >= 55).mean()) if (x_ok < 20).any() else np.nan
        p_20_55 = float((y_ok[(x_ok >= 20) & (x_ok < 55)] >= 55).mean()) if ((x_ok >= 20) & (x_ok < 55)).any() else np.nan
        p_29_55 = float((y_ok[(x_ok > 29) & (x_ok < 55)] >= 55).mean()) if ((x_ok > 29) & (x_ok < 55)).any() else np.nan
    else:
        n_150, corr_30_150, p_lt20, p_20_55, p_29_55 = 0, np.nan, np.nan, np.nan, np.nan

    traj = pd.DataFrame([
        ("Mean dTRT, FD10 (um)", mean_at(10), "11.9 (95% CI 6.6-17.3)", "Macias 2020"),
        (f"Mean dTRT, FD150 (um, n={n_150})", mean_at(150), "27.6 (Macias, n=11); 38.2 (Pardon, n=31)", "Macias 2020; Pardon 2022"),
        (f"Correlation dTRT FD30 vs FD150 (n={n_150})", corr_30_150, "0.89 (0.80-0.94)", "Carter 2026"),
        ("P(FD150 >= 55 | FD30 < 20)", p_lt20, "2% (1-15%)", "Carter 2026"),
        ("P(FD150 >= 55 | FD30 20-55)", p_20_55, "34% (19-60%)", "Carter 2026"),
        ("P(FD150 >= 55 | FD30 29-55)", p_29_55, "58% (37-90%)", "Carter 2026"),
    ], columns=["check", "synthetic", "published", "source"])

    # 3) cup volume effect (Pardon 2022)
    a = astronauts.set_index("astronaut_id")
    big = a.cup_volume_mm3 >= 0.3
    cup = pd.DataFrame([
        ("P(peak dTRT > 19.4 | cup >= 0.3 mm3)", (a.dtrt_peak_true[big] > 19.4).mean(), "0% (none of ~31 crew)"),
        ("P(peak dTRT > 19.4 | cup < 0.3 mm3)", (a.dtrt_peak_true[~big] > 19.4).mean(), "most"),
    ], columns=["check", "synthetic", "published (Pardon 2022)"])
    return prev, traj, cup


def tier_summary(triaged):
    final = triaged.groupby("astronaut_id")["tier"].max()
    out = final.value_counts().sort_index().rename("n").to_frame()
    out["share"] = out["n"] / out["n"].sum()
    out.index = [f"{i} - {tri.TIER_NAMES[i]}" for i in out.index]
    return out


def tier_by_day(triaged, days=(10, 30, 60, 90, 120, 150)):
    t = triaged[triaged.flight_day.isin(days)]
    return pd.crosstab(t.flight_day, t.tier, normalize="index").rename(columns=tri.TIER_NAMES)


def _reason_tier(reason_str):
    """Map a normalized reason string back to the triage tier it defines (0 if hysteresis note)."""
    if reason_str.startswith("Maintained at Tier "):
        return 0
    if (reason_str.startswith("Visual field loss")
            or reason_str.startswith("Distorted central vision")
            or reason_str.startswith("Refractive shift ")):
        return 3
    if (reason_str.startswith(f"dTRT # um >= {P('dtrt_concerning_um')} um")
            or reason_str.startswith("Frisen grade >= 1")
            or reason_str.startswith("Chorioretinal folds near the macula")
            or reason_str.startswith("Moderate globe flattening")):
        return 2
    return 1


def criterion_drivers(triaged):
    """Compute tier-defining rule shares across all exams at each astronaut's true peak tier,
    excluding hysteresis carry-forward notes and lower-tier co-occurring signs."""
    tier_col = "raw_tier" if "raw_tier" in triaged.columns else "tier"
    max_tier = triaged.groupby("astronaut_id")[tier_col].transform("max")
    at_worst = triaged[(triaged[tier_col] == max_tier) & (triaged[tier_col] > 0)].copy()
    rows = []
    for tier, grp in at_worst.groupby(tier_col):
        n_astros = grp["astronaut_id"].nunique()
        exploded = grp[["astronaut_id", "reasons"]].assign(reason=grp["reasons"].str.split("; ")).explode("reason")
        exploded = exploded[exploded["reason"] != ""].copy()
        # Normalize only observed values after 'dTRT ' or 'shift ', keeping rule thresholds intact
        exploded["reason"] = (
            exploded["reason"]
            .str.replace(r"(?<=dTRT )[-+]?\d+(\.\d+)? um", "# um", regex=True)
            .str.replace(r"(?<=shift )[-+]?\d+(\.\d+)? D", "# D", regex=True)
        )
        exploded = exploded[exploded["reason"].map(_reason_tier) == tier]
        unique_astro_reasons = exploded.drop_duplicates(["astronaut_id", "reason"])
        counts = unique_astro_reasons["reason"].value_counts()
        rows += [dict(tier=tier, reason=r, share_of_tier=c / n_astros) for r, c in counts.items()]
    return pd.DataFrame(rows, columns=["tier", "reason", "share_of_tier"])


def test_retest(triaged, astronauts, remeasure_fn):
    drop_cols = [c for c in ("raw_tier", "tier", "tier_name", "reasons", "flags", "fd30_dtrt") if c in triaged.columns]
    re = tri.triage_sessions(remeasure_fn(astronauts, triaged.drop(columns=drop_cols)))
    m = triaged[["astronaut_id", "flight_day", "tier"]].merge(
        re[["astronaut_id", "flight_day", "tier"]], on=["astronaut_id", "flight_day"], suffixes=("_a", "_b"))
    return dict(
        exam_level_agreement=(m.tier_a == m.tier_b).mean(),
        exam_level_kappa=cohen_kappa(m.tier_a, m.tier_b, weights="quadratic"),
        crosstab=pd.crosstab(m.tier_a, m.tier_b, rownames=["measurement A"], colnames=["measurement B"]),
    )


def threshold_sensitivity(sessions, earliest=(10, 15, 20, 25, 30), concerning=(45, 50, 55, 60, 65)):
    base = tri.triage_sessions(sessions).groupby("astronaut_id").tier.max()
    rows = []
    for e in earliest:
        for c in concerning:
            thr = tri.thresholds(dtrt_earliest_um=e, dtrt_concerning_um=c)
            final = tri.triage_sessions(sessions, thr=thr).groupby("astronaut_id").tier.max()
            rows.append(dict(earliest_um=e, concerning_um=c, pct_reclassified=100 * (final != base).mean(),
                             pct_tier2plus=100 * (final >= 2).mean()))
    return pd.DataFrame(rows)


def cohen_kappa(a, b, weights=None, categories=(0, 1, 2, 3)):
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if len(a_arr) == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty arrays.")
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    obs = np.zeros((k, k))
    for x, y in zip(a_arr, b_arr):
        if x not in idx or y not in idx:
            raise ValueError(f"Unexpected category value ({x}, {y}); expected one of {categories}")
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((k, k))
    w = (i != j).astype(float) if weights is None else ((i - j) ** 2) / (k - 1) ** 2
    denom = (w * exp).sum()
    if denom == 0:
        return 1.0 if np.array_equal(a_arr, b_arr) else 0.0
    return float(1 - (w * obs).sum() / denom)
