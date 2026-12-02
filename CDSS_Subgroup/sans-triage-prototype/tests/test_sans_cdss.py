import pandas as pd
import pytest

from sans_cdss import evaluate as ev
from sans_cdss import generator as gen
from sans_cdss import parameters as prm
from sans_cdss import triage as tri
from sans_cdss import vignettes as vig


def test_provenance_completeness():
    df = prm.provenance_table()
    assert len(df) == 66
    assert df["kind"].value_counts().to_dict() == {"assumption": 35, "reported": 20, "derived": 11}
    for key in df["parameter"]:
        assert prm.value(key) is not None


def test_single_astronaut_and_empty_sessions():
    astro = gen.make_astronauts(n=1, seed=42)
    assert not astro["dtrt_peak_true"].isna().any()
    assert astro["dtrt_peak_true"].iloc[0] >= prm.value("dtrt_floor_um")

    empty_astro = gen.make_astronauts(n=0, seed=0)
    empty_sess = gen.make_sessions(empty_astro)
    assert list(empty_sess.columns) == gen.SESSION_COLUMNS
    empty_triaged = tri.triage_sessions(empty_sess)
    assert len(empty_triaged) == 0


def test_explain_parity_across_all_rows():
    astro = gen.make_astronauts(n=60, seed=0)
    sess = gen.make_sessions(astro, seed=1)
    triaged = tri.triage_sessions(sess)

    for _, row in triaged.iterrows():
        text = tri.explain(row)
        expected_header = f"Tier {row['tier']}: {row['tier_name']}"
        assert text.splitlines()[0] == expected_header
        if row["reasons"]:
            for r in row["reasons"].split("; "):
                assert f"  because: {r}" in text
        if row["flags"]:
            for fl in row["flags"].split("; "):
                assert f"  flag:    {fl}" in text


def test_deduplicated_reasons_and_confirmation_hysteresis():
    base = dict(
        astronaut_id="SYN-TEST",
        dtrt_obs=62.0,
        refr_shift_D=1.80,
        frisen_ge1=False,
        folds_present=True,
        macular_folds=True,
        distorted_central_vision=False,
        globe_flattening=True,
        gf_moderate=True,
        visual_field_loss=False,
        reports_blurred_vision=True,
    )
    res = tri.triage({**base, "flight_day": 30})
    joined = "; ".join(res.reasons)
    assert ">= 55 um" in joined and ">= 20 um" not in joined
    assert "near the macula" in joined and "Chorioretinal folds present" not in joined
    assert "Moderate globe flattening" in joined and "Globe flattening present" not in joined
    assert "beyond available correction" in joined and "Hyperopic shift" not in joined

    # Single unconfirmed OCT spike (>55 um without structural/fundus signs) must not lock Tier 2 permanently
    spike_sessions = pd.DataFrame([
        {**base, "flight_day": 30, "dtrt_obs": 58.0, "refr_shift_D": 0.1, "folds_present": False,
         "macular_folds": False, "globe_flattening": False, "gf_moderate": False},
        {**base, "flight_day": 60, "dtrt_obs": 35.0, "refr_shift_D": 0.1, "folds_present": False,
         "macular_folds": False, "globe_flattening": False, "gf_moderate": False},
        {**base, "flight_day": 90, "dtrt_obs": 32.0, "refr_shift_D": 0.1, "folds_present": False,
         "macular_folds": False, "globe_flattening": False, "gf_moderate": False},
    ])
    out = tri.triage_sessions(spike_sessions)
    assert list(out["tier"]) == [2, 1, 1]


def test_drivers_kappa_and_vignettes():
    astro = gen.make_astronauts(n=120, seed=0)
    sess = gen.make_sessions(astro, seed=1)
    triaged = tri.triage_sessions(sess)

    drivers = ev.criterion_drivers(triaged)
    assert not drivers["reason"].str.startswith("Maintained at Tier ").any()
    t2_reasons = set(drivers.loc[drivers["tier"] == 2, "reason"])
    assert not any(">= 20 um" in r for r in t2_reasons)

    assert ev.cohen_kappa([1, 1], [1, 1]) == 1.0
    with pytest.raises(ValueError):
        ev.cohen_kappa([], [])

    pkt, _ = vig.build_packet(triaged, astro, per_tier=3, seed=7)
    for text in pkt["vignette"]:
        assert ("enlarged blind spot" in text) or ("visual field normal / not tested" in text)
