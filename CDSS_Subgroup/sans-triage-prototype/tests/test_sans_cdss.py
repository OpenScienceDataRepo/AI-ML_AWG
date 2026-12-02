import pandas as pd
import pytest

from sans_cdss import generator as gen
from sans_cdss import triage as tri
from sans_cdss import evaluate as ev
from sans_cdss import vignettes as vig


def test_single_astronaut_generation_has_no_nans():
    a1 = gen.make_astronauts(n=1, seed=0)
    assert len(a1) == 1
    assert not a1["dtrt_peak_true"].isna().any()
    assert a1["dtrt_peak_true"].iloc[0] >= 0.0


def test_explain_matches_triage_sessions_and_deduplicates_reasons():
    a = gen.make_astronauts(n=60, seed=0)
    s = gen.make_sessions(a, seed=1)
    t = tri.triage_sessions(s)
    for idx in range(min(25, len(t))):
        row = t.iloc[idx]
        text = tri.explain(row)
        assert text.startswith(f"Tier {row['tier']}: {row['tier_name']}")

    obs = dict(
        flight_day=90, dtrt_obs=105.0, refr_shift_D=1.85,
        frisen_ge1=True, folds_present=True, macular_folds=True,
        distorted_central_vision=True, globe_flattening=True, gf_moderate=True,
        visual_field_loss=True, reports_blurred_vision=True, vf_tested=True,
    )
    res = tri.triage(obs)
    assert res.tier == 3
    assert any(">= 55 um" in r for r in res.reasons)
    assert not any(">= 20 um" in r for r in res.reasons)
    assert "Chorioretinal folds near the macula" in res.reasons
    assert "Chorioretinal folds present" not in res.reasons
    assert "Moderate globe flattening" in res.reasons
    assert "Globe flattening present" not in res.reasons


def test_cohen_kappa_edge_cases():
    assert ev.cohen_kappa([1, 1, 1], [1, 1, 1]) == 1.0
    assert ev.cohen_kappa([1, 1], [2, 2]) == 0.0
    with pytest.raises(ValueError):
        ev.cohen_kappa([], [])
    with pytest.raises(ValueError):
        ev.cohen_kappa([0, 99], [0, 1])


def test_vignettes_always_include_visual_field_status():
    a = gen.make_astronauts(n=40, seed=1)
    s = gen.make_sessions(a, seed=2)
    s["reports_blurred_vision"] = True
    s["visual_field_loss"] = False
    s["vf_tested"] = False
    t = tri.triage_sessions(s)
    pkt, _ = vig.build_packet(t, a, per_tier=2, seed=3)
    assert all("visual field not tested" in text for text in pkt["vignette"])
