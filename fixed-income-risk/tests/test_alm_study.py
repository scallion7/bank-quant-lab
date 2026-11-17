"""Study split, snapshot availability and separated financial comparisons."""

import copy
import json
from pathlib import Path

import pytest

from bank_risk.alm_market import TERMS
from bank_risk.alm_study import (
    _aggregate,
    _book,
    _choose_weight,
    _past_market,
    _settings,
    _stress_metrics,
    run_alm_study,
)


def settings():
    return json.loads((Path(__file__).parents[2] / "asset-liability/configs/study.json").read_text())


def market():
    return {"schema_version": 1, "sha256": "fixture-only", "source_metadata": {"synthetic_test_fixture": True},
            "fr007": {"2025-02-13": dict.fromkeys(TERMS, .021),
                      "2025-02-14": dict.fromkeys(TERMS, .020),
                      "2026-02-12": dict.fromkeys(TERMS, .019),
                      "2026-02-13": dict.fromkeys(TERMS, .018)},
            "lpr": {"2025-01-20": {"LPR1Y": .031, "LPR5Y": .036},
                    "2026-01-20": {"LPR1Y": .030, "LPR5Y": .035},
                    "2026-03-20": {"LPR1Y": .090, "LPR5Y": .095}}}


def test_market_snapshot_excludes_future_and_never_uses_latest_fallback():
    raw = market()
    before = copy.deepcopy(raw)
    past = _past_market(raw, "2025-02-14", 10)
    assert list(past["fr007"]) == ["2025-02-13", "2025-02-14"]
    assert list(past["lpr"]) == ["2025-01-20"]
    assert raw == before
    with pytest.raises(ValueError, match="exact observation"):
        _past_market(raw, "2025-02-15", 10)
    with pytest.raises(ValueError, match="two observed"):
        _past_market(raw, "2025-02-13", 10)


def test_recreated_book_uses_only_available_lpr_and_declares_forward_first_fixing():
    cfg = settings()
    snapshot = _past_market(market(), "2025-02-14", 10)
    book, publication = _book(cfg, "2025-02-14", cfg["structures"][0], .1, snapshot)
    assert publication == "2025-01-20"
    assert all(c["start_date"] == "2025-02-14" for c in book["contracts"])
    assert book["contracts"][1]["historical_fixings"] == {"2025-02-14": .031}
    assert book["index_paths"] == {"LPR1Y": [{"date": "2025-02-14", "rate": .031}]}
    assert book["contracts"][0]["notional"] == 6_400_000
    assert book["contracts"][1]["notional"] == pytest.approx(1_600_000)


def test_selection_ignores_evaluation_scores_and_breaks_ties_by_weight():
    def case(split, scores):
        return {"split": split, "methods": [{"eve_weight": w, "development_score": value}
                                             for w, value in zip([0., .5, 1.], scores, strict=True)]}

    cases = [case("development", [2., 1., 1.]), case("evaluation", [-1e12, 1e12, -1e12])]
    selected, evidence = _choose_weight(cases, [1., .5, 0.])
    assert selected == .5
    assert all(row["development_case_count"] == 1 for row in evidence)
    cases[1] = case("evaluation", [0., 0., 0.])
    assert _choose_weight(cases, [0., .5, 1.]) == (selected, evidence)


def test_stress_groups_keep_scales_separate_and_report_losses():
    rows = [{"name": "basel_up", "delta_eve": -3., "delta_nii": 4.},
            {"name": "basel_down", "delta_eve": 3., "delta_nii": -4.},
            {"name": "discount_basis_up", "delta_eve": 12., "delta_nii": -20.},
            {"name": "historical_1_2", "delta_eve": -.03, "delta_nii": .04}]
    result = _stress_metrics(rows)
    assert result["standard"]["eve_rms"] == 3.
    assert result["basis"]["eve_rms"] == 12.
    assert result["historical"]["eve_rms"] == .03
    assert result["standard"]["nii_maximum_loss"] == 4.
    assert result["historical"]["nii_maximum_loss"] == 0
    with pytest.raises(ValueError, match="unclassified"):
        _stress_metrics([{**rows[0], "name": "ambiguous"}])


@pytest.mark.parametrize("edit", ["overlap", "reverse", "duplicate", "unknown_protocol", "no_history"])
def test_invalid_protocol_is_rejected_before_financial_work(edit):
    cfg = settings()
    if edit == "overlap":
        cfg["evaluation_dates"] = [cfg["development_dates"][-1]]
    elif edit == "reverse":
        cfg["development_dates"].reverse()
    elif edit == "duplicate":
        cfg["structures"].append(cfg["structures"][0])
    elif edit == "unknown_protocol":
        cfg["protocol_version"] = "unfrozen"
    else:
        cfg["history_changes"] = 0
    with pytest.raises(ValueError):
        _settings(cfg)


def test_small_real_calculation_has_compact_separate_outputs_and_no_mutation():
    cfg = settings()
    cfg.update(development_dates=["2025-02-14"], evaluation_dates=["2026-02-13"], history_changes=1,
               structures=cfg["structures"][:1], betas=[.1], joint_weights=[0., 1.])
    raw = market()
    before = copy.deepcopy((cfg, raw))
    result = run_alm_study(cfg, raw)
    assert (cfg, raw) == before
    assert result["case_count"] == 2
    assert len(result["aggregate"]) == 2 * 4 * 3
    assert result["selected_joint_eve_weight"] in (0., 1.)
    assert result["cases"][1]["lpr_publication_date"] == "2026-01-20"
    for row in result["cases"]:
        assert "contracts" not in row
        assert "monthly" not in row
        assert max(row["historical_observation_dates"]) == row["as_of"]
        for method in row["methods"]:
            assert method["groups"]["standard"]["count"] == 6
            assert method["groups"]["basis"]["count"] == 2
            assert method["groups"]["historical"]["count"] == 1
            if method["method"] == "none":
                assert method["cost"] == 0
                assert method["development_score"] == pytest.approx(1.)
                assert not any(g["eve_improves_nii_worsens"] for g in method["groups"].values())
    assert _aggregate(result["cases"], result["selected_joint_eve_weight"]) == result["aggregate"]
    json.dumps(result, allow_nan=False)
