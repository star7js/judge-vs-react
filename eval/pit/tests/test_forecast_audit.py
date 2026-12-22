"""Check the published comparison against all 504 recorded decisions."""
from statistics import mean

import pytest

from eval.pit.realmodel import audit, paper_tables
from eval.pit.realmodel.windows import PIT_IN, PIT_HIT


def test_geometry_and_cue():
    assert PIT_IN(91) and PIT_IN(106) and not PIT_IN(107)
    assert PIT_HIT(91, 16) and not PIT_HIT(91, 17)
    results = audit.run()
    assert [r["nominal_misses"] for r in results.values()] == [4, 5, 7, 6, 0, 0, 0]
    assert [r["rescued"] for r in results.values()] == [5, 22, 1, 0, 0, 0, 0]
    assert results["GPT-6.2 Sol, pit, clear"]["frame_counts"] == {
        "total": 6768, "label_disagreements": 72, "cue_disagreements": 0,
    }


def test_scores_and_uncertainty():
    results = audit.run()
    assert sum(len(r["cells"]) for r in results.values()) == 84
    for key, score in zip(("edge", "mode", "mean", "full", "shared"),
                          (.178571, .083333, .071429, .058201, .063492)):
        assert mean(r["scores"][key]["mae"] for r in results.values()) == pytest.approx(score, abs=1e-6)
    assert sum(r["conditional95"][0] <= r["observed"] <= r["conditional95"][1]
               for r in results.values()) == 4
    assert audit.predictive_interval([0, 1, .5]) == [1, 2]
    assert audit.shared_threshold([{"jump": x, "n": 3} for x in (2, 1, 3, 3)]) == pytest.approx(
        {1: 1/3, 3: 2/3})


def test_published_tables_and_manifest_are_current():
    for path, text in paper_tables.render().items():
        assert path.read_text() == text, "Refresh with python -m eval.pit.realmodel.paper_tables"
        if path.suffix == ".tex":
            assert f"\\input{{tables/{path.name}}}" in (paper_tables.PAPER / "judge-vs-react.tex").read_text()


def test_transfer_scoring():
    from eval.pit.realmodel.transfer import PIT_DELAYS, SCENES, score

    estimates = [dict(scene=s, probabilities={str(d): .5 for d in PIT_DELAYS},
                      baseline={str(d): 1 for d in PIT_DELAYS}) for s in SCENES]
    rows = [dict(scene=s, delay=d, seed=i, cleared=i % 2)
            for s in SCENES for d in PIT_DELAYS for i in range(1, 7)]
    assert score(estimates, rows)["pooled"] == {"probabilities": 0, "baseline": .5}
    with pytest.raises(ValueError):
        score(estimates, rows[:-1])


def test_readme_matches_comparison():
    results = audit.run()
    readme = (paper_tables.PAPER.parent / "README.md").read_text()
    for key in ("edge", "mode", "mean", "full", "shared"):
        mae = mean(r["scores"][key]["mae"] for r in results.values())
        brier = mean(r["scores"][key]["brier"] for r in results.values())
        assert f"| {100*mae:.1f} pp | {brier:.3f} |" in readme
    clear, fog = list(results.values())[:2]
    for label, result in (("Clear", clear), ("Fog", fog)):
        n, rescued = result["observed"], result["rescued"]
        assert f"| {label} | {result['early'][1]} | {n-rescued} | {rescued} | {n} |" in readme
    for filename in ("judge-vs-react.tex", "judge-vs-react.md"):
        text = (paper_tables.PAPER / filename).read_text()
        assert "5.8 percentage points, compared with 8.3" in text
        assert "41 of 72 episodes in clear" in text
