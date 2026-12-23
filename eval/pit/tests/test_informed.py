import json

import pytest

from eval.pit.realmodel.informed.control import HERE, N_FRAMES, PROMPTS, score


def battery(adaptive):
    rows = []
    for arm, stated in PROMPTS:
        first = 92 - (stated if arm == "C" and adaptive else 0)
        for t in range(N_FRAMES):
            rows.append(dict(arm=arm, stated=stated, tick=t, margin=1 if t >= first else -1))
    return rows


def test_misinformation_swaps_only_the_prompt():
    result = score(battery(True))
    assert result["advance_ticks"] == {"B": 0, "C": 18}
    for cell in result["cells"]:
        if cell["arm"] in ("C", "D"):
            assert cell["commit"] == 93 - cell["stated"]
            assert cell["cleared"] == (cell["arm"] == "C")
    assert score(battery(False))["advance_ticks"]["C"] == 0


def test_missing_commit_is_a_failure_not_a_tick():
    rows = battery(False)
    for r in rows:
        r["margin"] = 0
    result = score(rows)
    assert all(c["commit"] is None and not c["cleared"] for c in result["cells"])
    assert result["advance_ticks"]["C"] is None
    with pytest.raises(ValueError):
        score(rows[1:])
    with pytest.raises(ValueError):
        score(rows + rows[:1])


def test_recorded_control():
    rows = [json.loads(s) for s in (HERE / "responses.jsonl").read_text().splitlines()]
    result = score(rows)
    assert result == json.loads((HERE / "summary.json").read_text())
    assert len(result["cells"]) == 8
    for d in (0, 18):
        c = next(x for x in result["cells"] if x["arm"] == "C" and x["actual"] == d)
        swapped = next(x for x in result["cells"] if x["arm"] == "D" and x["actual"] != d)
        assert c["commit"] == swapped["commit"]
        assert not (c["cleared"] and swapped["cleared"])
