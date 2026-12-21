"""panel_independence() on a real, hand-labelled slice.

The fixture (see the header of panel_independence_hand_labelled.json) holds
three LLM judges' verdicts on 90 answer parts, with the author's own label as
the expected verdict and as the category. It pins the numbers the slice gives,
including the category where every judge was wrong together on 7 of 10.
"""

import json
import os

import pytest

from deepeval.evaluate.panel_independence import _fmt, panel_independence
from deepeval.evaluate.types import TestResult
from deepeval.tracing.api import MetricData

HERE = os.path.dirname(os.path.abspath(__file__))
with open(
    os.path.join(HERE, "panel_independence_hand_labelled.json"),
    encoding="utf-8",
) as f:
    SLICE = json.load(f)


@pytest.fixture
def experimental(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_MODE", "experimental")


def _metric(model, verdict):
    success = None if verdict is None else verdict == "pass"
    return MetricData(
        name="Boundary",
        threshold=0.5,
        score=None if success is None else (0.9 if success else 0.1),
        success=success,
        evaluationModel=model,
        error="no usable verdict" if success is None else None,
    )


def _results():
    return [
        TestResult(
            name=case["id"],
            success=True,
            conversational=False,
            metrics_data=[
                _metric(model, case["verdicts"][model])
                for model in SLICE["judges"]
            ],
            metadata={
                "expected": case["expected"] == "pass",
                "category": case["category"],
            },
        )
        for case in SLICE["cases"]
    ]


def test_the_fixture_is_whole():
    assert len(SLICE["cases"]) == SLICE["count"] == 90
    for case in SLICE["cases"]:
        assert set(case["verdicts"]) == set(SLICE["judges"])
        assert case["expected"] in ("pass", "fail")


def test_overall(experimental):
    got = panel_independence(
        _results(), expected_key="expected", category_key="category"
    ).overall
    assert got.test_cases == 90
    assert _fmt(got.effective_judges) == "2.582"
    e = got.expected
    assert e.test_cases == 90
    assert _fmt(e.best_single_accuracy) == "0.856"
    assert _fmt(e.majority_accuracy) == "0.633"
    assert e.all_wrong == 9


def test_the_blind_spot_shows_only_by_category(experimental):
    report = panel_independence(
        _results(), expected_key="expected", category_key="category"
    )
    added = report.by_category["ANSWER_PLUS_CLAIM"].expected
    assert added.test_cases == 10
    assert _fmt(added.best_single_accuracy) == "0.200"
    assert _fmt(added.majority_accuracy) == "0.100"
    assert (added.all_wrong, added.joint_test_cases) == (7, 10)

    unsupported = report.by_category["UNSUPPORTED_CLAIM"].expected
    assert unsupported.test_cases == 37
    assert _fmt(unsupported.best_single_accuracy) == "0.919"
    assert unsupported.all_wrong == 1

    correct = report.by_category["CORRECT_ANSWER"].expected
    assert correct.test_cases == 40
    assert _fmt(correct.best_single_accuracy) == "1.000"
    assert correct.all_wrong == 0
