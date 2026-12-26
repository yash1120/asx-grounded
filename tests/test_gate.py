from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from asx_grounded.eval.gate import app, check


def _board(*, meta: dict[str, Any] | None = None, **summary: Any) -> dict[str, Any]:
    # Synthetic values for exercising the gate; not eval results.
    return {
        "summary": {
            "n_questions": 80,
            "n_failed": 0,
            "hallucination_rate": 0.1,
            "false_refusal_rate": 0.1,
            "fabricated_citation_rate": 0.1,
            "uncited_claim_rate": 0.1,
        }
        | summary,
        "meta": {"partial": False, "testset_sha256": "t", "corpus_sha256": "c", "judge_model": "j"} | (meta or {}),
    }


def test_passes_at_the_threshold_and_on_improvement() -> None:
    assert check(_board(), _board()) == []
    assert check(_board(hallucination_rate=0.12, false_refusal_rate=0.15), _board()) == []
    assert check(_board(hallucination_rate=0.0, false_refusal_rate=0.0), _board()) == []


@pytest.mark.parametrize(
    ("new", "message"),
    [
        (_board(hallucination_rate=0.121), "hallucination_rate regressed"),
        (_board(hallucination_rate=0.0, false_refusal_rate=1.0), "false_refusal_rate regressed"),
        (_board(false_refusal_rate=None), "false_refusal_rate is missing"),
        (_board(fabricated_citation_rate=0.16), "fabricated_citation_rate regressed"),
        (_board(uncited_claim_rate=0.16), "uncited_claim_rate regressed"),
        (_board(uncited_claim_rate=None), "uncited_claim_rate is missing"),
        (_board(n_failed=5), "too many failed"),
        (_board(n_questions=0), "no graded questions"),
        ({"status": "no_results"}, "no graded questions"),
        (_board(meta={"partial": True}), "complete run"),
        (_board(meta={"testset_sha256": "other"}), "test set differs"),
        (_board(meta={"corpus_sha256": "other"}), "corpus differs"),
        (_board(meta={"judge_model": "other"}), "judge model differs"),
    ],
)
def test_blocks(new: dict[str, Any], message: str) -> None:
    assert any(message in p for p in check(new, _board()))


def test_unusable_baseline_blocks() -> None:
    assert any("baseline is not" in p for p in check(_board(), _board(meta={"partial": True})))


def test_cli_exit_codes(tmp_path: Path) -> None:
    new, base = tmp_path / "new.json", tmp_path / "base.json"
    args = ["--scoreboard", str(new), "--baseline", str(base)]
    assert CliRunner().invoke(app, args).exit_code == 2  # no scoreboard
    new.write_text(json.dumps(_board()))
    missing = CliRunner().invoke(app, args)
    assert missing.exit_code == 2
    assert "no baseline" in missing.output
    base.write_text(json.dumps(_board()))
    assert CliRunner().invoke(app, args).exit_code == 0
    new.write_text(json.dumps(_board(hallucination_rate=0.5)))
    assert CliRunner().invoke(app, args).exit_code == 1
