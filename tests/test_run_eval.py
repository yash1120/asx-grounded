from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import asx_grounded.eval.run_eval as run_mod
from asx_grounded.config import Settings
from asx_grounded.eval.judge import JudgeError
from asx_grounded.eval.pricing import cost_usd
from asx_grounded.eval.run_eval import _percentile, app, partial_path, run_eval
from asx_grounded.models import Citation, JudgeVerdict, QueryResponse
from asx_grounded.pipeline import PipelineResult

QUESTIONS: list[dict[str, Any]] = [
    {"qid": "a1", "category": "answerable", "requires_codes": ["CBA"]},
    {"qid": "a2", "category": "answerable", "requires_codes": ["NAB"]},
    {"qid": "a3", "category": "answerable", "requires_codes": ["CBA"], "corpus_dependent": True},
    {"qid": "u1", "category": "unanswerable", "expected_refusal": True},
]


CHUNK = {"chunk_id": "A:0", "text": "t", "asx_code": "CBA", "released_at": None}
HEALTHY = {"vector_search_failed": False, "filter_failed": False, "fabricated_citations": []}


class Harness:
    """Drives run_eval with a scripted pipeline and judge; no models, no network."""

    def __init__(self, tmp_path: Path) -> None:
        self.testset = tmp_path / "testset.jsonl"
        self.corpus = tmp_path / "corpus.jsonl"
        self.out = tmp_path / "out" / "scoreboard.json"
        self.settings = Settings(
            anthropic_api_key="test", generator_model="claude-sonnet-4-6", judge_model="claude-opus-4-7"
        )
        self.refuse = {"a2", "a3", "u1"}
        self.uncited: set[str] = set()
        self.debug: dict[str, dict[str, Any]] = {}  # per-question overrides of HEALTHY
        self.uncited_claims: dict[str, list[str]] = {}
        self.pipeline_errors: set[str] = set()
        self.judge_errors: set[str] = set()
        self.write_testset(QUESTIONS)
        self.corpus.write_text(json.dumps(CHUNK) + "\n", encoding="utf-8")

    def write_testset(self, questions: list[dict[str, Any]]) -> None:
        self.testset.write_text("\n".join(json.dumps(q | {"question": q["qid"]}) for q in questions), encoding="utf-8")

    def answer(self, question: str, *_: Any) -> PipelineResult:
        if question in self.pipeline_errors:
            raise ConnectionError("qdrant down")
        refused = question in self.refuse
        cites = [] if refused or question in self.uncited else [Citation(chunk_id="A:0", ann_id="A", asx_page_url="")]
        resp = QueryResponse(
            query=question,
            answer="x",
            refused=refused,
            citations=cites,
            latency_ms=100,
            uncited_claims=self.uncited_claims.get(question, []),
            retrieval_debug=HEALTHY | self.debug.get(question, {}),
        )
        return PipelineResult(response=resp, sources=[], input_tokens=1_000_000, output_tokens=0)

    def judge(self, q: Any, resp: QueryResponse, _: Any) -> JudgeVerdict:
        if q.qid in self.judge_errors:
            raise JudgeError("unparseable", 1_000_000, 0)
        return JudgeVerdict(
            qid=q.qid,
            factually_correct=True,
            citation_accuracy=0.5,
            citation_recall=0.25,
            refusal_correct=q.refusal_ok(resp.refused),
            format_compliant=True,
            hallucination=not resp.refused,
            reasoning="r",
            input_tokens=1_000_000,
        )

    def run(self, **kw: Any) -> dict[str, Any]:
        return run_eval(self.testset, self.corpus, self.out, **kw)

    def cli(self, *extra: str) -> Any:
        args = ["--testset", str(self.testset), "--bm25", str(self.corpus), "--out", str(self.out), *extra]
        return CliRunner().invoke(app, args)


@pytest.fixture
def h(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    harness = Harness(tmp_path)
    monkeypatch.setattr(run_mod, "get_settings", lambda: harness.settings)
    monkeypatch.setattr(run_mod, "HybridRetriever", lambda *_, **__: None)
    monkeypatch.setattr(run_mod, "QdrantClient", lambda **_: None)
    monkeypatch.setattr(run_mod, "check_vector_index", lambda *_: None)
    monkeypatch.setattr(run_mod, "CrossEncoderReranker", lambda: None)
    monkeypatch.setattr(run_mod, "answer_question", harness.answer)
    monkeypatch.setattr(run_mod, "judge", harness.judge)
    return harness


def test_complete_run_publishes_with_documented_metrics(h: Harness) -> None:
    board = h.run()
    s = board["summary"]
    assert (s["n_questions"], s["n_failed"], s["n_answered"]) == (4, 0, 1)
    # Citations are averaged over the one answered question; refusals no longer add 1.0s.
    assert (s["citation_accuracy"], s["citation_recall"]) == (0.5, 0.25)
    assert s["refusal_on_unanswerable"] == 1.0
    assert s["false_refusal_rate"] == 0.5  # a1 answered, a2 refused; a3 is corpus-dependent
    assert s["refusal_calibration"] == 0.667
    assert (s["hallucination_rate"], s["hallucination_rate_answered"]) == (0.25, 1.0)
    # 1M input tokens each: $3 serving, $5 judge.
    assert (s["cost_usd_per_query"], s["cost_usd_serving_total"]) == (3.0, 12.0)
    assert (s["cost_usd_judge_total"], s["cost_usd_total"]) == (20.0, 32.0)

    c = board["coverage"]
    assert (c["uncovered_qids"], c["false_refusal_rate_covered"]) == (["a2"], 0.0)
    assert (c["n_corpus_dependent"], c["n_corpus_dependent_refused"]) == (1, 1)

    meta = board["meta"]
    assert meta["partial"] is False
    assert len(meta["testset_sha256"]) == len(meta["corpus_sha256"]) == 64
    assert json.loads(h.out.read_text()) == board
    assert not partial_path(h.out).exists()


def test_rates_are_null_when_nothing_was_measured(h: Harness) -> None:
    h.write_testset([QUESTIONS[3]])
    s = h.run()["summary"]
    assert s["false_refusal_rate"] is None
    assert s["citation_accuracy"] is None
    assert s["hallucination_rate_answered"] is None


def test_gold_citations_override_the_judge(h: Harness) -> None:
    h.write_testset([QUESTIONS[0] | {"expected_citations": ["A:0", "B:1", "C:2", "D:3", "E:4"]}])
    board = h.run()
    assert board["summary"]["citation_recall"] == 0.2
    assert board["summary"]["citation_recall_n_gold"] == 1


def test_uncited_answer_scores_zero(h: Harness) -> None:
    h.uncited = {"a1"}
    assert h.run()["summary"]["citation_accuracy"] == 0.0


def test_failures_are_recorded_and_do_not_replace_the_published_board(h: Harness) -> None:
    h.out.parent.mkdir()
    h.out.write_text("published")
    h.pipeline_errors, h.judge_errors = {"a1"}, {"u1"}
    result = h.cli()
    assert result.exit_code == 1
    assert h.out.read_text() == "published"
    board = json.loads(partial_path(h.out).read_text())
    assert board["meta"]["partial"] is True
    assert board["failures"] == [
        {"qid": "a1", "category": "answerable", "error": "ConnectionError: qdrant down"},
        {"qid": "u1", "category": "unanswerable", "error": "JudgeError: unparseable"},
    ]
    assert (board["summary"]["n_questions"], board["summary"]["n_failed"]) == (2, 2)
    # u1 was served and its failed judging was billed: both stay in the totals.
    assert (board["summary"]["cost_usd_serving_total"], board["summary"]["cost_usd_judge_total"]) == (9.0, 15.0)


def test_tolerated_failures_still_publish(h: Harness) -> None:
    h.judge_errors = {"u1"}
    assert h.cli("--max-failure-rate", "0.25").exit_code == 0
    assert json.loads(h.out.read_text())["summary"]["n_failed"] == 1


def test_all_failed_exits_nonzero_even_at_full_tolerance(h: Harness) -> None:
    h.pipeline_errors = {"a1", "a2", "a3", "u1"}
    assert h.cli("--max-failure-rate", "1").exit_code == 1
    assert not h.out.exists()


def test_results_survive_an_interrupt(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(question: str, *_: Any) -> PipelineResult:
        if question == "a2":
            raise KeyboardInterrupt
        return h.answer(question)

    monkeypatch.setattr(run_mod, "answer_question", interrupted)
    with pytest.raises(KeyboardInterrupt):
        h.run()
    board = json.loads(partial_path(h.out).read_text())
    assert [v["qid"] for v in board["verdicts"]] == ["a1"]
    assert board["meta"]["partial"] is True


@pytest.mark.parametrize("args", [["--limit", "1"], ["--category", "answerable"], ["--qid", "a1"]])
def test_filtered_run_never_publishes(h: Harness, args: list[str]) -> None:
    assert h.cli(*args).exit_code == 0
    assert not h.out.exists()
    assert json.loads(partial_path(h.out).read_text())["meta"]["partial"] is True


@pytest.mark.parametrize("content", [None, ""])
def test_absent_or_empty_corpus_is_fatal(h: Harness, content: str | None) -> None:
    h.corpus.unlink()
    if content is not None:
        h.corpus.write_text(content)
    result = h.cli()
    assert result.exit_code == 2
    assert not h.out.exists()


def test_missing_api_key_and_empty_selection_are_fatal(h: Harness) -> None:
    assert h.cli("--qid", "nope").exit_code == 2
    h.settings = Settings(anthropic_api_key="")
    assert h.cli().exit_code == 2


def test_unknown_model_has_null_cost(h: Harness) -> None:
    assert cost_usd("claude-opus-4-7", 1_000_000, 1_000_000) == 30.0
    h.settings.generator_model = "some-new-model"
    s = h.run()["summary"]
    assert s["cost_usd_per_query"] is s["cost_usd_total"] is None
    assert s["cost_usd_judge_total"] == 20.0


def test_percentile_stays_within_the_data() -> None:
    assert _percentile([], 50) is None
    assert _percentile([7], 95) == 7
    assert _percentile([100, 200], 50) == 150
    assert _percentile([100, 200], 95) == pytest.approx(195)


@pytest.mark.parametrize("flag", ["vector_search_failed", "filter_failed"])
@pytest.mark.parametrize("value", [True, None])
def test_degraded_or_unreported_retrieval_is_a_failure(h: Harness, flag: str, value: bool | None) -> None:
    h.debug = {"a1": {flag: value}}
    assert h.cli().exit_code == 1
    assert not h.out.exists()
    board = json.loads(partial_path(h.out).read_text())
    assert board["failures"][0]["error"] == f"DegradedError: {flag}={value}"
    assert board["summary"]["cost_usd_serving_total"] == 12.0  # it was still paid for


def test_citation_flaw_rates(h: Harness) -> None:
    # a1 was served with both flaws, u1 only after a discarded attempt that made up an id, a2 was
    # withheld for having only made-up citations, and a3 refused outright so it never wrote an answer.
    h.refuse = {"a2", "a3"}
    h.uncited_claims = {"a1": ["Claim."]}
    h.debug = {
        "a1": {"fabricated_citations": ["Z:9"]},
        "a2": {"fabricated_citations": ["Z:8"], "downgraded_to_refusal": True},
        "u1": {"discarded_fabricated_citations": ["Z:7"], "generation_attempts": 2},
    }
    board = h.run()
    assert board["summary"]["fabricated_citation_rate"] == 0.667
    assert board["summary"]["fabricated_citation_rate_any_attempt"] == 1.0
    assert board["summary"]["uncited_claim_rate"] == 0.5
    row = board["verdicts"][0]
    assert (row["fabricated_citations"], row["uncited_claims"], row["truncated"]) == (["Z:9"], ["Claim."], False)
