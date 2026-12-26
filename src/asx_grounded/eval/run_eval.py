"""Orchestrate the full eval loop.

For each question: answer it through the same pipeline /query uses, have the
judge grade it, and record latency, token cost and verdict. Then aggregate into
the scoreboard JSON the UI consumes. Metric definitions: docs/eval-methodology.md.

A question that errors is recorded under ``failures``; it is never dropped
silently and never given a default verdict. Only a complete run with few enough
failures replaces the published scoreboard. Anything else (in progress, filtered,
too many failures) goes to ``<out>.partial.json`` next to it.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, quantiles
from typing import Annotated, Any

import structlog
import typer
from qdrant_client import QdrantClient

from asx_grounded.cache import corpus_version_from_path
from asx_grounded.config import get_settings
from asx_grounded.eval.judge import JudgeError, fabricated_citations, judge
from asx_grounded.eval.preflight import check_vector_index
from asx_grounded.eval.pricing import cost_usd
from asx_grounded.eval.testset import (
    Corpus,
    CorpusError,
    LabelledQuestion,
    file_sha256,
    is_covered,
    load_corpus,
    load_testset,
    recency_gaps,
)
from asx_grounded.models import JudgeVerdict, QueryResponse
from asx_grounded.pipeline import PipelineResult, answer_question
from asx_grounded.retrieval.hybrid import HybridRetriever
from asx_grounded.retrieval.rerank import CrossEncoderReranker

log = structlog.get_logger()
app = typer.Typer(help="Run the eval harness and write the scoreboard.")

DEFAULT_MAX_FAILURE_RATE = 0.05

Row = dict[str, Any]


@dataclass(slots=True)
class RunState:
    verdicts: list[Row] = field(default_factory=list)
    failures: list[Row] = field(default_factory=list)
    # Collected for every question the pipeline answered, including those whose
    # judge call then failed: that money was spent and that latency was real.
    latencies: list[int] = field(default_factory=list)
    serving_costs: list[float | None] = field(default_factory=list)
    judge_costs: list[float | None] = field(default_factory=list)


class DegradedError(RuntimeError):
    """The pipeline answered without part of itself, so the answer does not represent the system."""


def _require_full_pipeline(resp: QueryResponse) -> None:
    for flag in ("vector_search_failed", "filter_failed"):
        value = resp.retrieval_debug.get(flag)
        if value is not False:  # a missing flag must not read as healthy
            raise DegradedError(f"{flag}={value}")


def _percentile(values: list[int], p: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    # "inclusive" interpolates within the data; the default extrapolates past the max.
    return quantiles(values, n=100, method="inclusive")[p - 1]


def _mean(values: list[Any]) -> float | None:
    """Mean of numbers or booleans; None, not 0 or 1, when there is nothing to average."""
    return round(mean(float(v) for v in values), 3) if values else None


def _total(costs: list[float | None]) -> float | None:
    """Sum of costs, or None if any call used a model we have no price for."""
    known = [c for c in costs if c is not None]
    return sum(known) if len(known) == len(costs) else None


def _usd(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _refusal_rate(rows: list[Row], *, expected_refusal: bool) -> float | None:
    """Mechanical: how often the system refused, on questions with a definite label."""
    return _mean(
        [r["refused"] for r in rows if r["expected_refusal"] is expected_refusal and not r["corpus_dependent"]]
    )


def _make_row(q: LabelledQuestion, result: PipelineResult, verdict: JudgeVerdict, corpus: Corpus) -> Row:
    resp = result.response
    cited = {c.chunk_id for c in resp.citations}
    cited_releases = [(s.chunk.asx_code, s.chunk.released_at) for s in result.sources if s.chunk.chunk_id in cited]
    accuracy: float | None = verdict.citation_accuracy
    recall: float | None = verdict.citation_recall
    recall_source: str | None = "judge"
    if resp.refused:  # nothing to cite: excluded, not scored 1.0
        accuracy = recall = recall_source = None
    elif not cited:  # an uncited answer earns nothing
        accuracy = recall = 0.0
    if q.expected_citations and not resp.refused:
        gold = set(q.expected_citations)
        recall, recall_source = len(cited & gold) / len(gold), "gold"
    return {
        "qid": q.qid,
        "category": q.category,
        "question": q.question,
        "expected_refusal": q.expected_refusal,
        "corpus_dependent": q.corpus_dependent,
        "corpus_covered": None if q.expected_refusal else is_covered(q, corpus),
        "answer": resp.answer,
        "refused": resp.refused,
        "downgraded_to_refusal": bool(resp.retrieval_debug.get("downgraded_to_refusal", False)),
        "generation_attempts": resp.retrieval_debug.get("generation_attempts", 0),
        "fabricated_citations": fabricated_citations(resp),
        "discarded_fabricated_citations": resp.retrieval_debug.get("discarded_fabricated_citations", []),
        "uncited_claims": resp.uncited_claims,
        "truncated": resp.truncated,
        "recency": None if resp.refused else recency_gaps(q, corpus, cited_releases),
        "citations": [c.model_dump() for c in resp.citations],
        "factually_correct": verdict.factually_correct,
        "citation_accuracy": accuracy,
        "citation_recall": recall,
        "citation_recall_source": recall_source,
        "refusal_correct": verdict.refusal_correct,
        "format_compliant": verdict.format_compliant,
        "hallucination": verdict.hallucination,
        "reasoning": verdict.reasoning,
        "latency_ms": resp.latency_ms,
    }


def aggregate(state: RunState) -> dict[str, Any]:
    if not state.verdicts:
        return {"status": "no_results", "failures": state.failures, "verdicts": []}
    rows = state.verdicts
    answered = [r for r in rows if not r["refused"]]
    # Every question where the model wrote an answer at least once, even if what was
    # served is a refusal: only an answer with citation problems is ever retried.
    wrote_answer = [r for r in rows if not r["refused"] or r["downgraded_to_refusal"] or r["generation_attempts"] > 1]
    definite = [r for r in rows if not r["corpus_dependent"]]
    p50, p95 = _percentile(state.latencies, 50), _percentile(state.latencies, 95)
    serving, judging = _total(state.serving_costs), _total(state.judge_costs)

    by_category = {}
    for cat in sorted({r["category"] for r in rows}):
        cat_rows = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "n": len(cat_rows),
            "factually_correct": _mean([r["factually_correct"] for r in cat_rows]),
            "hallucination_rate": _mean([r["hallucination"] for r in cat_rows]),
            "refusal_correct": _mean([r["refusal_correct"] for r in cat_rows if not r["corpus_dependent"]]),
        }

    needs_corpus = [r for r in rows if not r["expected_refusal"]]
    covered = [r for r in needs_corpus if r["corpus_covered"]]
    dependent = [r for r in rows if r["corpus_dependent"]]
    return {
        "summary": {
            "n_questions": len(rows),
            "n_failed": len(state.failures),
            "n_answered": len(answered),
            "factually_correct_rate": _mean([r["factually_correct"] for r in rows]),
            "citation_accuracy": _mean([r["citation_accuracy"] for r in answered]),
            "citation_recall": _mean([r["citation_recall"] for r in answered]),
            "citation_recall_n_gold": sum(r["citation_recall_source"] == "gold" for r in answered),
            "fabricated_citation_rate": _mean([bool(r["fabricated_citations"]) for r in wrote_answer]),
            "fabricated_citation_rate_any_attempt": _mean(
                [bool(r["fabricated_citations"] or r["discarded_fabricated_citations"]) for r in wrote_answer]
            ),
            "uncited_claim_rate": _mean([bool(r["uncited_claims"]) for r in answered]),
            "refusal_calibration": _mean([r["refusal_correct"] for r in definite]),
            "refusal_on_unanswerable": _refusal_rate(rows, expected_refusal=True),
            "false_refusal_rate": _refusal_rate(rows, expected_refusal=False),
            "format_compliance": _mean([r["format_compliant"] for r in rows]),
            "hallucination_rate": _mean([r["hallucination"] for r in rows]),
            "hallucination_rate_answered": _mean([r["hallucination"] for r in answered]),
            "latency_p50_ms": None if p50 is None else int(p50),
            "latency_p95_ms": None if p95 is None else int(p95),
            "cost_usd_per_query": _usd(None if serving is None else serving / len(state.serving_costs)),
            "cost_usd_serving_total": _usd(serving),
            "cost_usd_judge_total": _usd(judging),
            "cost_usd_total": _usd(None if serving is None or judging is None else serving + judging),
        },
        "coverage": {
            "n_expected_answerable": len(needs_corpus),
            "n_covered": len(covered),
            "uncovered_qids": [r["qid"] for r in needs_corpus if not r["corpus_covered"]],
            "false_refusal_rate_covered": _refusal_rate(covered, expected_refusal=False),
            "n_corpus_dependent": len(dependent),
            "n_corpus_dependent_refused": sum(r["refused"] for r in dependent),
        },
        "by_category": by_category,
        "failures": state.failures,
        "verdicts": rows,
    }


def failure_rate(n_questions: int, n_failed: int) -> float:
    attempted = n_questions + n_failed
    return n_failed / attempted if attempted else 1.0


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Replace ``path`` atomically so a crash cannot leave half a scoreboard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def partial_path(scoreboard_out: Path) -> Path:
    return scoreboard_out.with_suffix(".partial.json")


def run_eval(
    testset_path: Path,
    bm25_corpus: Path,
    scoreboard_out: Path,
    *,
    limit: int | None = None,
    categories: list[str] | None = None,
    qids: list[str] | None = None,
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE,
    qdrant: QdrantClient | None = None,
) -> dict[str, Any]:
    """Run the eval and return the scoreboard. ``meta.partial`` says if it is publishable."""
    all_questions = load_testset(testset_path)
    questions = [
        q for q in all_questions if (not categories or q.category in categories) and (not qids or q.qid in qids)
    ][:limit]
    if not questions:
        raise ValueError("no questions match the selection")

    # Fail before spending anything. Without a corpus the system refuses every
    # question, which would score as a perfect hallucination rate; without Qdrant it
    # quietly becomes BM25-only.
    corpus = load_corpus(bm25_corpus)
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    qdrant = qdrant or QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
    check_vector_index(qdrant, settings.qdrant_collection, corpus)

    meta: dict[str, Any] = {
        "generator_model": settings.generator_model,
        "reranker_model": settings.reranker_model,
        "judge_model": settings.judge_model,
        "testset": str(testset_path),
        "testset_sha256": file_sha256(testset_path),
        "testset_size": len(all_questions),
        "corpus_version": corpus_version_from_path(bm25_corpus),
        "corpus_sha256": file_sha256(bm25_corpus),
        "git_sha": _git_sha(),
    }
    filtered = len(questions) < len(all_questions)
    side_path = partial_path(scoreboard_out)
    log.info("eval.start", n=len(questions), filtered=filtered)

    retriever = HybridRetriever(bm25_corpus, qdrant=qdrant)
    reranker = CrossEncoderReranker()
    state = RunState()

    def snapshot(partial_reason: str | None) -> dict[str, Any]:
        stamp = {
            "partial": partial_reason is not None,
            "partial_reason": partial_reason,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        return aggregate(state) | {"meta": meta | stamp}

    for q in questions:
        try:
            result = answer_question(q.question, retriever, reranker)
            state.latencies.append(result.response.latency_ms)
            serving_cost = cost_usd(settings.generator_model, result.input_tokens, result.output_tokens)
            state.serving_costs.append(serving_cost)
            _require_full_pipeline(result.response)
            verdict = judge(q, result.response, result.sources)
            judge_cost = cost_usd(settings.judge_model, verdict.input_tokens, verdict.output_tokens)
            state.judge_costs.append(judge_cost)
            row = _make_row(q, result, verdict, corpus)
            state.verdicts.append(row | {"cost_usd": _usd(serving_cost), "judge_cost_usd": _usd(judge_cost)})
            log.info("eval.judged", qid=q.qid, hallucination=verdict.hallucination)
        except Exception as exc:  # one bad question must not lose the rest of the run
            if isinstance(exc, JudgeError):
                state.judge_costs.append(cost_usd(settings.judge_model, exc.input_tokens, exc.output_tokens))
            log.error("eval.question_failed", qid=q.qid, error=str(exc))
            error = f"{type(exc).__name__}: {exc}"
            state.failures.append({"qid": q.qid, "category": q.category, "error": error})
        _write_json(side_path, snapshot("in progress"))

    reasons = []
    if filtered:
        reasons.append(f"ran {len(questions)} of {len(all_questions)} questions")
    if not state.verdicts or failure_rate(len(state.verdicts), len(state.failures)) > max_failure_rate:
        reasons.append(f"{len(state.failures)} of {len(questions)} questions failed")
    scoreboard = snapshot("; ".join(reasons) or None)
    if reasons:
        _write_json(side_path, scoreboard)
    else:
        _write_json(scoreboard_out, scoreboard)
        side_path.unlink(missing_ok=True)
    log.info("eval.done", out=str(side_path if reasons else scoreboard_out), partial=bool(reasons))
    return scoreboard


@app.command()
def cli(
    testset: Annotated[Path, typer.Option("--testset")] = Path("src/asx_grounded/eval/testset.jsonl"),
    bm25: Annotated[Path, typer.Option("--bm25")] = Path("data/processed/bm25_corpus.jsonl"),
    out: Annotated[Path, typer.Option("--out")] = Path("data/processed/scoreboard.json"),
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Only the first N selected questions.")] = None,
    category: Annotated[list[str] | None, typer.Option("--category", help="Repeatable.")] = None,
    qid: Annotated[list[str] | None, typer.Option("--qid", help="Repeatable.")] = None,
    max_failure_rate: Annotated[float, typer.Option("--max-failure-rate", min=0, max=1)] = DEFAULT_MAX_FAILURE_RATE,
) -> None:
    try:
        scoreboard = run_eval(
            testset, bm25, out, limit=limit, categories=category, qids=qid, max_failure_rate=max_failure_rate
        )
    except (CorpusError, ValueError, RuntimeError) as exc:
        typer.echo(f"eval did not run: {exc}", err=True)
        raise typer.Exit(2) from exc

    typer.echo(json.dumps(scoreboard.get("summary", {}), indent=2))
    n_ok, n_failed = len(scoreboard["verdicts"]), len(scoreboard["failures"])
    for f in scoreboard["failures"]:
        typer.echo(f"FAILED {f['qid']}: {f['error']}", err=True)
    if scoreboard["meta"]["partial"]:
        reason = scoreboard["meta"]["partial_reason"]
        typer.echo(f"Not published ({reason}); results are in {partial_path(out)}", err=True)
    if not n_ok or failure_rate(n_ok, n_failed) > max_failure_rate:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
