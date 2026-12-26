"""Regression gate: compare a new scoreboard with the committed baseline.

Every reason a comparison would be meaningless (no baseline, a different test set,
corpus or judge, a partial run) fails the gate. A gate that passes when it could
not compare anything is worse than no gate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from asx_grounded.eval.run_eval import DEFAULT_MAX_FAILURE_RATE, failure_rate

app = typer.Typer(help="Fail if the eval regressed against the baseline.")

DEFAULT_MAX_HALLUCINATION_RISE = 0.02
# About 40 questions feed this rate, so one flipped answer moves it ~2.5pp.
DEFAULT_MAX_FALSE_REFUSAL_RISE = 0.05
# Roughly 50-65 answers feed these, so this allows two or three more bad answers.
DEFAULT_MAX_CITATION_FAULT_RISE = 0.05
_EPS = 1e-9
_GATED = ("hallucination_rate", "false_refusal_rate", "fabricated_citation_rate", "uncited_claim_rate")

_MUST_MATCH = {"testset_sha256": "test set", "corpus_sha256": "corpus", "judge_model": "judge model"}


def _unusable(board: dict[str, Any], name: str, max_failure_rate: float) -> list[str]:
    summary = board.get("summary") or {}
    n, n_failed = summary.get("n_questions", 0), summary.get("n_failed")
    if not n:
        return [f"{name} has no graded questions"]
    problems = []
    if board.get("meta", {}).get("partial") is not False:
        problems.append(f"{name} is not from a complete run")
    if n_failed is None:
        problems.append(f"{name} does not record n_failed")
    elif failure_rate(n, n_failed) > max_failure_rate:
        problems.append(f"{name} has too many failed questions: {n_failed} of {n + n_failed}")
    return problems


def check(
    new: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_hallucination_rise: float = DEFAULT_MAX_HALLUCINATION_RISE,
    max_false_refusal_rise: float = DEFAULT_MAX_FALSE_REFUSAL_RISE,
    max_citation_fault_rise: float = DEFAULT_MAX_CITATION_FAULT_RISE,
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE,
) -> list[str]:
    """Return the reasons to block; empty means the gate passes."""
    problems = _unusable(new, "scoreboard", max_failure_rate) + _unusable(baseline, "baseline", max_failure_rate)
    if problems:
        return problems

    for key, label in _MUST_MATCH.items():
        was, now = baseline["meta"].get(key), new["meta"].get(key)
        if was is None or was != now:
            problems.append(f"{label} differs from the baseline ({was} -> {now}); regenerate the baseline")

    allowed_rise = (max_hallucination_rise, max_false_refusal_rise, max_citation_fault_rise, max_citation_fault_rise)
    for key, allowed in zip(_GATED, allowed_rise, strict=True):
        was, now = baseline["summary"].get(key), new["summary"].get(key)
        if was is None or now is None:
            problems.append(f"{key} is missing ({was} -> {now})")
        elif now - was > allowed + _EPS:
            problems.append(f"{key} regressed {was:.3f} -> {now:.3f} (allowed rise {allowed:.3f})")
    return problems


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


@app.command()
def cli(
    scoreboard: Annotated[Path, typer.Option("--scoreboard")] = Path("data/processed/scoreboard.json"),
    baseline: Annotated[Path, typer.Option("--baseline")] = Path("eval/baseline.json"),
    max_hallucination_rise: Annotated[float, typer.Option(min=0, max=1)] = DEFAULT_MAX_HALLUCINATION_RISE,
    max_false_refusal_rise: Annotated[float, typer.Option(min=0, max=1)] = DEFAULT_MAX_FALSE_REFUSAL_RISE,
    max_citation_fault_rise: Annotated[
        float, typer.Option(min=0, max=1, help="Applies to fabricated citations and uncited claims separately.")
    ] = DEFAULT_MAX_CITATION_FAULT_RISE,
    max_failure_rate: Annotated[float, typer.Option(min=0, max=1)] = DEFAULT_MAX_FAILURE_RATE,
) -> None:
    if not scoreboard.exists():
        typer.echo(f"GATE FAILED: no scoreboard at {scoreboard}; the eval did not complete", err=True)
        raise typer.Exit(2)
    if not baseline.exists():
        typer.echo(
            f"GATE FAILED: no baseline at {baseline}, so nothing was compared. To create it, review a complete "
            f"scoreboard and commit it: mkdir -p {baseline.parent} && cp {scoreboard} {baseline}",
            err=True,
        )
        raise typer.Exit(2)
    new, base = _load(scoreboard), _load(baseline)
    problems = check(
        new,
        base,
        max_hallucination_rise=max_hallucination_rise,
        max_false_refusal_rise=max_false_refusal_rise,
        max_citation_fault_rise=max_citation_fault_rise,
        max_failure_rate=max_failure_rate,
    )
    for p in problems:
        typer.echo(f"GATE FAILED: {p}", err=True)
    if problems:
        raise typer.Exit(1)
    for key in _GATED:
        typer.echo(f"OK {key}: {base['summary'][key]:.3f} -> {new['summary'][key]:.3f}")


if __name__ == "__main__":
    app()
