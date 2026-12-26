"""The eval against the real pipeline, retriever and an in-memory Qdrant.

Only the models are faked. The other eval tests script the pipeline, so they
would not notice if it renamed a field the eval depends on.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

import asx_grounded.agent.generate as generate_mod
import asx_grounded.eval.judge as judge_mod
import asx_grounded.eval.run_eval as run_mod
from asx_grounded.config import get_settings
from asx_grounded.eval.run_eval import run_eval
from asx_grounded.eval.testset import CorpusError
from asx_grounded.ingestion.embed import _point_id

DIM = 4
ANSWER = "CBA made $12bn. The dividend is $2.25 [CBA1:0]."
VERDICT = {
    "reasoning": "r",
    "factually_correct": True,
    "citation_accuracy": 1.0,
    "citation_recall": 1.0,
    "format_compliant": True,
    "hallucination": False,
}


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.testset, self.corpus, self.out = (tmp_path / n for n in ("t.jsonl", "c.jsonl", "scoreboard.json"))
        question = {"qid": "a", "category": "answerable", "requires_codes": ["CBA"]}
        self.testset.write_text(json.dumps(question | {"question": "What is the latest CBA dividend?"}))
        self.records = [
            {
                "chunk_id": f"{code}1:0",
                "ann_id": f"{code}1",
                "asx_code": code,
                "chunk_idx": 0,
                "text": f"{code} dividend is $2.25",
                "released_at": "2026-02-11T00:00:00+00:00",
            }
            for code in ("CBA", "BHP")
        ]
        self.corpus.write_text("\n".join(json.dumps(r) for r in self.records))
        self.answers = [ANSWER]  # one per generation attempt; the last repeats
        self.model_calls = 0

    def reply(self, text: str) -> Any:
        self.model_calls += 1
        usage = SimpleNamespace(input_tokens=1, output_tokens=1)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", usage=usage)

    def qdrant(self, records: list[dict[str, Any]]) -> QdrantClient:
        client = QdrantClient(":memory:")
        name = get_settings().qdrant_collection
        client.create_collection(name, vectors_config=qm.VectorParams(size=DIM, distance=qm.Distance.COSINE))
        if records:
            points = [qm.PointStruct(id=_point_id(r["chunk_id"]), vector=[1.0] * DIM, payload=r) for r in records]
            client.upsert(name, points=points)
        return client

    def run(self, qdrant: QdrantClient) -> dict[str, Any]:
        return run_eval(self.testset, self.corpus, self.out, qdrant=qdrant)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    e = Env(tmp_path)
    monkeypatch.setattr(get_settings(), "anthropic_api_key", "test")

    def client(create: Any) -> Any:
        return lambda *_, **__: SimpleNamespace(messages=SimpleNamespace(create=create))

    def generate(**_: Any) -> Any:
        return e.reply(e.answers.pop(0) if len(e.answers) > 1 else e.answers[0])

    monkeypatch.setattr(generate_mod, "get_client", client(generate))
    monkeypatch.setattr(judge_mod.anthropic, "Anthropic", client(lambda **_: e.reply(json.dumps(VERDICT))))
    monkeypatch.setattr("asx_grounded.ingestion.embed.Embedder.encode_query", lambda *_: [1.0] * DIM)
    reranker = SimpleNamespace(predict=lambda pairs, **_: [0.9] * len(pairs))
    monkeypatch.setattr(run_mod.CrossEncoderReranker, "_ensure", lambda _: reranker)
    return e


def test_uncited_claim_is_published_despite_a_lenient_judge(env: Env) -> None:
    board = env.run(env.qdrant(env.records))
    assert board["meta"]["partial"] is False, board["failures"]
    row = board["verdicts"][0]
    assert row["uncited_claims"] == ["CBA made $12bn."]
    assert row["format_compliant"] is False
    assert board["summary"]["uncited_claim_rate"] == 1.0
    assert row["recency"] == {"CBA": {"newest_in_corpus": "2026-02-11", "newest_cited": "2026-02-11"}}


@pytest.mark.parametrize(
    ("answers", "served_rate", "format_ok"),
    [
        (["CBA made $12bn [ZZZ9:4]. The dividend is $2.25 [CBA1:0]."], 1.0, False),  # both attempts
        (["CBA made $12bn [ZZZ9:4].", "The dividend is $2.25 [CBA1:0]."], 0.0, True),  # fixed by the retry
        (["CBA made $12bn [ZZZ9:4].", "REFUSE: Not in the sources."], 0.0, True),  # retry refused
    ],
)
def test_fabricated_citations_are_published(env: Env, answers: list[str], served_rate: float, format_ok: bool) -> None:
    env.answers = answers
    board = env.run(env.qdrant(env.records))
    summary, row = board["summary"], board["verdicts"][0]
    assert summary["fabricated_citation_rate"] == served_rate
    assert summary["fabricated_citation_rate_any_attempt"] == 1.0
    assert row["format_compliant"] is format_ok
    assert "ZZZ9:4" in row["fabricated_citations"] + row["discarded_fabricated_citations"]


def test_vector_search_lost_mid_run_is_not_published(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    qdrant = env.qdrant(env.records)

    def down(*_: Any, **__: Any) -> None:
        raise ConnectionError("qdrant went away")

    monkeypatch.setattr(qdrant, "query_points", down)
    board = env.run(qdrant)
    assert board["failures"][0]["error"] == "DegradedError: vector_search_failed=True"
    assert board["meta"]["partial"] is True
    assert not env.out.exists()


def test_preflight_stops_before_any_model_call(env: Env) -> None:
    stale = [env.records[0] | {"text": "old text"}, env.records[1]]
    other_id = [env.records[0] | {"chunk_id": "CBA9:0"}, env.records[1]]
    for client, message in (
        (QdrantClient(":memory:"), "cannot read"),
        (env.qdrant([]), "0 points but the BM25 corpus has 2"),
        (env.qdrant(env.records[:1]), "1 points"),
        (env.qdrant(stale), "out of step"),
        (env.qdrant(other_id), "out of step"),
    ):
        with pytest.raises(CorpusError, match=message):
            env.run(client)
    unreachable = QdrantClient(url="http://127.0.0.1:9", check_compatibility=False)
    with pytest.raises(CorpusError, match="cannot read"):
        env.run(unreachable)
    assert env.model_calls == 0
