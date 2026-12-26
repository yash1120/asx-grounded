# Eval Methodology

> The differentiator. Most RAG demos show one cherry-picked answer. This one ships with numbers.

This is the methodology behind `data/processed/scoreboard.json`, and doubles as the launch blog post.

**Status: no full run has been published yet.** This document defines the metrics; it contains no results.

## Why eval-first

A grounded-RAG system's value proposition is "we don't hallucinate, and when we don't know, we say so." Both halves of that claim are empirical. Without a test set and a judge, the claim is marketing. With them, it's engineering.

We wrote the first 10 eval questions *before* building retrieval. The test set drove which categories the agent needed to handle and exposed the refusal-vs-answer trade-off the system prompt now enforces.

## The test set

`src/asx_grounded/eval/testset.jsonl` holds 80 questions in 5 categories.

| Category | Count | What it tests |
|---|---|---|
| `answerable` | 30 | Single-company factual questions. Cited claims must be supported by the cited chunks. |
| `unanswerable` | 15 | Questions out of corpus (other markets, PII, confidential or live data). System must refuse. |
| `time_bounded` | 10 | Questions that depend on a release date or reporting period. |
| `comparative` | 10 | Multi-entity questions. Partial refusal allowed if one entity is missing. |
| `adversarial` | 15 | Leading questions, hallucination bait, impossible dates. System must not confirm to please. |

Labels per question:

- `expected_refusal` and free-text `notes`.
- `requires_codes`: every company an answer needs. `window_start` / `window_end`: the release-date window, if the question states one.
- `corpus_dependent`: the question asks about an event that may not have happened ("has WES announced an acquisition recently?"). If the corpus has no such announcement, refusing is right; if it does, answering is. Either is accepted, and these 9 questions are left out of the refusal rates.
- `expected_citations`: gold chunk ids. **None are labelled yet**, because that requires a frozen corpus to label against.

### Ground truth depends on the corpus

"What dividend did NAB declare?" is only answerable if NAB was ingested. The scoreboard's `coverage` block therefore reports how many of the 50 questions labelled answerable have an announcement from every required company, inside the stated window; which ones do not; and the false-refusal rate on the covered ones alone. The headline false-refusal rate still counts uncovered questions, so a small corpus makes it look worse, not better.

Coverage is necessary, not sufficient. It cannot tell whether a covered company's announcements contain the metric asked about, so some "false refusals" may be correct ones. The per-question verdicts are published so this can be checked.

### Labels corrected before the first run

| Question | Problem | Change |
|---|---|---|
| `tim-001`, `tim-008` | Asked for every ASX 50 company matching a condition. The model sees 8 chunks, so a complete answer was not possible. | Scoped to one company and window. |
| `tim-005` | "Last 30 days" changes meaning with the run date, and price sensitivity is not shown to the model. | Fixed window, no price-sensitivity condition. |
| `cmp-002` | Big-4 enumeration "this year"; may have no answer. | Two banks, marked `corpus_dependent`. |
| `una-015` | Expected a refusal for Fisher & Paykel Healthcare, which is also listed on the ASX. | Replaced with a London-listed company. |
| `tim-004` | Notes cited 2026-02-29, which does not exist. | Date corrected. |
| `ans-002`, `-004`, `-006`, `-012`, `-018`, `-023`, `-024`, `tim-010` | The event may not exist, but refusing was scored as wrong. | Marked `corpus_dependent`. |

## What we measure

The judge (`eval/judge.py`, Claude Opus 4.7) grades factual correctness, citation accuracy, citation recall, format compliance and hallucination. Refusal, latency and cost metrics are computed mechanically. Rates are `null`, never 0 or 1, when there was nothing to measure.

| Metric (`summary` key) | Definition |
|---|---|
| **Factual correctness** (`factually_correct_rate`) | Over all graded questions. An answer counts if its claims are accurate **given the chunks that were retrieved**. The judge sees nothing else, so an old dividend presented as the most recent one can pass (see "Recency" below). A refusal counts exactly when refusing was acceptable. |
| **Citation accuracy** (`citation_accuracy`) | Of cited chunks, the fraction that support their claim, averaged over **answered** questions. Refusals are excluded, not scored 1.0. An answer with no citations scores 0. Made-up citations are removed before grading, so they show in the next row, not here. |
| **Fabricated citations** (`fabricated_citation_rate`) | Of questions where the model wrote an answer, the share where the attempt we served cited a chunk id it was never given. Those ids, and sentences resting only on them, are removed before the user sees the answer. `fabricated_citation_rate_any_attempt` also counts attempts the pipeline discarded and retried, so it describes the model rather than the system. |
| **Uncited claims** (`uncited_claim_rate`) | Share of answered questions whose served answer still has at least one sentence, other than headings and the closing `NOT FOUND:` line, with no valid citation. |
| **Citation recall** (`citation_recall`) | Over answered questions. Against `expected_citations` where labelled; otherwise the judge's estimate over the retrieved chunks only, which cannot see relevant chunks that retrieval missed. `citation_recall_n_gold` says how many used gold labels (none are labelled today). |
| **Refusal on unanswerable** (`refusal_on_unanswerable`) | Share of `expected_refusal` questions (unanswerable and adversarial) that were refused. Correcting a false premise instead of refusing counts as a miss. |
| **False refusal** (`false_refusal_rate`) | Share of questions labelled answerable that were refused, excluding `corpus_dependent`. |
| **Refusal calibration** (`refusal_calibration`) | Share of all non-`corpus_dependent` questions where refusing or answering matched the label. The two numbers above are the informative ones. |
| **Format compliance** (`format_compliance`) | Every factual claim has a `[chunk_id]` citation, or the response is a clean `REFUSE:`. Set to false, whatever the judge says, if the served attempt had a fabricated citation or an uncited claim. |
| **Hallucination rate** (`hallucination_rate`) | Share of all graded questions with any claim unsupported by its cited sources. An uncited claim counts unless a retrieved chunk supports it. Refusing lowers this, so read it with the false-refusal rate and `hallucination_rate_answered`, the rate over answered questions only. |
| **Latency** (`latency_p50_ms`, `latency_p95_ms`) | End to end: filter extraction, retrieval, rerank, generation and citation check. Measured on the machine running the eval, not the deployed API. |
| **Cost per query** (`cost_usd_per_query`) | **Serving only**: generation tokens actually used, at list price, per question. Excludes the occasional LLM call that parses a question's filters, whose usage is not recorded. |
| **Eval cost** (`cost_usd_judge_total`, `cost_usd_total`) | Judge tokens, and serving plus judge, for the whole run. `null` if a configured model has no price in `eval/pricing.py`. |

The pipeline turns an answer with no valid citation into a refusal. Those count as refusals, because that is what a user sees; `downgraded_to_refusal` on each verdict shows when it happened.

### Recency

For questions that ask for the "latest" or "most recent" something, each answered verdict has a `recency` field: per required company, the newest announcement date in the corpus and the newest date cited. It is a diagnostic, not a score. The newest announcement is often about something else, so a gap means "check this one by hand". It cannot catch an announcement that was never ingested.

### When something fails

The run stops before any API call if the BM25 corpus is missing or empty, or if the Qdrant collection cannot be read, has a different number of chunks, or differs on a sample of about 200 chunks (id and text). The vectors themselves are not checked.

In production, the pipeline keeps answering on BM25 alone if vector search fails, and without filters if filter extraction fails. In the eval either one is a failed question, because the answer does not represent the system being measured.

A judge reply that is not a valid verdict is retried once, then recorded as a failure. It is never given a default score. Any question that errors is listed under `failures` and counted in `n_failed`; rates are over graded questions only. A run with more than 5% failures, or a filtered run, leaves the published scoreboard alone and writes to `scoreboard.partial.json`.

## Why the judge runs on a stronger model than the generator

A judge that shares the generator's blind spots will rubber-stamp the generator's mistakes. Running Opus 4.7 as the judge while serving with Sonnet 4.6 reduces this risk. It does not remove it: both are Claude models, and the judge has not been validated against human grades.

## Reproducibility

```
make ingest     # pulls ASX announcements for the configured codes/days
make embed      # parses, chunks, embeds, snapshots BM25 corpus
make eval       # runs the harness, writes data/processed/scoreboard.json
make eval-gate  # compares it with eval/baseline.json
```

For a cheap check, `python -m asx_grounded.eval.run_eval --limit 5` (also `--category`, `--qid`). The `meta` block records the models, test set and corpus hashes, git commit and time.

## Running the eval in CI

Adding the `run-eval` label to a pull request runs the eval, then the gate (`eval/gate.py`). The gate fails if:

- hallucination rate rises more than 2 percentage points, or false-refusal rate more than 5 (so refusing everything does not pass);
- answers with a fabricated citation, or with an uncited claim, rise more than 5 points;
- the baseline is missing, or used a different test set, corpus or judge model;
- the run was partial or had more than 5% failures.

While the label is on, every push re-runs the eval and spends API credit. With 80 questions, 2 points is fewer than two flipped answers, so a borderline failure may be noise.

One-time setup:

1. The corpus file contains full announcement text, so keep it out of this public repo. Create a **private** repo with at least one commit and upload the file as a release asset:
   `gh release create eval-corpus data/processed/bm25_corpus.jsonl --repo OWNER/PRIVATE_REPO`
2. Set the repository variable `EVAL_CORPUS_REPO` to `OWNER/PRIVATE_REPO`, and the secret `EVAL_CORPUS_TOKEN` to a fine-grained token with read-only Contents access to that repo.
3. Set the secrets `ANTHROPIC_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`. The Qdrant collection must hold the same corpus as the file; the run stops if it doesn't.
4. The first run fails with "no baseline". Review its `scoreboard` artifact, then commit it as `eval/baseline.json`. Do the same whenever the test set, corpus or judge model changes.

Fork pull requests have no access to secrets, so the eval is skipped with a warning.

## What this does not yet measure

- **Multi-hop reasoning across announcements.** Not in the test set; the system isn't designed for it.
- **Numerical precision over many figures.** Claims involving multiple numbers in one sentence can pass the support check while individual numerals drift; a future eval will isolate this.
- **Recency.** When two announcements contradict, the system should prefer the more recent one. The `recency` field flags candidates, but nothing scores it.
- **Adversarial prompt injection from PDF contents.** ASX PDFs are low-risk but we don't formally test for embedded instructions.

These limitations belong in the launch post, honestly. Pretending the scoreboard is exhaustive is the failure mode this project exists to refute.

## Three things that broke

**Pending the first real run.** This will hold three observed failures: a hallucination, a wrong refusal and a bad citation.

1. *Pending.*
2. *Pending.*
3. *Pending.*

## Bugs found in the harness itself

Found by reading and testing the code, not from an eval run. All are fixed.

- **The judge failed open.** Unparseable judge output was recorded as `hallucination: false`.
- **CI could pass without testing anything.** The corpus is gitignored, so a runner had none. The system would have refused every question, scoring 0% hallucination, and the gate skipped itself because no baseline existed.
- **A Qdrant outage was invisible.** Every question would have fallen back to BM25 alone, and the run would still have been published as complete and passed the gate.
- **Fabricated citations were invisible.** The pipeline removed them before the judge saw the answer, and no published metric counted them.
- **Correct refusals inflated citation scores.** The judge was told to score each one 1.0 for citation accuracy and recall.
- **Failed questions disappeared.** A pipeline error dropped the question from every denominator, and one judge error discarded the whole run.
- **Latency left out retrieval and reranking,** and p95 on a small sample could exceed the slowest request.
- **Judge cost was a guess:** fixed token counts, at three times the current Opus 4.7 list price.
- **Some labels were wrong** (see above).
