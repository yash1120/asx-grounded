"use client";

import { type FormEvent, useState } from "react";
import { CitedAnswer } from "@/components/CitedAnswer";
import { RetrievalDetails } from "@/components/RetrievalDetails";
import { callApi, type QueryResponse } from "@/lib/api";

const EXAMPLES = [
  "What was CBA's most recent dividend?",
  "Has BHP announced any board changes in the last quarter?",
  "What will the WES share price be next year?",
];

export default function Page() {
  const [question, setQuestion] = useState("");
  const [resp, setResp] = useState<QueryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function ask(text: string) {
    const q = text.trim();
    if (q.length < 3 || loading) return;
    setQuestion(q);
    setLoading(true);
    setErr(null);
    setResp(null);
    try {
      setResp(
        await callApi<QueryResponse>("/query", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ question: q }),
        }),
      );
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  const companies = Object.fromEntries((resp?.retrieval_debug.reranked ?? []).map((c) => [c.chunk_id, c.asx_code]));

  return (
    <div className="space-y-6">
      <section>
        <h1 className="text-2xl font-semibold tracking-tight">Ask about an ASX-listed company</h1>
        <p className="mt-2 text-sm text-zinc-400">
          Answers are drawn from ASX announcements and cite their sources. Statements without a source are marked, and the
          system refuses when it finds no support.
        </p>
      </section>

      <form onSubmit={onSubmit} className="flex flex-col gap-2 sm:flex-row">
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <input
          id="question"
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          minLength={3}
          maxLength={500}
          placeholder="What was CBA's most recent dividend?"
          className="min-w-0 flex-1 rounded-md border border-zinc-700 bg-zinc-900 px-4 py-2 text-base placeholder:text-zinc-500 sm:text-sm"
        />
        <button
          type="submit"
          disabled={loading || question.trim().length < 3}
          className="rounded-md bg-emerald-700 px-4 py-2 text-sm font-medium hover:bg-emerald-600 disabled:opacity-50"
        >
          {loading ? "Searching…" : "Ask"}
        </button>
      </form>

      <section aria-label="Example questions" className="flex flex-wrap gap-2">
        {EXAMPLES.map((q) => (
          <button
            key={q}
            type="button"
            disabled={loading}
            onClick={() => void ask(q)}
            className="rounded-md border border-zinc-700 px-3 py-1.5 text-left text-xs text-zinc-300 hover:border-zinc-500 disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </section>

      <div aria-live="polite" className="space-y-4">
        {loading && (
          <p className="text-sm text-zinc-400">
            Searching announcements. The first question after a quiet period takes longer while the models load.
          </p>
        )}
        {err && (
          <p role="alert" className="rounded-md border border-red-800 bg-red-950/40 p-3 text-sm text-red-200">
            {err}
          </p>
        )}
        {resp && (
          <>
            {resp.refused ? (
              <div className="rounded-md border border-amber-800 bg-amber-950/30 p-4 text-sm leading-relaxed">
                <p className="font-medium text-amber-200">No answer: the announcements do not support one</p>
                <p className="mt-1 text-zinc-300">
                  {resp.refusal_reason === "empty retrieval" || !resp.refusal_reason
                    ? "No relevant announcements were found for this question."
                    : resp.refusal_reason}
                </p>
              </div>
            ) : (
              <div className="space-y-3 rounded-md border border-zinc-800 bg-zinc-950 p-4 text-sm leading-relaxed">
                <CitedAnswer
                  answer={resp.answer}
                  citations={resp.citations}
                  companies={companies}
                  uncited={resp.uncited_claims}
                  truncated={resp.truncated}
                />
                <p className="text-xs text-zinc-400">
                  Links show the announcement each statement cites. Open them to confirm what they say: support is not
                  checked automatically.
                </p>
              </div>
            )}
            <RetrievalDetails response={resp} />
          </>
        )}
      </div>
    </div>
  );
}
