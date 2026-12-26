"use client";

import { useEffect, useState } from "react";
import { CitedAnswer } from "@/components/CitedAnswer";
import { callApi, type Scoreboard, type Summary, type Verdict } from "@/lib/api";

const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const pct = (x: unknown) => (isNum(x) ? `${(x * 100).toFixed(1)}%` : "–");
const seconds = (x: unknown) => (isNum(x) ? `${(x / 1000).toFixed(1)} s` : "–");
const humanise = (s: string) => s.replace(/_/g, " ");

const METRICS: { key: keyof Summary; label: string; note: string }[] = [
  { key: "factually_correct_rate", label: "Factually correct", note: "Higher is better" },
  { key: "hallucination_rate", label: "Hallucination rate", note: "Lower is better" },
  {
    key: "hallucination_rate_answered",
    label: "Hallucination rate, answered only",
    note: "Leaves out refusals. Lower is better",
  },
  { key: "citation_accuracy", label: "Citation accuracy", note: "Cited excerpts that support the claim. Higher is better" },
  { key: "citation_recall", label: "Citation recall", note: "Relevant excerpts that were cited. Higher is better" },
  { key: "refusal_calibration", label: "Refusal calibration", note: "Refused or answered as expected. Higher is better" },
  { key: "refusal_on_unanswerable", label: "Refusals on unanswerable questions", note: "Higher is better" },
  { key: "false_refusal_rate", label: "False refusals", note: "Answerable questions refused. Lower is better" },
  { key: "format_compliance", label: "Format compliance", note: "Every claim cited, or a clean refusal. Higher is better" },
  {
    key: "uncited_claim_rate",
    label: "Answers with an uncited claim",
    note: "Share of answered questions. Lower is better",
  },
  {
    key: "fabricated_citation_rate",
    label: "Answers with a fabricated citation",
    note: "Citations to excerpts the model was never given, removed before the answer is shown. Lower is better",
  },
  {
    key: "fabricated_citation_rate_any_attempt",
    label: "Fabricated citation in any attempt",
    note: "Also counts attempts that were discarded and retried. Lower is better",
  },
];

const OUTCOMES: Record<string, { label: string; test: (v: Verdict) => boolean }> = {
  all: { label: "All results", test: () => true },
  hallucination: { label: "Hallucinations", test: (v) => v.hallucination === true },
  incorrect: { label: "Factually incorrect", test: (v) => v.factually_correct === false },
  refusal: { label: "Wrong refusal behaviour", test: (v) => v.refusal_correct === false },
};

function verdictLabel(v: Verdict): { text: string; className: string } {
  if (v.hallucination) return { text: "✕ Hallucination", className: "text-red-300" };
  if (v.factually_correct === false) return { text: "✕ Incorrect", className: "text-red-300" };
  if (v.refusal_correct === false) return { text: "! Wrong refusal behaviour", className: "text-amber-300" };
  if (v.fabricated_citations?.length) return { text: "! Fabricated citation removed", className: "text-amber-300" };
  if (v.uncited_claims?.length) return { text: "! Uncited claim", className: "text-amber-300" };
  if (v.truncated) return { text: "! Cut off", className: "text-amber-300" };
  if (v.format_compliant === false) return { text: "! Format not followed", className: "text-amber-300" };
  return { text: "✓ Pass", className: "text-emerald-300" };
}

export default function EvalPage() {
  const [data, setData] = useState<Scoreboard | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    callApi<Scoreboard>("/eval/scoreboard")
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, []);

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-semibold tracking-tight">Eval scoreboard</h1>
      {err ? (
        <p role="alert" className="rounded-md border border-red-800 bg-red-950/40 p-3 text-sm text-red-200">
          {err}
        </p>
      ) : !data ? (
        <p role="status" className="text-sm text-zinc-400">
          Loading results…
        </p>
      ) : (
        <Results data={data} />
      )}
    </div>
  );
}

function Results({ data }: { data: Scoreboard }) {
  const { summary: s, meta, failures = [], verdicts = [] } = data;
  const categories = Object.entries(data.by_category ?? {});

  if (!s) {
    return (
      <>
        <div className="rounded-md border border-zinc-800 bg-zinc-950 p-4 text-sm text-zinc-300">
          <p className="font-medium">
            {failures.length ? "The last eval run produced no graded results" : "No eval has been run yet"}
          </p>
          <p className="mt-1 text-zinc-400">
            Results appear here after <code className="font-mono text-zinc-200">make eval</code> is run against the
            indexed announcements.
          </p>
        </div>
        <Failures failures={failures} />
      </>
    );
  }

  const metrics = METRICS.filter((m) => isNum(s[m.key]));
  const tiles: [string, string][] = [
    ["Questions graded", isNum(s.n_questions) ? String(s.n_questions) : "–"],
    ["Failed to run", isNum(s.n_failed) ? String(s.n_failed) : "–"],
    ["Median latency", seconds(s.latency_p50_ms)],
    ["95th percentile latency", seconds(s.latency_p95_ms)],
    ["Cost per question", isNum(s.cost_usd_per_query) ? `US$${s.cost_usd_per_query.toFixed(4)}` : "–"],
  ];

  return (
    <>
      <p className="!mt-2 text-sm text-zinc-400">
        Answers by {meta?.generator_model ?? "an unrecorded model"}, graded by{" "}
        {meta?.judge_model ?? "an unrecorded model"}
        {meta?.ts_utc ? `, ${meta.ts_utc.slice(0, 10)}` : ""}.
      </p>

      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {tiles.map(([label, value]) => (
          <div key={label} className="rounded-md border border-zinc-800 bg-zinc-950 p-3">
            <dt className="text-xs text-zinc-400">{label}</dt>
            <dd className="mt-1 text-lg">{value}</dd>
          </div>
        ))}
      </dl>

      <section>
        <h2 className="text-lg font-semibold">Metrics</h2>
        <ul className="mt-3 space-y-4">
          {metrics.map(({ key, label, note }) => (
            <li key={key}>
              <div className="flex items-baseline justify-between gap-4 text-sm">
                <span>{label}</span>
                <span className="tabular-nums">{pct(s[key])}</span>
              </div>
              {/* The value is printed above, so the bar is decoration for screen readers. */}
              <div aria-hidden className="mt-1 h-2 rounded-r bg-zinc-800">
                <div
                  className="h-full rounded-r bg-[#3987e5]"
                  style={{ width: `${Math.min(100, Math.max(0, (s[key] as number) * 100))}%` }}
                />
              </div>
              <p className="mt-1 text-xs text-zinc-400">{note}</p>
            </li>
          ))}
        </ul>
      </section>

      {categories.length > 0 && (
        <section>
          <h2 className="text-lg font-semibold">By category</h2>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-right text-xs sm:text-sm">
              <thead className="text-zinc-400">
                <tr>
                  <th scope="col" className="py-1 pr-1 text-left font-medium sm:pr-4">Category</th>
                  <th scope="col" className="px-1 sm:px-2 font-medium">Questions</th>
                  <th scope="col" className="px-1 sm:px-2 font-medium">Correct</th>
                  <th scope="col" className="px-1 sm:px-2 font-medium">Halluci&shy;nated</th>
                  <th scope="col" className="pl-1 sm:pl-2 font-medium">Refusal correct</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {categories.map(([cat, row]) => (
                  <tr key={cat} className="border-t border-zinc-800">
                    <th scope="row" className="py-1.5 pr-1 text-left font-normal capitalize">{humanise(cat)}</th>
                    <td className="px-1 sm:px-2">{row.n ?? "–"}</td>
                    <td className="px-1 sm:px-2">{pct(row.factually_correct)}</td>
                    <td className="px-1 sm:px-2">{pct(row.hallucination_rate)}</td>
                    <td className="pl-1 sm:pl-2">{pct(row.refusal_correct)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <Verdicts verdicts={verdicts} />
      <Failures failures={failures} />
    </>
  );
}

function Verdicts({ verdicts }: { verdicts: Verdict[] }) {
  const [category, setCategory] = useState("all");
  const [outcome, setOutcome] = useState("all");
  if (!verdicts.length) return null;

  const categories = Array.from(new Set(verdicts.map((v) => v.category))).sort();
  const shown = verdicts.filter((v) => (category === "all" || v.category === category) && OUTCOMES[outcome].test(v));
  const select = "mt-1 block w-full rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-sm text-zinc-100";

  return (
    <section>
      <h2 className="text-lg font-semibold">Results by question</h2>
      <div className="mt-2 grid grid-cols-2 gap-3 text-xs text-zinc-400 sm:max-w-md">
        <label>
          Category
          <select className={select} value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="all">All categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>{humanise(c)}</option>
            ))}
          </select>
        </label>
        <label>
          Result
          <select className={select} value={outcome} onChange={(e) => setOutcome(e.target.value)}>
            {Object.entries(OUTCOMES).map(([k, o]) => (
              <option key={k} value={k}>{o.label}</option>
            ))}
          </select>
        </label>
      </div>
      <p role="status" className="mt-3 text-xs text-zinc-400">
        Showing {shown.length} of {verdicts.length}
      </p>
      <div className="mt-2 space-y-2">
        {shown.map((v) => {
          const label = verdictLabel(v);
          return (
            <details key={v.qid} className="rounded-md border border-zinc-800 bg-zinc-950 p-3 text-sm">
              <summary className="cursor-pointer">
                <span className={label.className}>{label.text}</span> <span className="break-words">{v.question}</span>
              </summary>
              <div className="mt-3 space-y-3 text-zinc-300">
                <div>
                  <h3 className="text-xs text-zinc-400">Answer</h3>
                  {v.answer ? (
                    <CitedAnswer
                      answer={v.answer}
                      citations={v.citations ?? []}
                      uncited={v.uncited_claims}
                      truncated={v.truncated}
                    />
                  ) : (
                    "Not recorded"
                  )}
                  {!!v.fabricated_citations?.length && (
                    <p className="mt-2 text-xs text-amber-200">
                      Fabricated citations removed from this answer: {v.fabricated_citations.join(", ")}
                    </p>
                  )}
                </div>
                <div>
                  <h3 className="text-xs text-zinc-400">Judge&apos;s reasoning</h3>
                  <p className="break-words">{v.reasoning || "Not recorded"}</p>
                </div>
                <p className="text-xs text-zinc-400">
                  {v.qid} · {humanise(v.category)} · citation accuracy {pct(v.citation_accuracy)} · citation recall{" "}
                  {pct(v.citation_recall)} · {seconds(v.latency_ms)}
                </p>
              </div>
            </details>
          );
        })}
      </div>
    </section>
  );
}

function Failures({ failures }: { failures: NonNullable<Scoreboard["failures"]> }) {
  if (!failures.length) return null;
  return (
    <section>
      <h2 className="text-lg font-semibold">Questions that failed to run</h2>
      <p className="mt-1 text-sm text-zinc-400">These are not included in any metric.</p>
      <ul className="mt-2 space-y-1 text-sm">
        {failures.map((f) => (
          <li key={f.qid} className="break-words">
            <span className="font-mono text-xs text-zinc-400">{f.qid}</span> {f.error ?? "No error recorded"}
          </li>
        ))}
      </ul>
    </section>
  );
}
