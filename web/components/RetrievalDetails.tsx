import type { QueryResponse } from "@/lib/api";

const score = (x: number | null | undefined) => (typeof x === "number" ? x.toFixed(3) : "–");

export function RetrievalDetails({ response }: { response: QueryResponse }) {
  const d = response.retrieval_debug;
  const f = d.filter;
  const facts: [string, string][] = [
    ["Companies", f?.asx_codes?.length ? f.asx_codes.join(", ") : "any"],
    ["Released", `${f?.released_after?.slice(0, 10) ?? "any date"} to ${f?.released_before?.slice(0, 10) ?? "any date"}`],
    ["Candidates", String(d.candidates ?? "–")],
    ["Tokens in / out", `${d.input_tokens ?? 0} / ${d.output_tokens ?? 0}`],
    ["Generation attempts", String(d.generation_attempts ?? 0)],
    ["Fabricated citations removed", String(d.fabricated_citations?.length ?? 0)],
    ["Statements removed with them", String(d.removed_sentences?.length ?? 0)],
  ];
  return (
    <details className="rounded-md border border-zinc-800 p-3 text-xs text-zinc-400">
      <summary className="cursor-pointer">
        Retrieval debug · {d.cached ? "served from cache" : `${(response.latency_ms / 1000).toFixed(1)} s`} ·{" "}
        {response.model}
      </summary>
      <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
        {facts.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd className="text-zinc-200">{v}</dd>
          </div>
        ))}
      </dl>
      {!!d.reranked?.length && (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left">
            <caption className="pb-1 text-left">Excerpts given to the model</caption>
            <thead>
              <tr>
                <th scope="col" className="py-1 pr-4 font-medium">Excerpt</th>
                <th scope="col" className="pr-4 font-medium">Company</th>
                <th scope="col" className="pr-4 text-right font-medium">Fusion score</th>
                <th scope="col" className="text-right font-medium">Rerank score</th>
              </tr>
            </thead>
            <tbody className="tabular-nums text-zinc-200">
              {d.reranked.map((c) => (
                <tr key={c.chunk_id} className="border-t border-zinc-800">
                  <td className="py-1 pr-4 font-mono">{c.chunk_id}</td>
                  <td className="pr-4">{c.asx_code}</td>
                  <td className="pr-4 text-right">{score(c.score)}</td>
                  <td className="text-right">{score(c.rerank_score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}
