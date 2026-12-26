export type Citation = {
  chunk_id: string;
  ann_id: string;
  asx_page_url: string;
  page_num?: number | null;
  headline?: string;
  /** The source exists. It says nothing about support unless verify_with_llm was requested. */
  verified: boolean;
  verification_note?: string;
};

export type RerankedChunk = {
  chunk_id: string;
  asx_code: string;
  score: number;
  rerank_score: number | null;
};

export type RetrievalDebug = {
  filter?: { asx_codes?: string[]; released_after?: string | null; released_before?: string | null };
  candidates?: number;
  reranked?: RerankedChunk[];
  fabricated_citations?: string[];
  discarded_fabricated_citations?: string[];
  removed_sentences?: string[];
  input_tokens?: number;
  output_tokens?: number;
  generation_attempts?: number;
  cached?: boolean;
};

export type QueryResponse = {
  query: string;
  answer: string;
  citations: Citation[];
  refused: boolean;
  refusal_reason: string;
  uncited_claims?: string[];
  truncated?: boolean;
  retrieval_debug: RetrievalDebug;
  latency_ms: number;
  model: string;
};

type Maybe = number | null | undefined;

export type Summary = {
  n_questions?: Maybe;
  n_failed?: Maybe;
  factually_correct_rate?: Maybe;
  hallucination_rate?: Maybe;
  hallucination_rate_answered?: Maybe;
  citation_accuracy?: Maybe;
  citation_recall?: Maybe;
  refusal_calibration?: Maybe;
  refusal_on_unanswerable?: Maybe;
  false_refusal_rate?: Maybe;
  format_compliance?: Maybe;
  fabricated_citation_rate?: Maybe;
  fabricated_citation_rate_any_attempt?: Maybe;
  uncited_claim_rate?: Maybe;
  latency_p50_ms?: Maybe;
  latency_p95_ms?: Maybe;
  cost_usd_per_query?: Maybe;
};

export type Verdict = {
  qid: string;
  category: string;
  question: string;
  answer?: string;
  refused?: boolean;
  expected_refusal?: boolean;
  citations?: Citation[];
  fabricated_citations?: string[] | null;
  uncited_claims?: string[] | null;
  truncated?: boolean | null;
  hallucination?: boolean | null;
  factually_correct?: boolean | null;
  refusal_correct?: boolean | null;
  format_compliant?: boolean | null;
  citation_accuracy?: Maybe;
  citation_recall?: Maybe;
  latency_ms?: Maybe;
  reasoning?: string;
};

export type Scoreboard = {
  status?: string;
  summary?: Summary;
  by_category?: Record<string, Record<string, Maybe>>;
  verdicts?: Verdict[];
  failures?: { qid: string; category?: string; error?: string }[];
  meta?: { generator_model?: string; judge_model?: string; ts_utc?: string };
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE?.replace(/\/+$/, "");

/** Fetch JSON from the API. Throws an Error whose message can be shown to the user. */
export async function callApi<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    // "/api" is only served by `next dev`; see next.config.js.
    res = await fetch(`${API_BASE || "/api"}${path}`, init);
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (!res.ok) throw new Error(await errorMessage(res));
  try {
    return (await res.json()) as T;
  } catch {
    throw new Error("The server sent a response this page could not read.");
  }
}

async function errorMessage(res: Response): Promise<string> {
  const body = await res.json().catch(() => null);
  const detail = typeof body?.detail === "string" ? body.detail : null;
  if (res.status === 429) {
    const wait = formatWait(Number(res.headers.get("retry-after")));
    return `${detail ?? "Too many questions right now."}${wait ? ` You can try again in ${wait}.` : ""}`;
  }
  if (res.status === 422) return "Questions must be between 3 and 500 characters.";
  if (res.status === 502 || res.status === 503) {
    return detail ?? "The service is temporarily unavailable. Please try again shortly.";
  }
  return `Something went wrong (HTTP ${res.status}). Please try again.`;
}

function formatWait(seconds: number): string | null {
  if (!Number.isFinite(seconds) || seconds <= 0) return null;
  const units: [number, string][] = [
    [3600, "hour"],
    [60, "minute"],
    [1, "second"],
  ];
  const [size, name] = units.find(([s]) => seconds >= s) ?? [1, "second"];
  const n = Math.ceil(seconds / size);
  return `${n} ${name}${n === 1 ? "" : "s"}`;
}

export function safeHref(url: string | undefined): string | undefined {
  return url && /^https?:\/\//i.test(url) ? url : undefined;
}
