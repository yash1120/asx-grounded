import { Fragment, type ReactNode } from "react";
import { safeHref, type Citation } from "@/lib/api";

const CHUNK_ID = /^[A-Za-z0-9_:\-.]+:\d+$/;
const CLOCK_TIME = /^\d{1,2}:\d{2}(:\d{2})?$/;
const NOT_FOUND = /^[\s*_]*NOT FOUND:[*_]*\s*/;

type Range = { start: number; end: number };

function CitationPill({ id, citation, company }: { id: string; citation?: Citation; company?: string }) {
  const page = citation?.page_num ? `p. ${citation.page_num}` : null;
  const label = [company, page, citation?.headline].filter(Boolean).join(" · ") || id;
  const href = safeHref(citation?.asx_page_url);
  const shape = "mx-0.5 inline-block max-w-[16rem] truncate rounded px-1.5 py-0.5 align-middle text-xs";

  if (!citation) {
    return (
      <span className={`${shape} bg-red-950 text-red-200`} title="This source was not among the retrieved excerpts">
        Unknown source: {id}
      </span>
    );
  }
  const title = [label, citation.verification_note, id].filter(Boolean).join("\n");
  const text = citation.verified ? label : `Support not confirmed: ${label}`;
  const tone = citation.verified ? "bg-zinc-800 text-zinc-100" : "bg-amber-950 text-amber-200";
  if (!href) {
    return (
      <span className={`${shape} ${tone}`} title={title}>
        {text}
      </span>
    );
  }
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      title={title}
      aria-label={`Cited source: ${text}. Opens the ASX announcement in a new tab.`}
      className={`${shape} ${tone} underline decoration-zinc-500 underline-offset-2 hover:bg-zinc-700`}
    >
      {text}
    </a>
  );
}

/** Whether the sentence containing answer[start, end) carries a citation to a known source. */
function hasCitation(answer: string, start: number, end: number, isKnown: (id: string) => boolean): boolean {
  let rest = answer.slice(end).split("\n", 1)[0];
  if (!/[.!?]$/.test(answer.slice(start, end))) {
    // The match stops mid-sentence: look through to the end of that sentence.
    const sentence = /^.*?(?:[.!?](?=\s|\[|$)|$)/.exec(rest)?.[0] ?? "";
    if (citedIds(sentence).some(isKnown)) return true;
    rest = rest.slice(sentence.length);
  }
  // Citations placed after the full stop belong to the sentence before them.
  return citedIds(/^(?:\s*\[[^[\]]+\])*/.exec(rest)?.[0] ?? "").some(isKnown);
}

function citedIds(text: string): string[] {
  return Array.from(text.matchAll(/\[([^[\]]+)\]/g)).flatMap((m) => m[1].split(",").map((id) => id.trim()));
}

/**
 * Where each uncited claim sits in the answer. Claims arrive in the order they appear.
 * The same words can also appear with a citation, so those occurrences are skipped.
 */
function locate(answer: string, claims: string[], isKnown: (id: string) => boolean): Range[] {
  const ranges: Range[] = [];
  let from = 0;
  for (const claim of claims) {
    // Prefer a hit that starts a sentence: the same words may end a longer one.
    let start = -1;
    for (let i = answer.indexOf(claim, from); i !== -1; i = answer.indexOf(claim, i + 1)) {
      if (hasCitation(answer, i, i + claim.length, isKnown)) continue;
      if (start === -1) start = i;
      if (/(^|\n|[.!?\]]\s)\s*$/.test(answer.slice(0, i))) {
        start = i;
        break;
      }
    }
    if (start === -1) continue;
    from = start + claim.length;
    ranges.push({ start, end: from });
  }
  return ranges;
}

/**
 * Answer text with each [chunk_id, ...] group replaced by citation pills, uncited
 * claims marked, and any "NOT FOUND:" line set apart. Notices above the text say when
 * claims are uncited or the answer was cut short.
 */
export function CitedAnswer({
  answer,
  citations,
  companies = {},
  uncited: uncitedClaims,
  truncated,
}: {
  answer: string;
  citations: Citation[];
  companies?: Record<string, string>;
  uncited?: string[] | null;
  truncated?: boolean | null;
}) {
  const uncited = uncitedClaims ?? [];
  const byId = new Map(citations.map((c) => [c.chunk_id, c]));
  const isCitation = (id: string) => byId.has(id) || (CHUNK_ID.test(id) && !CLOCK_TIME.test(id));
  const marks = locate(answer, uncited, (id) => byId.has(id));

  const withPills = (text: string): ReactNode =>
    text.split(/(\[[^[\]]+\])/g).map((part, i) => {
      const ids = part.startsWith("[")
        ? part
            .slice(1, -1)
            .split(",")
            .map((s) => s.trim())
        : [];
      // Other bracketed text, such as "[sic]" or "[10:30]", stays as written.
      if (!ids.length || !ids.every(isCitation)) return <Fragment key={i}>{part}</Fragment>;
      return ids.map((id) => (
        <CitationPill key={`${i}-${id}`} id={id} citation={byId.get(id)} company={companies[id]} />
      ));
    });

  const render = (start: number, end: number): ReactNode => {
    const out: ReactNode[] = [];
    let at = start;
    for (const m of marks) {
      const [s, e] = [Math.max(m.start, at), Math.min(m.end, end)];
      if (s >= e) continue;
      out.push(<Fragment key={at}>{withPills(answer.slice(at, s))}</Fragment>);
      out.push(
        <mark key={`m${s}`} className="bg-transparent text-inherit underline decoration-amber-400 decoration-dotted">
          {withPills(answer.slice(s, e))}
          <span className="ml-1 inline-block rounded bg-amber-950 px-1.5 py-0.5 align-middle text-xs text-amber-200">
            No source
          </span>
        </mark>,
      );
      at = e;
    }
    out.push(<Fragment key={at}>{withPills(answer.slice(at, end))}</Fragment>);
    return out;
  };

  const blocks: ReactNode[] = [];
  let textStart = 0;
  let lineStart = 0;
  const flush = (end: number) => {
    if (answer.slice(textStart, end).trim()) {
      blocks.push(
        <div key={textStart} className="whitespace-pre-wrap">
          {render(textStart, end)}
        </div>,
      );
    }
  };
  for (const line of answer.split("\n")) {
    const lineEnd = lineStart + line.length;
    const prefix = NOT_FOUND.exec(line);
    if (prefix) {
      flush(Math.max(textStart, lineStart - 1));
      blocks.push(
        <p key={`nf${lineStart}`} className="border-l-2 border-amber-600 pl-3 text-zinc-300">
          <span className="font-medium text-amber-200">Not found in the announcements:</span>{" "}
          {render(lineStart + prefix[0].length, lineEnd)}
        </p>,
      );
      textStart = lineEnd + 1;
    }
    lineStart = lineEnd + 1;
  }
  flush(answer.length);

  return (
    <div className="space-y-3 break-words">
      {truncated && <p className="text-amber-200">This answer reached the length limit and may be incomplete.</p>}
      {uncited.length > 0 && (
        <p className="text-amber-200">
          {uncited.length === 1 ? "One statement has" : `${uncited.length} statements have`} no source and{" "}
          {uncited.length === 1 ? "is" : "are"} marked below.
        </p>
      )}
      {blocks}
    </div>
  );
}
