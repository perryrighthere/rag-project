import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { api, post, type Match } from "./api";
import { ErrorBox, Evidence } from "./components";
import { useTranslation } from "react-i18next";
type Item = {
  engine?: string;
  mode?: string;
  answer?: string;
  error?: string;
  document_recall?: number;
  citation_validity?: number;
  missing_facts?: string[];
  abstention_matches?: boolean;
  elapsed_ms?: number;
  retrieval_ms?: number;
  total_tokens?: number;
  events?: {
    stage: string;
    role?: string;
    tool?: string;
    model?: string;
    status?: string;
    content?: string;
    output?: string;
  }[];
  matches?: Match[];
};
export type ComparisonResult = {
  id: string;
  cases: { id: string; query: string; matches?: Match[]; variants: Item[] }[];
};
export function ComparisonView({ result }: { result: ComparisonResult }) {
  const { i18n } = useTranslation();
  const zh = i18n.language.startsWith("zh");
  const pct = (n?: number) => (n == null ? "—" : Math.round(n * 100) + "%");
  return (
    <>
      {result.cases.map((c) => (
        <section className="comparison-case" key={c.id}>
          <h3>{c.query}</h3>
          <div className="comparison-columns">
            {c.variants.map((v, i) => (
              <article key={i}>
                <strong>{v.engine || v.mode}</strong>
                <p>{v.error || v.answer}</p>
                <dl>
                  <dt>{zh ? "文档召回率" : "Document recall"}</dt>
                  <dd>{pct(v.document_recall)}</dd>
                  <dt>{zh ? "引用有效率" : "Valid citation IDs"}</dt>
                  <dd>{pct(v.citation_validity)}</dd>
                  <dt>{zh ? "耗时" : "Elapsed"}</dt>
                  <dd>{v.elapsed_ms ?? v.retrieval_ms ?? "—"} ms</dd>
                  <dt>Tokens</dt>
                  <dd>{v.total_tokens ?? "—"}</dd>
                  {v.missing_facts && (
                    <>
                      <dt>{zh ? "缺少的数值" : "Missing expected values"}</dt>
                      <dd>{v.missing_facts.join(", ") || "—"}</dd>
                      <dt>
                        {zh
                          ? "拒答判断符合预期"
                          : "Expected abstention behavior"}
                      </dt>
                      <dd>{v.abstention_matches == null ? "—" : v.abstention_matches ? (zh ? "是" : "Yes") : (zh ? "否" : "No")}</dd>
                    </>
                  )}
                </dl>
                <details>
                  <summary>
                    {zh ? "证据与执行记录" : "Evidence and execution"}
                  </summary>
                  <Evidence matches={v.matches || c.matches || []} />
                  {!!v.events?.length && (
                    <ol className="comparison-events">
                      {v.events.map((event, index) => (
                        <li key={index}>
                          <strong>
                            {event.role ||
                              event.tool ||
                              event.model ||
                              event.stage}
                          </strong>{" "}
                          · {event.status}
                          {(event.content || event.output) && (
                            <pre>{event.content || event.output}</pre>
                          )}
                        </li>
                      ))}
                    </ol>
                  )}
                </details>
              </article>
            ))}
          </div>
        </section>
      ))}
      <p>
        {zh
          ? "人工核验每个事实是否由引用片段支持，并检查计算和缺失证据。"
          : "Review whether each factual claim follows from its cited passage, whether calculations agree, and whether missing evidence is acknowledged."}
      </p>
    </>
  );
}
export default function Comparison({ kbId }: { kbId: string }) {
  const { i18n } = useTranslation();
  const zh = i18n.language.startsWith("zh");
  const client = useQueryClient();
  const [id, setId] = useState("");
  const [kind, setKind] = useState("generation");
  const questions = useQuery({
    queryKey: ["evaluation-questions", kbId],
    queryFn: () =>
      api<{ id: string; query: string }[]>(
        `/teaching/comparisons/questions/${kbId}`,
      ),
    enabled: !!kbId,
  });
  const run = useMutation({
    mutationFn: () =>
      post<ComparisonResult>("/teaching/comparisons", {
        kb_id: kbId,
        kind,
        question_ids: id === "all" ? [] : [id || questions.data![0].id],
      }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["reports"] }),
  });
  if (!questions.data?.length) return null;
  return (
    <details className="panel comparison">
      <summary>{zh ? "对比运行结果" : "Compare runs"}</summary>
      <label>
        {zh ? "问题" : "Question"}
        <select
          value={id || questions.data[0].id}
          onChange={(e) => setId(e.target.value)}
        >
          {questions.data.map((q) => (
            <option key={q.id} value={q.id}>
              {q.query}
            </option>
          ))}
          <option value="all">
            {zh ? "全部问题" : "All labeled questions"}
          </option>
        </select>
      </label>
      <select value={kind} onChange={(e) => setKind(e.target.value)}>
        <option value="generation">
          {zh ? "比较智能体（共享证据）" : "Compare engines on shared evidence"}
        </option>
        <option value="retrieval">
          {zh ? "比较稠密和混合检索" : "Compare dense and hybrid retrieval"}
        </option>
      </select>
      <button disabled={run.isPending} onClick={() => run.mutate()}>
        {run.isPending ? "…" : zh ? "运行模型对比" : "Run live comparison"}
      </button>
      <ErrorBox error={run.error} />
      {run.data && <ComparisonView result={run.data} />}
    </details>
  );
}
