import Comparison, {
  ComparisonView,
  type ComparisonResult,
} from "./Comparison";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  FlaskConical,
  Download,
  ArrowRight,
  Search,
  FileChartColumn,
} from "lucide-react";
import { API, api, post, type Dataset, type Report, type KB } from "./api";
import {
  Answer,
  Empty,
  EngineSelect,
  ErrorBox,
  Evidence,
  Loading,
  Modal,
  Status,
} from "./components";
import type { Workspace } from "./App";
function ReportView({ report }: { report: Report }) {
  const { t } = useTranslation();
  const [selected, setSelected] = useState("");
  const download = useMutation({
    mutationFn: async () => {
      const response = await fetch(
        `${API}/teaching/experiments/${report.id}/markdown`,
      );
      if (!response.ok) throw new Error(`Export failed (${response.status})`);
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = `${report.id}.md`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
  });
  return (
    <>
      <div className="report-meta">
        <Status value={report.status} />
        <span>{((report.elapsed_ms || 0) / 1000).toFixed(2)}s</span>
        <button
          className="secondary"
          disabled={download.isPending}
          onClick={() => download.mutate()}
        >
          <Download size={15} />
          {t("export")}
        </button>
      </div>
      {"cases" in report ? (
        <>
          <ErrorBox error={download.error} />
          <ComparisonView result={report as unknown as ComparisonResult} />
        </>
      ) : (
        <>
          <h2>{report.request.query}</h2>
          <ErrorBox error={report.error || download.error} />
          {report.answer && <Answer result={report} onEvidence={setSelected} />}
          <h3>{t("citations")}</h3>
          <Evidence
            matches={report.matches || []}
            selected={selected}
            onSelect={setSelected}
          />
          <details className="activity">
            <summary>{t("rawRecord")}</summary>
            <pre>{JSON.stringify(report, null, 2)}</pre>
          </details>
        </>
      )}
    </>
  );
}
export function Experiments({ kb, kbId, setKB, capabilities }: Workspace) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("search");
  const [engine, setEngine] = useState("single");
  const [filters, setFilters] = useState("{}");
  const [topK, setTopK] = useState(8);
  const [topN, setTopN] = useState(4);
  const [rerank, setRerank] = useState(true);
  const [size, setSize] = useState(800);
  const [overlap, setOverlap] = useState(100);
  const [docId, setDocId] = useState("");
  const [previewOpen, setPreviewOpen] = useState(false);
  const dataset = useQuery({
    queryKey: ["dataset"],
    queryFn: () => api<Dataset>("/teaching/dataset"),
  });
  const seed = useMutation({
    mutationFn: () =>
      post<{ knowledge_base: KB }>("/teaching/dataset/import", {
        chunking_config: { chunk_size: size, chunk_overlap: overlap },
      }),
    onSuccess: (data) => {
      setKB(data.knowledge_base.kb_id);
      void client.invalidateQueries({ queryKey: ["kbs"] });
    },
  });
  const preview = useMutation({
    mutationFn: () =>
      post("/teaching/preview", {
        document_id: docId || dataset.data?.documents[0]?.id,
        chunking_config: { chunk_size: size, chunk_overlap: overlap },
      }),
    onSuccess: () => setPreviewOpen(true),
  });
  const experiment = useMutation({
    mutationFn: () =>
      post<Report>("/teaching/experiments", {
        kb_id: kb?.kb_id || null,
        auto_intent: !kb,
        query,
        mode,
        orchestrator: engine,
        filters: JSON.parse(filters),
        top_k: topK,
        top_n: topN,
        rerank,
      }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["reports"] }),
  });
  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">02 / {t("experiments")}</span>
          <h1>{t("experimentsTitle")}</h1>
          <p>{t("experimentsDesc")}</p>
        </div>
        <span className="heading-symbol">
          <FlaskConical size={30} />
        </span>
      </div>
      <Comparison key={kbId} kbId={kbId} />
      <div className="research-grid">
        <section className="panel experiment-form">
          <h2>{t("experiments")}</h2>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              experiment.mutate();
            }}
          >
            <label>
              {t("question")}
              <textarea
                rows={4}
                required
                maxLength={4000}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <div className="question-chips">
              {dataset.data?.questions.slice(0, 3).map((q) => (
                <button
                  type="button"
                  key={q.query}
                  onClick={() => setQuery(q.query)}
                >
                  {q.query}
                </button>
              ))}
            </div>
            <label>
              {t("mode")}
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="search">{t("searchOnly")}</option>
                <option value="chat">{t("answer")}</option>
              </select>
            </label>
            {mode === "chat" && (
              <EngineSelect
                value={engine}
                onChange={setEngine}
                options={capabilities}
              />
            )}
            <div className="form-grid">
              <label>
                {t("candidates")}
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={topK}
                  onChange={(e) => setTopK(+e.target.value)}
                />
              </label>
              <label>
                {t("finalCount")}
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={topN}
                  onChange={(e) => setTopN(+e.target.value)}
                />
              </label>
            </div>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={rerank}
                onChange={(e) => setRerank(e.target.checked)}
              />
              {t("rerank")}
            </label>
            <details className="advanced">
              <summary>{t("advanced")}</summary>
              <label>
                {t("filters")}
                <textarea
                  className="code-input"
                  value={filters}
                  onChange={(e) => setFilters(e.target.value)}
                />
              </label>
            </details>
            <ErrorBox error={experiment.error} />
            <button
              className="primary full-width"
              disabled={experiment.isPending || !query.trim()}
            >
              {experiment.isPending ? t("running") : t("run")}
              <ArrowRight size={17} />
            </button>
            <p className="muted">{kb?.name || t("automatic")}</p>
          </form>
        </section>
        <section className="panel dataset-card">
          <span className="eyebrow">SANDBOX</span>
          <h2>{t("dataset")}</h2>
          <p>{dataset.data?.description}</p>
          <ErrorBox error={dataset.error || seed.error || preview.error} />
          <label>
            {t("documents")}
            <select
              value={docId || dataset.data?.documents[0]?.id || ""}
              onChange={(e) => setDocId(e.target.value)}
            >
              {dataset.data?.documents.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.title || d.filename || d.id}
                </option>
              ))}
            </select>
          </label>
          <details className="activity">
            <summary>{t("source")}</summary>
            <pre>
              {
                dataset.data?.documents.find(
                  (d) => d.id === (docId || dataset.data?.documents[0]?.id),
                )?.markdown
              }
            </pre>
          </details>
          <div className="form-grid">
            <label>
              {t("chunkSize")}
              <input
                type="number"
                min={1}
                value={size}
                onChange={(e) => setSize(+e.target.value)}
              />
            </label>
            <label>
              {t("overlap")}
              <input
                type="number"
                min={0}
                max={size - 1}
                value={overlap}
                onChange={(e) => setOverlap(+e.target.value)}
              />
            </label>
          </div>
          <div className="button-row">
            <button
              className="secondary"
              disabled={preview.isPending || !dataset.data}
              onClick={() => preview.mutate()}
            >
              {t("preview")}
            </button>
            <button
              className="primary"
              disabled={seed.isPending}
              onClick={() => seed.mutate()}
            >
              {t("importDataset")}
            </button>
          </div>
          {seed.isSuccess && <p className="success-note">{t("imported")}</p>}
        </section>
      </div>
      {experiment.isPending && <Loading />}
      {experiment.data && (
        <section className="panel report-content">
          <ReportView report={experiment.data} />
        </section>
      )}
      {previewOpen && (
        <Modal title={t("preview")} onClose={() => setPreviewOpen(false)}>
          <pre className="preview-json">
            {JSON.stringify(preview.data, null, 2)}
          </pre>
        </Modal>
      )}
    </div>
  );
}
export function Reports() {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState("");
  const reports = useQuery({
    queryKey: ["reports"],
    queryFn: () => api<Report[]>("/teaching/experiments"),
  });
  const report = useQuery({
    queryKey: ["report", selected],
    queryFn: () => api<Report>(`/teaching/experiments/${selected}`),
    enabled: !!selected,
  });
  const visible =
    reports.data?.filter((r) =>
      r.request.query.toLowerCase().includes(search.toLowerCase()),
    ) || [];
  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">03 / {t("reports")}</span>
          <h1>{t("reportsTitle")}</h1>
          <p>{t("reportsDesc")}</p>
        </div>
        <span className="heading-symbol">
          <FileChartColumn size={30} />
        </span>
      </div>
      <section className="panel">
        <div className="panel-toolbar">
          <h2>
            {t("reports")} <span className="count">{visible.length}</span>
          </h2>
          <label className="search">
            <Search size={16} />
            <input
              placeholder={t("searchReports")}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
        </div>
        <ErrorBox error={reports.error} />
        {reports.isPending ? (
          <Loading />
        ) : !visible.length ? (
          <Empty title={t("noReports")}>{t("noReportsDesc")}</Empty>
        ) : (
          <div className="report-list">
            {visible.map((r) => (
              <button
                className="report-row"
                key={r.id}
                onClick={() => setSelected(r.id)}
              >
                <span className="file-icon">
                  <FileChartColumn size={22} />
                </span>
                <span>
                  <strong>{r.request.query}</strong>
                  <small>
                    {new Date(r.created_at).toLocaleString()} ·{" "}
                    {r.request.orchestrator || "search"}
                  </small>
                </span>
                <Status value={r.status} />
                <span className="duration">
                  {(r.elapsed_ms / 1000).toFixed(2)}s
                </span>
                <ArrowRight size={17} />
              </button>
            ))}
          </div>
        )}
      </section>
      {selected && (
        <Modal title={t("details")} onClose={() => setSelected("")}>
          <ErrorBox error={report.error} />
          {report.isPending ? (
            <Loading />
          ) : (
            report.data && <ReportView report={report.data} />
          )}
        </Modal>
      )}
    </div>
  );
}
