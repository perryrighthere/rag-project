import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  FileText,
  Layers,
  Search,
  ArrowUpRight,
  Hash,
  Database,
  ChevronRight,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, type Doc } from "./api";
import type { Chunk } from "./showcaseTypes";
import type { Workspace } from "./App";
import { ErrorBox, Loading, Status } from "./components";

export default function Dataset({ kb }: Workspace) {
  const { t } = useTranslation();
  const [params, setParams] = useSearchParams();
  const [search, setSearch] = useState("");
  const [chunkSearch, setChunkSearch] = useState("");
  const [selected, setSelected] = useState("");
  const [tab, setTab] = useState("chunks");
  const documents = useQuery({
    queryKey: ["documents", kb?.kb_id],
    queryFn: () => api<Doc[]>(`/knowledge-bases/${kb!.kb_id}/documents`),
    enabled: !!kb,
    refetchInterval: (q) =>
      q.state.data?.some((d) =>
        ["parsing", "chunking", "embedding"].includes(d.status),
      )
        ? 2000
        : false,
  });
  const docs = documents.data || [];
  const doc =
    docs.find((d) => d.document_id === params.get("document")) || docs[0];
  const chunks = useQuery({
    queryKey: ["chunks", doc?.document_id, doc?.status],
    queryFn: () =>
      api<{ chunks: Chunk[] }>(`/documents/${doc!.document_id}/chunks`),
    enabled: !!doc,
  });
  const visibleChunks = (chunks.data?.chunks || []).filter((c) =>
    `${c.heading_path} ${c.text}`
      .toLowerCase()
      .includes(chunkSearch.toLowerCase()),
  );
  const chunk =
    visibleChunks.find((c) => c.chunk_id === selected) || visibleChunks[0];
  const source = useQuery({
    queryKey: ["document", doc?.document_id],
    queryFn: () => api<Doc>(`/documents/${doc!.document_id}`),
    enabled: !!doc && tab === "source",
  });
  return (
    <div className="page showcase-page">
      <header className="showcase-heading">
        <div>
          <span className="eyebrow">{t("datasetEyebrow")}</span>
          <h1>{t("datasetTitle")}</h1>
          <p>{t("datasetDesc")}</p>
        </div>
        <Link className="button-link" to="/studio">
          {t("agentStudio")} <ArrowUpRight size={16} />
        </Link>
      </header>
      <div className="dataset-summary">
        <span>
          <FileText size={18} />
          <strong>{docs.length}</strong>
          {t("documents")}
        </span>
        <span>
          <Layers size={18} />
          <strong>{docs.reduce((n, d) => n + d.chunk_count, 0)}</strong>
          {t("chunks")}
        </span>
        <span>
          <Database size={18} />
          <strong>{docs.filter((d) => d.status === "indexed").length}</strong>
          {t("indexed")}
        </span>
      </div>
      <ErrorBox error={documents.error || chunks.error || source.error} />
      {!kb ? (
        <div className="panel empty-state">{t("selectKB")}</div>
      ) : documents.isLoading ? (
        <Loading />
      ) : !docs.length ? (
        <div className="panel empty-state">{t("noDocs")}</div>
      ) : (
        <div className="dataset-browser">
          <aside className="source-list">
            <div className="source-list-heading">
              <span className="eyebrow">{t("sources")}</span>
              <small>{docs.length}</small>
            </div>
            <label className="search-field">
              <Search size={15} />
              <input
                aria-label={t("searchDocs")}
                placeholder={t("searchDocs")}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </label>
            <div className="source-list-items">
              {docs
                .filter((d) =>
                  d.filename.toLowerCase().includes(search.toLowerCase()),
                )
                .map((d, i) => (
                  <button
                    className={`source-choice ${doc?.document_id === d.document_id ? "selected" : ""}`}
                    key={d.document_id}
                    onClick={() => {
                      setParams({ document: d.document_id });
                      setSelected("");
                      setChunkSearch("");
                    }}
                  >
                    <span className="source-number">
                      {String(i + 1).padStart(2, "0")}
                    </span>
                    <span>
                      <strong>{d.filename}</strong>
                      <small>
                        {d.chunk_count} {t("chunks")} ·{" "}
                        {t(d.status === "indexed" ? "indexedStatus" : d.status)}
                      </small>
                    </span>
                    <ChevronRight size={14} />
                  </button>
                ))}
            </div>
          </aside>
          <section className="document-inspector">
            <header className="document-heading">
              <FileText size={23} />
              <div>
                <h2>{doc?.filename}</h2>
                <div className="metadata-chips">
                  {Object.entries(doc?.metadata || {}).map(([key, value]) => (
                    <span key={key} title={key}>
                      {key}: {String(value)}
                    </span>
                  ))}
                </div>
              </div>
              <Status value={doc?.status || "parsed"} />
            </header>
            <div
              className="inspector-tabs"
              role="tablist"
              aria-label={t("inspect")}
            >
              <button
                role="tab"
                aria-selected={tab === "chunks"}
                onClick={() => setTab("chunks")}
              >
                <Layers size={15} />
                {t("chunks")}
              </button>
              <button
                role="tab"
                aria-selected={tab === "source"}
                onClick={() => setTab("source")}
              >
                <FileText size={15} />
                {t("sourceDocument")}
              </button>
              <small>
                {kb.chunking_config.chunk_size} /{" "}
                {kb.chunking_config.chunk_overlap} {t("sizeOverlap")}
              </small>
            </div>
            {tab === "source" ? (
              <div className="source-markdown">
                {source.data?.parsed_document?.parser && <aside className="parser-provenance"><strong>{t("extractionInfo")} · {source.data.parsed_document.parser}</strong><span>{source.data.parsed_document.parse_options?.extractor}</span>{source.data.parsed_document.parse_options?.fallback_reason && <small>{source.data.parsed_document.parse_options.fallback_reason === "mineru_not_configured" ? "MinerU not configured · local extraction" : "MinerU unavailable · local extraction"}</small>}{source.data.parsed_document.parse_options?.warnings?.map(w => <p key={w}>{w}</p>)}</aside>}
                {source.isLoading ? (
                  <Loading />
                ) : (
                  <ReactMarkdown skipHtml remarkPlugins={[remarkGfm]}>
                    {source.data?.parsed_document?.markdown_text ||
                      t("sourceNotParsed")}
                  </ReactMarkdown>
                )}
              </div>
            ) : (
              <>
                <div className="chunk-search">
                  <label className="search-field">
                    <Search size={15} />
                    <input
                      aria-label={t("searchChunks")}
                      placeholder={t("searchChunks")}
                      value={chunkSearch}
                      onChange={(e) => setChunkSearch(e.target.value)}
                    />
                  </label>
                  <small>
                    {visibleChunks.length} {t("chunks")}
                  </small>
                </div>
                {chunks.isLoading ? (
                  <Loading />
                ) : !chunk ? (
                  <p className="empty-state">{t("noChunks")}</p>
                ) : (
                  <div className="chunk-workspace">
                    <div className="chunk-list">
                      {visibleChunks.map((c) => (
                        <button
                          key={c.chunk_id}
                          className={`chunk-choice ${chunk.chunk_id === c.chunk_id ? "selected" : ""}`}
                          onClick={() => setSelected(c.chunk_id)}
                        >
                          <span>
                            <Hash size={13} />
                            {String(c.chunk_index + 1).padStart(2, "0")}
                            <small>
                              {c.text.length} {t("characters")}
                            </small>
                          </span>
                          <strong>
                            {c.heading_path || t("untitledSection")}
                          </strong>
                          <p>{c.text.slice(0, 125)}</p>
                        </button>
                      ))}
                    </div>
                    <article className="chunk-detail">
                      <div className="chunk-detail-label">
                        <span className="eyebrow">
                          {t("exactChunk")}{" "}
                          {String(chunk.chunk_index + 1).padStart(2, "0")}
                        </span>
                        <small>
                          {chunk.page_start
                            ? `${t("page")} ${chunk.page_start}${chunk.page_end && chunk.page_end !== chunk.page_start ? `–${chunk.page_end}` : ""}`
                            : t("noPage")}
                        </small>
                      </div>
                      <h3>{chunk.heading_path || t("untitledSection")}</h3>
                      <pre className="chunk-text">{chunk.text}</pre>
                      <dl className="chunk-provenance">
                        <dt>{t("chunkID")}</dt>
                        <dd>{chunk.chunk_id}</dd>
                        <dt>{t("source")}</dt>
                        <dd>{chunk.source_uri || "—"}</dd>
                        <dt>{t("embeddingModel")}</dt>
                        <dd>
                          {chunk.embedding_model
                            ? `${chunk.embedding_model} · ${chunk.embedding_dim}`
                            : t("notEmbedded")}
                        </dd>
                      </dl>
                    </article>
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
