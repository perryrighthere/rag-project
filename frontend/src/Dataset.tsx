import { useEffect, useMemo, useState } from "react";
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
import { API, api, type Doc } from "./api";
import type { Chunk } from "./showcaseTypes";
import type { Workspace } from "./App";
import { ErrorBox, Loading, Status } from "./components";

export default function Dataset({ kb, setKB }: Workspace) {
  const { t } = useTranslation();
  const [params, setParams] = useSearchParams();
  const [search, setSearch] = useState("");
  const [chunkSearch, setChunkSearch] = useState("");
  const [docOffset, setDocOffset] = useState(0);
  const [chunkOffset, setChunkOffset] = useState(0);
  const requestedDoc = params.get("document") || "";
  const anchor = params.get("chunk") || "";
  const [tab, setTab] = useState("chunks");
  const documents = useQuery({
    queryKey: ["documents", kb?.kb_id, "page", search, docOffset, requestedDoc],
    queryFn: () =>
      api<{
        documents: Doc[];
        total: number;
        offset: number;
        indexed: number;
        chunk_count: number;
      }>(
        `/knowledge-bases/${kb!.kb_id}/documents/page?offset=${docOffset}&q=${encodeURIComponent(search)}&anchor=${encodeURIComponent(requestedDoc)}`,
      ),
    placeholderData: (old, previous) =>
      previous?.queryKey[1] === kb?.kb_id ? old : undefined,
    enabled: !!kb,
    refetchInterval: (q) =>
      q.state.data?.documents.some((d) =>
        ["parsing", "chunking", "embedding"].includes(d.status),
      )
        ? 2000
        : false,
  });
  const docs = documents.data?.documents || [];
  const doc = requestedDoc
    ? docs.find((d) => d.document_id === requestedDoc)
    : docs[0];
  const target = useQuery({
    queryKey: ["document-location", requestedDoc],
    queryFn: () =>
      api<{ kb_id: string }>(
        `/documents/${encodeURIComponent(requestedDoc)}/location`,
      ),
    enabled:
      !!requestedDoc &&
      !!documents.data &&
      !documents.isPlaceholderData &&
      !doc &&
      !search,
    retry: false,
  });
  useEffect(() => {
    if (target.data && !doc && !search && kb?.kb_id !== target.data.kb_id)
      setKB(target.data.kb_id);
  }, [target.data, doc, search, kb?.kb_id, setKB]);
  const chunks = useQuery({
    queryKey: [
      "chunks",
      doc?.document_id,
      doc?.status,
      chunkSearch,
      chunkOffset,
      anchor,
    ],
    queryFn: () =>
      api<{ chunks: Chunk[]; total: number; offset: number }>(
        `/documents/${doc!.document_id}/chunks/page?offset=${chunkOffset}&q=${encodeURIComponent(chunkSearch)}${anchor ? "&anchor=" + encodeURIComponent(anchor) : ""}`,
      ),
    placeholderData: (old, previous) =>
      previous?.queryKey[1] === doc?.document_id ? old : undefined,
    enabled: !!doc,
  });
  const visibleChunks = chunks.data?.chunks || [];
  const chunk =
    visibleChunks.find((c) => c.chunk_id === anchor) || visibleChunks[0];
  const source = useQuery({
    queryKey: ["document", doc?.document_id],
    queryFn: () => api<Doc>(`/documents/${doc!.document_id}`),
    enabled: !!doc && tab === "source",
  });
  const markdown = source.data?.parsed_document?.markdown_text;
  const text = useMemo(() => Array.from(markdown || ""), [markdown]);
  const start = chunk?.metadata.source_start;
  const end = chunk?.metadata.source_end;
  const passage =
    typeof start === "number" && typeof end === "number"
      ? text.slice(start, end).join("")
      : "";
  const located =
    passage &&
    chunk?.text.includes(passage) &&
    typeof start === "number" &&
    typeof end === "number";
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
          <strong>{documents.data?.total || 0}</strong>
          {t("documents")}
        </span>
        <span>
          <Layers size={18} />
          <strong>{documents.data?.chunk_count || 0}</strong>
          {t("chunks")}
        </span>
        <span>
          <Database size={18} />
          <strong>{documents.data?.indexed || 0}</strong>
          {t("indexed")}
        </span>
      </div>
      <ErrorBox
        error={documents.error || chunks.error || source.error || target.error}
      />
      {!kb ? (
        <div className="panel empty-state">{t("selectKB")}</div>
      ) : documents.isLoading ? (
        <Loading />
      ) : !docs.length && !search ? (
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
                onChange={(e) => {
                  setParams({});
                  setDocOffset(0);
                  setSearch(e.target.value);
                }}
              />
            </label>
            {(documents.data?.total || 0) > 40 && (
              <div>
                <button
                  disabled={!documents.data?.offset}
                  onClick={() => {
                    setParams({});
                    setDocOffset(documents.data!.offset - 40);
                  }}
                >
                  ←
                </button>{" "}
                {documents.data!.offset + 1} / {documents.data?.total}{" "}
                <button
                  disabled={
                    documents.data!.offset + 40 >= documents.data!.total
                  }
                  onClick={() => {
                    setParams({});
                    setDocOffset(documents.data!.offset + 40);
                  }}
                >
                  →
                </button>
              </div>
            )}
            <div className="source-list-items">
              {docs.map((d, i) => (
                <button
                  className={`source-choice ${doc?.document_id === d.document_id ? "selected" : ""}`}
                  key={d.document_id}
                  onClick={() => {
                    setParams({ document: d.document_id });
                    setChunkOffset(0);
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
          {doc && (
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
                  <a
                    href={`${API}/documents/${doc.document_id}/original`}
                    download
                  >
                    {t("downloadOriginal")}
                  </a>
                  {/\.(pdf|md|markdown|txt|csv|tsv|json)$/i.test(
                    doc.filename,
                  ) && (
                    <a
                      className="original-preview"
                      href={`${API}/documents/${doc.document_id}/original?preview=true`}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      {t("previewOriginal")}
                    </a>
                  )}
                  {chunk && (
                    <details open={!!anchor}>
                      <summary>{t("exactChunk")}</summary>
                      <p className="source-excerpt">
                        {located &&
                          text.slice(Math.max(0, start - 100), start).join("")}
                        <mark>{located ? passage : chunk.text}</mark>
                        {located && text.slice(end, end + 100).join("")}
                      </p>
                    </details>
                  )}
                  {source.data?.parsed_document?.parser && (
                    <aside className="parser-provenance">
                      <strong>
                        {t("extractionInfo")} ·{" "}
                        {source.data.parsed_document.parser}
                      </strong>
                      <span>
                        {source.data.parsed_document.parse_options?.extractor}
                      </span>
                      {source.data.parsed_document.parse_options
                        ?.fallback_reason && (
                        <small>
                          {source.data.parsed_document.parse_options
                            .fallback_reason === "mineru_not_configured"
                            ? "MinerU not configured · local extraction"
                            : "MinerU unavailable · local extraction"}
                        </small>
                      )}
                      {source.data.parsed_document.parse_options?.warnings?.map(
                        (w) => <p key={w}>{w}</p>,
                      )}
                    </aside>
                  )}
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
                        onChange={(e) => {
                          setParams({ document: doc.document_id });
                          setChunkOffset(0);
                          setChunkSearch(e.target.value);
                        }}
                      />
                    </label>
                    <small>
                      {chunks.data?.total} {t("chunks")}
                      {(chunks.data?.total || 0) > 40 &&
                        [-40, 40].map((delta) => (
                          <button
                            key={delta}
                            disabled={
                              delta < 0
                                ? !chunks.data?.offset
                                : chunks.data!.offset + 40 >= chunks.data!.total
                            }
                            onClick={() => {
                              setParams({ document: doc.document_id });
                              setChunkOffset(chunks.data!.offset + delta);
                            }}
                          >
                            {delta < 0 ? "←" : "→"}
                          </button>
                        ))}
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
                            onClick={() => {
                              setParams({
                                document: doc.document_id,
                                chunk: c.chunk_id,
                              });
                            }}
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
          )}
        </div>
      )}
    </div>
  );
}
