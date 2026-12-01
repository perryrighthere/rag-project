import { useEffect, useRef, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertCircle,
  X,
  LoaderCircle,
  BookOpen,
  ArrowUpRight,
} from "lucide-react";
import Markdown from "react-markdown";
import type { Capability, Match, Result } from "./api";

export function ErrorBox({ error }: { error: unknown }) {
  return error ? (
    <div role="alert" className="error">
      <AlertCircle size={18} />
      {error instanceof Error ? error.message : String(error)}
    </div>
  ) : null;
}
export function Loading() {
  const { t } = useTranslation();
  return (
    <div className="loading" role="status">
      <LoaderCircle className="spin" size={20} />
      {t("loading")}
    </div>
  );
}
export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <BookOpen size={28} />
      </div>
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
export function Status({ value }: { value: string }) {
  const { t } = useTranslation();
  return (
    <span className={`status ${value}`}>
      <i />
      {t(value === "indexed" ? "indexedStatus" : value)}
    </span>
  );
}
export function Modal({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useTranslation();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <header>
        <h2>{title}</h2>
        <button
          className="icon-button"
          onClick={onClose}
          aria-label={t("close")}
        >
          <X size={20} />
        </button>
      </header>
      {children}
    </dialog>
  );
}
export function EngineSelect({
  value,
  onChange,
  options,
}: {
  value: string;
  onChange: (value: string) => void;
  options: Capability[];
}) {
  const { t } = useTranslation();
  return (
    <label>
      {t("engine")}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (
          <option
            key={o.id}
            value={o.id}
            disabled={!o.available}
            title={o.reason}
          >
            {o.label}
            {o.available ? "" : ` · ${t("runnerUnavailable")}`}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Evidence({
  matches,
  selected,
  onSelect,
}: {
  matches: Match[];
  selected?: string;
  onSelect?: (id: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="evidence-list">
      {matches.length === 0 && <p className="muted">{t("noEvidence")}</p>}
      {matches.map((m, i) => (
        <details
          className="evidence-card"
          key={m.chunk_id}
          open={selected === m.chunk_id || undefined}
        >
          <summary
            onClick={(e) => {
              if (onSelect) {
                e.preventDefault();
                onSelect(selected === m.chunk_id ? "" : m.chunk_id);
              }
            }}
          >
            <span className="source-number">
              {String(i + 1).padStart(2, "0")}
            </span>
            <span>
              {m.heading_path || m.chunk_id}
              <small>{m.source_uri || t("source")}</small>
            </span>
            <ArrowUpRight size={16} />
          </summary>
          <div className="evidence-body">
            <pre>{m.text}</pre>
            <div className="scores">
              <span>
                {t("vector")}: {m.score?.toFixed(3) ?? "—"}
              </span>
              <span>
                {t("rerankScore")}: {m.rerank_score?.toFixed(3) ?? "—"}
              </span>
            </div>
          </div>
        {m.document_id && <a href={`#/dataset?document=${encodeURIComponent(m.document_id)}&chunk=${encodeURIComponent(m.chunk_id)}`}>{t("sourceDocument")}</a>}
        </details>
      ))}
    </div>
  );
}
export function Answer({
  result,
  onEvidence,
}: {
  result: Result;
  onEvidence?: (id: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="markdown">
        <Markdown>{result.answer || ""}</Markdown>
      </div>
      <div className="citation-pills">
        {result.matches?.map((m, i) => (
          <button key={m.chunk_id} onClick={() => onEvidence?.(m.chunk_id)}>
            <BookOpen size={13} />
            {i + 1} · {m.heading_path || m.chunk_id.slice(-8)}
          </button>
        ))}
      </div>
      {result.rerank_error && <p className="warning">{result.rerank_error}</p>}
      {!!result.agent_trace?.length && (
        <details className="activity">
          <summary>
            {t("activity")} · {result.agent_trace.length}
          </summary>
          {result.agent_trace.map((step, i) => (
            <section key={i}>
              <strong>{step.role}</strong>
              <pre>{step.content}</pre>
            </section>
          ))}
        </details>
      )}
    </>
  );
}
