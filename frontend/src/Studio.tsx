import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  Play,
  Square,
  ArrowUpRight,
  Sparkles,
  Code2,
  Network,
} from "lucide-react";
import { Link } from "react-router-dom";
import { api, post, active, type Conversation, type Run } from "./api";
import type { Demo, Scenario } from "./showcaseTypes";
import type { Workspace } from "./App";
import { Answer, EngineSelect, ErrorBox, Evidence, Status } from "./components";
import AgentFlow from "./AgentFlow";
import { useLiveRun } from "./useLiveRun";

export default function Studio({ kb, capabilities }: Workspace) {
  const { t, i18n } = useTranslation();
  const client = useQueryClient();
  const demo = useQuery({
    queryKey: ["demo"],
    queryFn: () => api<Demo>("/demo"),
  });
  const collection = demo.data?.collections?.find((c) => c.kb_id === kb?.kb_id);
  const [query, setQuery] = useState("");
  const [engine, setEngine] = useState("langgraph_multi");
  const [filters, setFilters] = useState("{}");
  const [scenario, setScenario] = useState("");
  const [all, showAll] = useState(false);
  const [runId, setRunId] = useState("");
  const [evidence, showEvidence] = useState(false);
  const requestId = useRef(crypto.randomUUID());
  const pendingConversation = useRef<Conversation | null>(null);
  const run = useLiveRun(runId);
  const busy = !!run.data && active(run.data.status);
  const blocked = [
    "resetting",
    "cleanup",
    "cleanup_failed",
    "indexing",
  ].includes(demo.data?.phase || "");
  const available = capabilities.find((c) => c.id === engine);
  useEffect(() => {
    setScenario("");
    setQuery("");
    setFilters("{}");
    showAll(false);
  }, [kb?.kb_id]);
  function choose(item: Scenario) {
    setScenario(item.id);
    setQuery(item.query);
    setEngine(item.orchestrator);
    setFilters(JSON.stringify(item.filters, null, 2));
    requestId.current = crypto.randomUUID();
    pendingConversation.current = null;
  }
  const start = useMutation({
    mutationFn: async () => {
      const parsed = JSON.parse(filters);
      if (!parsed || Array.isArray(parsed) || typeof parsed !== "object")
        throw new Error(t("invalidFilters"));
      const conversation =
        pendingConversation.current ||
        (await post<Conversation>("/conversations", {
          kb_id: kb?.kb_id,
          title: query.slice(0, 80),
        }));
      pendingConversation.current = conversation;
      return post<Run>(`/conversations/${conversation.id}/messages`, {
        query,
        filters: parsed,
        orchestrator: engine,
        top_k: 20,
        top_n: 8,
        client_message_id: requestId.current,
      });
    },
    onSuccess: (r) => {
      client.setQueryData(["run", r.id], r);
      setRunId(r.id);
      showEvidence(false);
      pendingConversation.current = null;
      requestId.current = crypto.randomUUID();
      void client.invalidateQueries({ queryKey: ["conversations"] });
    },
  });
  const stop = useMutation({
    mutationFn: () => post<Run>(`/runs/${runId}/cancel`),
    onSuccess: (r) => client.setQueryData(["run", r.id], r),
  });
  const route = run.data?.events?.find(e=>e.stage==="routing");
  const shownEngine = route?.role || run.data?.request.orchestrator || engine;
  return (
    <div className="page showcase-page studio-page">
      <header className="showcase-heading">
        <div>
          <span className="eyebrow">{t("studioEyebrow")}</span>
          <h1>{t("studioTitle")}</h1>
          <p>{t("studioDesc")}</p>
        </div>
        <span className="studio-mark">
          <Network size={31} />
        </span>
      </header>
      <section className="scenario-section">
        <div className="section-heading">
          <div>
            <h2>{t("guidedScenarios")}</h2>
            <small>
              {collection
                ? i18n.language === "en"
                  ? collection.title_en
                  : collection.title
                : kb?.name || t("selectKB")}
            </small>
          </div>
          <Link to="/dataset">
            {t("exploreDataset")} <ArrowUpRight size={14} />
          </Link>
        </div>
        <div className="scenario-grid">
          {(all
            ? collection?.questions
            : collection?.questions
                ?.slice()
                .sort(
                  (a, b) =>
                    Number(b.orchestrator === "langgraph_pi") -
                    Number(a.orchestrator === "langgraph_pi"),
                )
                .slice(0, 3)
          )?.map((item) => (
            <button
              key={item.id}
              className={`scenario-card ${scenario === item.id ? "selected" : ""}`}
              disabled={busy || start.isPending}
              onClick={() => choose(item)}
            >
              <span className="scenario-engine">
                {item.orchestrator === "langgraph_pi" ? (
                  <Code2 size={16} />
                ) : (
                  <Sparkles size={16} />
                )}
                {item.orchestrator === "langgraph_pi"
                  ? "MULTI-AGENT + PI"
                  : item.orchestrator === "single"
                    ? "SINGLE AGENT"
                    : "MULTI-AGENT"}
              </span>
              <strong>
                {i18n.language === "en" ? item.title_en : item.title}
              </strong>
              <p>{item.query}</p>
              <ArrowUpRight size={16} />
            </button>
          ))}
        </div>
        {!!collection?.questions?.length && collection.questions.length > 3 && (
          <button className="text-button" onClick={() => showAll(!all)}>
            {t(all ? "fewerScenarios" : "allScenarios")} (
            {collection.questions.length})
          </button>
        )}
      </section>
      <section className="studio-composer">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (query.trim() && !busy) start.mutate();
          }}
        >
          <label className="eyebrow" htmlFor="studio-query">
            {t("yourQuestion")}
          </label>
          <textarea
            id="studio-query"
            placeholder={t("question")}
            value={query}
            maxLength={4000}
            disabled={busy || start.isPending}
            onChange={(e) => {
              setQuery(e.target.value);
              setScenario("");
              requestId.current = crypto.randomUUID();
              pendingConversation.current = null;
            }}
          />
          <div className="studio-composer-footer">
            <EngineSelect
              value={engine}
              onChange={(value) => {
                setEngine(value);
                requestId.current = crypto.randomUUID();
                pendingConversation.current = null;
              }}
              options={capabilities}
            />
            {busy ? (
              <button
                type="button"
                onClick={() => stop.mutate()}
                disabled={stop.isPending}
              >
                <Square size={15} />
                {t("stop")}
              </button>
            ) : (
              <button
                className="primary"
                disabled={
                  start.isPending ||
                  blocked ||
                  !kb ||
                  !query.trim() ||
                  !available?.available
                }
              >
                <Play size={15} />
                {t("launchAgents")}
              </button>
            )}
          </div>
          <details className="studio-filters">
            <summary>{t("filters")}</summary>
            <textarea
              aria-label={t("filters")}
              value={filters}
              disabled={busy || start.isPending}
              onChange={(e) => {
                setFilters(e.target.value);
                requestId.current = crypto.randomUUID();
                pendingConversation.current = null;
              }}
            />
          </details>
        </form>
        <ErrorBox error={start.error || run.error || stop.error} />
        {available && !available.available && (
          <p className="availability-note">
            {available.reason || t("runnerUnavailable")}
          </p>
        )}
        {!kb && <p className="muted">{t("selectKB")}</p>}
      </section>
      {run.data && (
        <div className="run-caption">
          <span>{run.data.request.query}</span>
          <Status value={run.data.status} />
        </div>
      )}
      {route && <p role="status">{route.role} · {route.content}</p>}
      <AgentFlow key={runId || engine} run={run.data} engine={shownEngine} />
      {run.data?.error && <ErrorBox error={run.data.error} />}
      {run.data?.status === "succeeded" && run.data.result && (
        <section className="studio-answer panel">
          <span className="eyebrow">{t("verifiedAnswer")}</span>
          <Answer
            result={run.data.result}
            onEvidence={() => showEvidence(true)}
          />
          {evidence && <Evidence matches={run.data.result.matches || []} />}
        </section>
      )}
    </div>
  );
}
