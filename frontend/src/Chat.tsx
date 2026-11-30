import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  ArrowUp,
  Plus,
  Sparkles,
  BookOpen,
  X,
  Square,
  MessageCircle,
  Trash2,
} from "lucide-react";
import {
  api,
  post,
  active,
  type Conversation,
  type Run,
  type Result,
} from "./api";
import { Answer, EngineSelect, ErrorBox, Evidence, Status } from "./components";
import AgentFlow from "./AgentFlow";
import { useLiveRun } from "./useLiveRun";
import type { Workspace } from "./App";
export default function Chat({ kb, kbId, setKB, capabilities }: Workspace) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const [conversationId, setConversation] = useState("");
  const [showHistory, setHistory] = useState(false);
  const [question, setQuestion] = useState("");
  const [engine, setEngine] = useState("single");
  const [filters, setFilters] = useState("{}");
  const [selected, setSelected] = useState("");
  const [evidence, setEvidence] = useState<Result | null>(null);
  const [runId, setRunId] = useState("");
  const bottom = useRef<HTMLDivElement>(null);
  const previousKB = useRef(kbId);
  const messageId = useRef(crypto.randomUUID());
  const conversations = useQuery({
    queryKey: ["conversations"],
    queryFn: () => api<Conversation[]>("/conversations"),
  });
  const conversation = useQuery({
    queryKey: ["conversation", conversationId],
    queryFn: () => api<Conversation>(`/conversations/${conversationId}`),
    enabled: !!conversationId,
  });
  useEffect(() => {
    if (
      conversation.data?.kb_id &&
      conversation.data.kb_id !== previousKB.current
    ) {
      previousKB.current = conversation.data.kb_id;
      setKB(conversation.data.kb_id);
    }
  }, [conversation.data?.kb_id]);
  const currentId = runId || conversation.data?.active_run_id || "";
  const running = useLiveRun(currentId);
  useEffect(() => {
    if (previousKB.current !== kbId) {
      previousKB.current = kbId;
      setConversation("");
      setRunId("");
      setEvidence(null);
    }
  }, [kbId]);
  useEffect(() => {
    if (running.data && !active(running.data.status)) {
      void client.invalidateQueries({
        queryKey: ["conversation", conversationId],
      });
      void client.invalidateQueries({ queryKey: ["conversations"] });
    }
  }, [running.data?.status, conversationId, client]);
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [conversation.data?.runs?.length, running.data?.status]);
  const send = useMutation({
    mutationFn: async () => {
      const parsedFilters = JSON.parse(filters);
      let id = conversationId;
      if (!id) {
        const created = await post<Conversation>("/conversations", {
          kb_id: kb?.kb_id || null,
          title: question.slice(0, 80),
        });
        id = created.id;
        setConversation(id);
      }
      return post<Run>(`/conversations/${id}/messages`, {
        query: question,
        client_message_id: messageId.current,
        orchestrator: engine,
        filters: parsedFilters,
      });
    },
    onSuccess: (run) => {
      setRunId(run.id);
      setQuestion("");
      messageId.current = crypto.randomUUID();
      void client.invalidateQueries({ queryKey: ["conversation"] });
      void client.invalidateQueries({ queryKey: ["conversations"] });
    },
  });
  const cancel = useMutation({
    mutationFn: () => post(`/runs/${currentId}/cancel`),
    onSuccess: () => client.invalidateQueries({ queryKey: ["run", currentId] }),
  });
  const remove = useMutation({
    mutationFn: (id: string) =>
      api(`/conversations/${id}`, { method: "DELETE" }),
    onSuccess: () => {
      setConversation("");
      setRunId("");
      void client.invalidateQueries({ queryKey: ["conversations"] });
    },
  });
  const isBusy =
    send.isPending ||
    !!(running.data && active(running.data.status)) ||
    !!conversation.data?.active_run_id;
  const runs = [...(conversation.data?.runs || [])];
  if (running.data) {
    const index = runs.findIndex((r) => r.id === running.data.id);
    if (index >= 0) runs[index] = running.data;
    else runs.push(running.data);
  }
  function openConversation(c: Conversation) {
    previousKB.current = c.kb_id || "";
    setKB(c.kb_id || "");
    setConversation(c.id);
    setRunId(c.active_run_id || "");
    setEvidence(null);
    setHistory(false);
  }
  return (
    <div className="chat-layout">
      <aside
        className={`conversation-sidebar ${showHistory ? "mobile-open" : ""}`}
      >
        <button
          className="secondary new-chat"
          onClick={() => {
            setConversation("");
            setRunId("");
            setEvidence(null);
          }}
        >
          <Plus size={17} />
          {t("newChat")}
        </button>
        <span className="eyebrow">{t("history")}</span>
        {!conversations.data?.length && (
          <p className="muted">{t("emptyHistory")}</p>
        )}
        {conversations.data?.map((c) => (
          <div
            className={`conversation-item ${conversationId === c.id ? "selected" : ""}`}
            key={c.id}
          >
            <button onClick={() => openConversation(c)}>
              <MessageCircle size={16} />
              <span>{c.title}</span>
            </button>
            <button
              className="icon-button"
              aria-label={`${t("delete")} ${c.title}`}
              disabled={!!c.active_run_id}
              onClick={() => {
                if (confirm(t("confirmDelete"))) remove.mutate(c.id);
              }}
            >
              <Trash2 size={13} />
            </button>
          </div>
        ))}
        <ErrorBox error={conversations.error || remove.error} />
      </aside>
      <section className="chat-main">
        <div className="chat-toolbar">
          <button
            className="icon-button mobile-history"
            aria-label={t("history")}
            onClick={() => setHistory(!showHistory)}
          >
            <MessageCircle size={17} />
          </button>
          <span>
            <i className="status-dot" />
            {kb?.name || t("automatic")}
          </span>
          <EngineSelect
            value={engine}
            onChange={setEngine}
            options={capabilities}
          />
        </div>
        <div className="chat-messages">
          {!runs.length && (
            <div className="chat-welcome">
              <div className="welcome-symbol">
                <Sparkles size={32} />
              </div>
              <span className="eyebrow">{t("grounded")}</span>
              <h1>{t("chatTitle")}</h1>
              <p>{t("chatDesc")}</p>
              <button
                className="suggestion"
                onClick={() => setQuestion(t("questionSample"))}
              >
                <BookOpen size={18} />
                {t("questionSample")}
                <ArrowUp size={16} />
              </button>
            </div>
          )}
          {runs.map((run) => (
            <div className="exchange" key={run.id}>
              <div className="user-message">{run.request.query}</div>
              <article className="assistant-message">
                <span className="assistant-avatar">
                  <Sparkles size={17} />
                </span>
                <div className="answer-body">
                  <div className="answer-label">
                    RAG <span>{t("grounded")}</span>
                  </div>
                  {run.status === "succeeded" && run.result ? (
                    <Answer
                      result={run.result}
                      onEvidence={(id) => {
                        setEvidence(run.result!);
                        setSelected(id);
                      }}
                    />
                  ) : active(run.status) ? (
                    <>
                      <p className="thinking">
                        <span className="pulse" />
                        {t("thinking")}
                      </p>
                    </>
                  ) : (
                    <>
                      <Status value={run.status} />
                      <ErrorBox error={run.error} />
                      <button
                        onClick={() => {
                          setQuestion(run.request.query);
                          messageId.current = crypto.randomUUID();
                        }}
                      >
                        {t("retry")}
                      </button>
                    </>
                  )}
                  <details
                    className="activity"
                    open={active(run.status) || undefined}
                  >
                    <summary>{t("activity")}</summary>
                    <AgentFlow
                      run={run}
                      engine={
                        run.request.orchestrator ||
                        (run.events?.some((e) => e.tool)
                          ? "langgraph_pi"
                          : "langgraph_multi")
                      }
                      compact
                    />
                  </details>
                </div>
              </article>
            </div>
          ))}
          <div ref={bottom} />
        </div>
        <div className="composer-wrap">
          <ErrorBox
            error={
              send.error || conversation.error || running.error || cancel.error
            }
          />
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              if (question.trim() && !isBusy) send.mutate();
            }}
          >
            <textarea
              aria-label={t("question")}
              placeholder={t("question")}
              value={question}
              maxLength={4000}
              onChange={(e) => {
                setQuestion(e.target.value);
                messageId.current = crypto.randomUUID();
              }}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  if (question.trim() && !isBusy) send.mutate();
                }
              }}
            />
            <div className="composer-bottom">
              <span>
                <BookOpen size={14} />
                {kb?.name || t("automatic")}
              </span>
              {isBusy ? (
                <button
                  type="button"
                  className="send-button"
                  aria-label={t("stop")}
                  onClick={() => cancel.mutate()}
                  disabled={!currentId || cancel.isPending}
                >
                  <Square size={16} />
                </button>
              ) : (
                <button
                  className="send-button"
                  disabled={!question.trim()}
                  aria-label={t("send")}
                >
                  <ArrowUp size={20} />
                </button>
              )}
            </div>
          </form>
          <details className="composer-settings">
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
        </div>
      </section>
      {evidence && (
        <aside className="evidence-drawer">
          <header>
            <h2>{t("citations")}</h2>
            <button
              className="icon-button"
              onClick={() => setEvidence(null)}
              aria-label={t("close")}
            >
              <X size={19} />
            </button>
          </header>
          <p>{t("evidenceHint")}</p>
          <Evidence
            matches={evidence.matches || []}
            selected={selected}
            onSelect={setSelected}
          />
        </aside>
      )}
    </div>
  );
}
