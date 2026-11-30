import { useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Check,
  Circle,
  LoaderCircle,
  Terminal,
  Code2,
  ArrowRight,
  Clock3,
  AlertCircle,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { active, type Run, type RunEvent } from "./api";

const roles = [
  "Query Analyst",
  "Evidence Mapper",
  "Pi Analyst",
  "Answer Writer",
  "Citation Reviewer",
];
const roleKeys: Record<string, string> = {
  "Query Analyst": "queryAnalyst",
  "Evidence Mapper": "evidenceMapper",
  "Pi Analyst": "piAnalyst",
  "Answer Writer": "answerWriter",
  "Citation Reviewer": "citationReviewer",
};
export function toolCalls(events: RunEvent[]) {
  const calls = new Map<string, RunEvent>();
  events
    .filter((e) => e.tool)
    .forEach((event, i) => {
      const id = event.tool_call_id || `legacy-${i}`;
      calls.set(id, { ...calls.get(id), ...event });
    });
  return [...calls.entries()];
}
function readableInput(input?: string) {
  if (!input) return "";
  try {
    const data = JSON.parse(input);
    if (data.command) return data.command as string;
    if (data.content !== undefined) return `${data.path}\n\n${data.content}`;
    return JSON.stringify(data, null, 2);
  } catch {
    return input;
  }
}
export default function AgentFlow({
  run,
  engine,
  compact = false,
}: {
  run?: Run;
  engine: string;
  compact?: boolean;
}) {
  const { t } = useTranslation();
  const [selectedRole, selectRole] = useState("");
  const [selectedTool, selectTool] = useState("");
  const events = run?.events || [];
  const multi = engine !== "single";
  const flow = ["langgraph_multi", "langgraph_pi"].includes(engine)
    ? roles.filter((r) => engine === "langgraph_pi" || r !== "Pi Analyst")
    : multi
      ? [
          ...new Set([
            ...(run?.result?.agent_trace || []).map((e) => e.role),
            ...events.filter((e) => e.role).map((e) => e.role!),
          ]),
        ]
      : ["Answer Writer"];
  const stateFor = (role: string) => {
    const event = [...events]
      .reverse()
      .find(
        (e) =>
          (e.stage === "agent" && e.role === role) ||
          (!multi && e.stage === "generate_answer"),
      );
    const trace = run?.result?.agent_trace?.find((e) => e.role === role);
    if (event?.status === "running" && run && !active(run.status))
      return {
        ...event,
        status: run.status === "succeeded" ? "completed" : run.status,
      };
    return (
      event ||
      (trace
        ? { stage: "agent", status: "completed", content: trace.content }
        : undefined)
    );
  };
  const currentRole =
    flow.find((r) => stateFor(r)?.status === "running") ||
    [...flow].reverse().find((r) => stateFor(r)) ||
    flow[0];
  const focusedRole = flow.includes(selectedRole) ? selectedRole : currentRole;
  const focused = focusedRole ? stateFor(focusedRole) : undefined;
  let handoff = focused?.content || "";
  if (focusedRole === "Pi Analyst" && handoff) {
    try {
      const data = JSON.parse(handoff);
      if (typeof data.analysis === "string") handoff = data.analysis;
    } catch {
      /* Older plain-text traces remain readable. */
    }
  }
  const calls = toolCalls(events);
  const call = calls.find(([id]) => id === selectedTool) || calls.at(-1);
  const model = [...events].reverse().find((e) => e.stage === "pi_run");
  const retrieval = [
    "receive_query",
    "build_metadata_filter",
    "retrieve",
    "rerank",
  ];
  const retrievalLabels = [
    "receiveQuery",
    "metadataScope",
    "retrieveEvidence",
    "rankEvidence",
  ];
  return (
    <section
      className={`agent-observatory ${compact ? "compact" : ""}`}
      aria-label={t("activity")}
    >
      <header className="observatory-header">
        <div>
          <span
            className={`live-indicator ${run && active(run.status) ? "is-live" : ""}`}
          />{" "}
          <strong>
            {t(
              run && active(run.status)
                ? "liveExecution"
                : run
                  ? "executionRecord"
                  : "workflowPreview",
            )}
          </strong>
        </div>
        <small>
          {run ? `${events.length} ${t("events")}` : t("realEventsOnly")}
        </small>
      </header>
      <div className="retrieval-rail">
        {retrieval.map((stage, i) => {
          const event = [...events].reverse().find((e) => e.stage === stage);
          const state =
            event?.status === "running" && run && !active(run.status)
              ? run.status
              : event?.status;
          return (
            <span key={stage} className={state || "waiting"}>
              {state === "completed" ? (
                <Check size={13} />
              ) : state === "running" ? (
                <LoaderCircle className="spin" size={13} />
              ) : (
                <Circle size={10} />
              )}
              {t(retrievalLabels[i])}
              {i < 3 && <ArrowRight size={12} />}
            </span>
          );
        })}
      </div>
      <div className="agent-flow">
        {flow.map((role, i) => {
          const event = stateFor(role),
            status =
              event?.status ||
              (run && !active(run.status) ? "skipped" : "waiting");
          return (
            <button
              key={role}
              onClick={() => selectRole(role)}
              aria-pressed={focusedRole === role}
              className={`agent-node ${status} ${focusedRole === role ? "focused" : ""}`}
            >
              <span className="agent-node-top">
                <span className="agent-order">
                  {String(i + 1).padStart(2, "0")}
                </span>
                {status === "completed" ? (
                  <Check size={17} />
                ) : status === "running" ? (
                  <LoaderCircle className="spin" size={17} />
                ) : ["failed", "cancelled"].includes(status) ? (
                  <AlertCircle size={17} />
                ) : role === "Pi Analyst" ? (
                  <Code2 size={17} />
                ) : (
                  <Circle size={13} />
                )}
              </span>
              <strong>{t(roleKeys[role] || role)}</strong>
              <small>
                {t(status)}
                {event?.elapsed_ms !== undefined
                  ? ` · ${(event.elapsed_ms / 1000).toFixed(1)}s`
                  : ""}
              </small>
            </button>
          );
        })}
      </div>
      {focusedRole && (
        <div className="role-output">
          <header>
            <span>{t(roleKeys[focusedRole] || focusedRole || "activity")}</span>
            <small>
              <Clock3 size={12} />
              {t("handoffOutput")}
            </small>
          </header>
          {focused?.content ? (
            <div className="role-markdown">
              <ReactMarkdown skipHtml remarkPlugins={[remarkGfm]}>
                {handoff}
              </ReactMarkdown>
            </div>
          ) : (
            <p className="muted">
              {t(
                focused?.status === "running"
                  ? "roleWorking"
                  : `${roleKeys[focusedRole]}Desc`,
              )}
            </p>
          )}
        </div>
      )}
      {engine === "langgraph_pi" && (
        <section className="pi-console">
          <header>
            <div>
              <Terminal size={17} />
              <strong>{t("piWorkspace")}</strong>
              <span className="sandbox-badge">{t("isolatedSandbox")}</span>
            </div>
            <small>
              {calls.length} {t("toolCalls")}
              {model?.model ? ` · ${model.model}` : ""}
            </small>
          </header>
          {!calls.length ? (
            <div className="console-empty">
              <Code2 size={26} />
              <p>{t("piWaiting")}</p>
              <small>{t("piToolsHint")}</small>
            </div>
          ) : (
            <>
              <div className="tool-tabs" aria-label={t("toolCalls")}>
                {calls.map(([id, e], i) => (
                  <button
                    key={id}
                    className={id === call?.[0] ? "selected" : ""}
                    onClick={() => selectTool(id)}
                  >
                    {String(i + 1).padStart(2, "0")}{" "}
                    {e.tool?.replace("sandbox_", "")}
                    {e.status === "completed" ? (
                      <Check size={12} />
                    ) : e.status === "failed" ? (
                      <AlertCircle size={12} />
                    ) : run && active(run.status) ? (
                      <LoaderCircle className="spin" size={12} />
                    ) : (
                      <Circle size={12} />
                    )}
                  </button>
                ))}
              </div>
              <div className="console-panes">
                <div>
                  <span>{t("toolInput")}</span>
                  <pre>{readableInput(call?.[1].input)}</pre>
                </div>
                <div>
                  <span>
                    {t("toolOutput")}
                    {call?.[1].elapsed_ms !== undefined
                      ? ` · ${(call[1].elapsed_ms! / 1000).toFixed(2)}s`
                      : ""}
                  </span>
                  <pre aria-live="polite">
                    {call?.[1].output ||
                      call?.[1].error ||
                      t(
                        run && active(run.status)
                          ? "awaitingOutput"
                          : "noToolOutput",
                      )}
                  </pre>
                </div>
              </div>
            </>
          )}
        </section>
      )}
    </section>
  );
}
