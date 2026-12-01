import { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  NavLink,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  Library,
  MessagesSquare,
  FlaskConical,
  FileChartColumn,
  Menu,
  Layers,
  ChevronDown,
  Workflow,
  ScanSearch,
  Settings2,
} from "lucide-react";
import { api, post, type KB, type Capability } from "./api";
import { ErrorBox, Loading } from "./components";
const Settings = lazy(() => import("./Settings"));
const Dataset = lazy(() => import("./Dataset"));
const Studio = lazy(() => import("./Studio"));
import type { Demo } from "./showcaseTypes";
import Knowledge from "./Knowledge";
const Chat = lazy(() => import("./Chat"));
const Experiments = lazy(() =>
  import("./Research").then((m) => ({ default: m.Experiments })),
);
const Reports = lazy(() =>
  import("./Research").then((m) => ({ default: m.Reports })),
);
export type Workspace = {
  kb?: KB;
  kbId: string;
  setKB: (id: string) => void;
  capabilities: Capability[];
};
export default function App() {
  const { t, i18n } = useTranslation();
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [retryError, setRetryError] = useState<Error | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [menu, setMenu] = useState(false);
  const [kbId, updateKB] = useState(localStorage.getItem("rag-kb") || "");
  const kbs = useQuery({
    queryKey: ["kbs"],
    queryFn: () => api<KB[]>("/knowledge-bases"),
  });
  const caps = useQuery({
    queryKey: ["capabilities"],
    queryFn: () => api<{ orchestrators: Capability[] }>("/capabilities"),
    staleTime: 30000,
  });
  const setKB = (id: string) => {
    updateKB(id);
    localStorage.setItem("rag-kb", id);
  };
  const demo = useQuery({
    queryKey: ["demo"],
    queryFn: () => api<Demo>("/demo"),
    refetchInterval: (q) =>
      ["resetting", "cleanup", "indexing"].includes(q.state.data?.phase || "")
        ? 1000
        : q.state.data?.enabled
          ? 10000
          : false,
  });
  const previousSession = useRef<string | undefined>(undefined);
  useEffect(() => {
    const session = demo.data?.session_id;
    if (
      previousSession.current &&
      session &&
      previousSession.current !== session
    ) {
      void queryClient.resetQueries({
        predicate: (q) =>
          !["demo", "kbs", "capabilities"].includes(String(q.queryKey[0])),
      });
      void queryClient.invalidateQueries({ queryKey: ["kbs"] });
      void queryClient.invalidateQueries({ queryKey: ["capabilities"] });
    }
    previousSession.current = session;
  }, [demo.data?.session_id, queryClient]);
  useEffect(() => {
    if (demo.data?.phase === "ready" || demo.data?.phase === "index_failed") {
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
    }
  }, [demo.data?.phase, queryClient]);
  const initializedKB = useRef(false);
  useEffect(() => {
    if (!kbs.data?.length || !demo.data) return;
    if (
      (kbId && !kbs.data.some((k) => k.kb_id === kbId)) ||
      (!initializedKB.current && demo.data.enabled && !kbId)
    )
      setKB(kbs.data[0].kb_id);
    initializedKB.current = true;
  }, [kbs.data, kbId, demo.data]);
  const workspace = {
    kb: kbs.data?.find((k) => k.kb_id === kbId),
    kbId,
    setKB,
    capabilities: caps.data?.orchestrators || [
      { id: "single", label: "Single agent", available: true },
    ],
  };
  const items = [
    { path: "/knowledge", label: "knowledge", Icon: Library },
    { path: "/dataset", label: "datasetExplorer", Icon: ScanSearch },
    { path: "/studio", label: "agentStudio", Icon: Workflow },
    { path: "/chat", label: "chat", Icon: MessagesSquare },
    { path: "/experiments", label: "experiments", Icon: FlaskConical },
    { path: "/reports", label: "reports", Icon: FileChartColumn },
    { path: "/settings", label: "settings", Icon: Settings2 },
  ];
  return (
    <div className="app-shell">
      {menu && (
        <button
          className="nav-backdrop"
          onClick={() => setMenu(false)}
          aria-label={t("close")}
        />
      )}
      <aside className={`sidebar ${menu ? "open" : ""}`}>
        <a className="brand" href="#/knowledge">
          <span className="brand-mark">
            <Layers size={24} />
          </span>
          <span>
            RAG<span className="brand-caption">{t("brand")}</span>
          </span>
        </a>
        <div className="workspace-label">{t("workspace")}</div>
        <nav>
          {items.map(({ path, label, Icon }, i) => (
            <div key={path}>
              {i === 4 && (
                <div className="workspace-label lab-label">{t("lab")}</div>
              )}
              <NavLink to={path} onClick={() => setMenu(false)}>
                <Icon size={19} />
                {t(label)}
              </NavLink>
            </div>
          ))}
        </nav>
        <div className="sidebar-note">
          <span className="note-line" />
          <p>{t("subtitle")}</p>
          <small>RAG WORKSPACE / 01</small>
        </div>
        <div className="sidebar-footer">
          <span className="avatar">K</span>
          <span>
            {t("brand")}
            <small>LOCAL WORKSPACE</small>
          </span>
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="icon-button mobile-menu"
              onClick={() => setMenu(!menu)}
              aria-label={t("menu")}
            >
              <Menu size={20} />
            </button>
            <span>{t("workspace")}</span>
            <span>/</span>
            <strong>
              {t(
                items.find((i) => location.pathname.startsWith(i.path))
                  ?.label || "knowledge",
              )}
            </strong>
          </div>
          <div className="topbar-controls">
            <label className="kb-switch">
              <Library size={16} />
              <select
                aria-label={t("selectKB")}
                value={workspace.kb ? kbId : ""}
                onChange={(e) => {if(location.pathname === "/dataset") navigate("/dataset", {replace:true}); setKB(e.target.value)}}
              >
                <option value="">{t("selectKB")}</option>
                {kbs.data?.map((k) => (
                  <option value={k.kb_id} key={k.kb_id}>
                    {k.name}
                  </option>
                ))}
              </select>
              <ChevronDown size={14} />
            </label>
            <button
              className="language"
              aria-label={t("language")}
              onClick={() =>
                i18n.changeLanguage(i18n.language === "en" ? "zh" : "en")
              }
            >
              {i18n.language === "en" ? "中文" : "EN"}
            </button>
          </div>
        </header>
        <main>
          <ErrorBox error={kbs.error || caps.error || retryError} />
          {demo.data?.enabled && (
            <div
              className={`demo-banner ${demo.data.phase === "cleanup_failed" ? "demo-error" : ""}`}
              role="status"
            >
              <span className="demo-badge">{t("demoWorkspace")}</span>
              <span>
                {t(`demo_${demo.data.phase}`)}
                {Object.entries(demo.data.cleanup || {}).filter(([,state]) => state === "retrying").map(([name]) => <small key={name}> · {name} ({demo.data?.cleanup_attempts?.[name]})</small>)}
                {demo.data.phase === "indexing"
                  ? ` · ${demo.data.indexed}/${demo.data.total}`
                  : ""}
              </span>
              <small>{t("resetEveryStartup")}</small>
              {demo.data.phase === "cleanup_failed" && (
                <button
                  disabled={retrying}
                  onClick={async () => {
                    setRetrying(true);
                    setRetryError(null);
                    try {
                      await post("/demo/retry");
                      await demo.refetch();
                    } catch (error) {
                      setRetryError(
                        error instanceof Error
                          ? error
                          : new Error("Cleanup retry failed"),
                      );
                    } finally {
                      setRetrying(false);
                    }
                  }}
                >
                  {t("retryCleanup")}
                </button>
              )}
              {!!demo.data.errors?.length && (
                <details>
                  <summary>{t("details")}</summary>
                  {demo.data.errors.map((e) => (
                    <p key={e}>{e}</p>
                  ))}
                </details>
              )}
            </div>
          )}
          <Suspense fallback={<Loading />}>
            <Routes key={demo.data?.session_id || "workspace"}>
              <Route path="/dataset" element={<Dataset {...workspace} />} />
              <Route path="/studio" element={<Studio {...workspace} />} />
              <Route path="/knowledge" element={<Knowledge {...workspace} />} />
              <Route path="/chat" element={<Chat {...workspace} />} />
              <Route
                path="/experiments"
                element={<Experiments {...workspace} />}
              />
              <Route path="/reports" element={<Reports />} />
              <Route path="/settings" element={<Settings />} />
              <Route path="*" element={<Navigate to="/knowledge" replace />} />
            </Routes>
          </Suspense>
        </main>
      </div>
    </div>
  );
}
