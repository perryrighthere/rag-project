import Diagnostics from "./Diagnostics";
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  Check,
  KeyRound,
  Save,
  SlidersHorizontal,
  RotateCw,
  ShieldCheck,
} from "lucide-react";
import { api, patch } from "./api";
import { ErrorBox, Loading } from "./components";

type Schema = { type?: string; enum?: string[]; anyOf?: Schema[] };
type Setting = {
  name: string;
  group: string;
  secret: boolean;
  restart: boolean;
  schema: Schema;
};
type Configuration = {
  values: Record<string, unknown>;
  secrets: Record<string, boolean>;
  fields: Setting[];
  pending_restart: string[];
  defaults?: Record<string, unknown>;
};
const groups: Record<string, [string, string, string, string]> = {
  chat: [
    "Language model",
    "语言模型",
    "Connect the model that writes answers and coordinates your agents.",
    "配置生成回答和协调智能体的语言模型。",
  ],
  embedding: [
    "Embeddings",
    "向量模型",
    "Use the same model and dimension for indexing and retrieval. Model changes require a restart and compatible indexes.",
    "索引与检索使用相同模型和维度。模型变更需要重启，并使用兼容的索引。",
  ],
  parsing: [
    "Document parsing",
    "文档解析",
    "MinerU handles complex layouts and OCR. Local extraction takes over when it is unavailable or not configured.",
    "MinerU 处理复杂版式与 OCR；未配置或不可用时，自动使用本地文档提取。",
  ],
  reranking: [
    "Reranking",
    "重排序",
    "Optionally improve retrieved evidence with a reranking model.",
    "可选的重排序模型，用于优化检索结果。",
  ],
  vision: [
    "Image understanding",
    "图像理解",
    "Add image descriptions to MinerU results using a vision model.",
    "使用视觉模型为 MinerU 解析结果中的图片补充描述。",
  ],
  agents: [
    "Agents & Pi",
    "智能体与 Pi",
    "The Pi runner starts with the default Docker stack. Set its model connection here; saved changes apply to new Pi jobs.",
    "Pi 运行器随默认 Docker 环境启动。在此配置 Pi 模型连接；保存后对新 Pi 任务生效。",
  ],
  storage: [
    "Storage & indexes",
    "存储与索引",
    "Infrastructure changes take effect after restarting the API.",
    "存储基础设施的更改在 API 重启后生效。",
  ],
  demo: [
    "Demo workspace",
    "演示工作区",
    "Startup reset replaces all project data with sample data. Saved connection settings are preserved.",
    "启动重置会将所有项目数据替换为示例数据，但保留连接配置。",
  ],
};
const labels: Record<string, [string, string]> = {
  chat_base_url: ["LLM base URL", "语言模型基础 URL"],
  chat_api_key: ["LLM API key", "语言模型 API 密钥"],
  chat_model: ["Model", "模型"],
  chat_extra_body: ["Extra request parameters (JSON)", "额外请求参数（JSON）"],
  embedding_base_url: ["Embedding base URL", "向量服务基础 URL"],
  embedding_api_key: ["Embedding API key", "向量服务 API 密钥"],
  embedding_model: ["Embedding model", "向量模型"],
  embedding_dim: ["Vector dimension", "向量维度"],
  mineru_base_url: ["MinerU base URL", "MinerU 基础 URL"],
  parser_fallback_enabled: ["Local extraction fallback", "本地提取回退"],
  mineru_lang_list: ["Languages (JSON array)", "语言（JSON 数组）"],
  pi_base_url: ["Pi model base URL", "Pi 模型基础 URL"],
  pi_model: ["Pi model", "Pi 模型"],
  pi_api_key: ["Pi model API key", "Pi 模型 API 密钥"],
  pi_runner_url: ["Pi runner URL", "Pi 运行器 URL"],
  pi_runner_token: ["Pi runner token", "Pi 运行器令牌"],
  qa_role_models: [
    "Role models (Query Analyst, Evidence Mapper, Answer Writer, Citation Reviewer)",
    "角色模型（Query Analyst、Evidence Mapper、Answer Writer、Citation Reviewer）",
  ],
  qa_orchestrator: ["Default agent workflow", "默认智能体工作流"],
  demo_reset_on_startup: [
    "Replace all data on startup",
    "每次启动替换所有数据",
  ],
  demo_auto_index: ["Automatically index demo documents", "自动索引演示文档"],
};
function label(name: string, zh: boolean) {
  return (
    labels[name]?.[zh ? 1 : 0] ||
    name
      .replace(/_/g, " ")
      .replace(/\b(api|url|vlm|qa)\b/g, (s) => s.toUpperCase())
      .replace(/^./, (s) => s.toUpperCase())
  );
}
function kind(field: Setting) {
  return (
    field.schema.type ||
    field.schema.anyOf?.find((s) => s.type !== "null")?.type ||
    "string"
  );
}

export default function Settings() {
  const { i18n } = useTranslation();
  const zh = i18n.language.startsWith("zh");
  const say = (en: string, cn: string) => (zh ? cn : en);
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["settings"],
    queryFn: () => api<Configuration>("/settings"),
    refetchOnWindowFocus: false,
  });
  const [group, setGroup] = useState("chat");
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const edit = (name: string, value: unknown) => {
    setDraft((d) => ({ ...d, [name]: value }));
    setSaved(false);
    setError(null);
  };
  const discard = () => {
    setDraft({});
    setError(null);
    setSaved(false);
  };
  const fillDefaults = () => {
    const configuration = query.data!;
    setDraft((previous) => {
      const next = { ...previous };
      for (const field of configuration.fields) {
        const current =
          field.name in next
            ? next[field.name]
            : configuration.values[field.name];
        const fallback = configuration.defaults?.[field.name];
        if (
          field.group !== group ||
          field.secret ||
          field.name in next ||
          (current !== null && current !== undefined && current !== "") ||
          fallback === undefined
        )
          continue;
        next[field.name] = ["array", "object"].includes(kind(field))
          ? JSON.stringify(fallback, null, 2)
          : fallback;
      }
      return next;
    });
    setSaved(false);
  };
  function normalizedDraft(groupFilter?: string) {
    const changes = Object.fromEntries(
      Object.entries(draft).filter(
        ([key]) =>
          !groupFilter ||
          query.data!.fields.some(
            (f) => f.group === groupFilter && f.name === key,
          ),
      ),
    );
    for (const field of query.data!.fields) {
      if (!(field.name in changes)) continue;
      const type = kind(field);
      if (type === "array" || type === "object") {
        try {
          changes[field.name] = JSON.parse(String(changes[field.name]));
        } catch {
          throw new Error(
            `${label(field.name, zh)}: ${say("enter valid JSON", "请输入有效 JSON")}`,
          );
        }
      }
      if (field.secret && changes[field.name] === "")
        delete changes[field.name];
    }
    return changes;
  }
  async function save() {
    setSaving(true);
    setError(null);
    try {
      const changes = normalizedDraft();
      const result = await patch<Configuration>("/settings", changes);
      client.setQueryData(["settings"], result);
      void client.invalidateQueries({ queryKey: ["capabilities"] });
      setDraft({});
      setSaved(true);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause : new Error("Could not save settings"),
      );
    } finally {
      setSaving(false);
    }
  }
  const dirty = Object.keys(draft).length;
  return (
    <div className="page settings-page">
      <header className="showcase-heading">
        <div>
          <span className="eyebrow">
            {say("YOUR WORKSPACE, CONNECTED", "连接你的工作区")}
          </span>
          <h1>{say("Make it your own.", "配置你的工作区。")}</h1>
          <p>
            {say(
              "Models, document processing and infrastructure in one place.",
              "集中管理模型、文档解析和基础设施。",
            )}
          </p>
        </div>
        <span className="settings-emblem">
          <SlidersHorizontal size={28} />
        </span>
      </header>
      <div className="settings-security">
        <ShieldCheck size={19} />
        <span>
          {say(
            "Keys are stored on the server and never returned to the browser. Leave a key blank to keep it unchanged.",
            "密钥保存在服务器，不会返回浏览器。留空表示保留现有密钥。",
          )}
        </span>
      </div>
      <ErrorBox error={query.error || error} />
      {query.isLoading ? (
        <Loading />
      ) : (
        query.data && (
          <>
            {!!query.data.pending_restart.length && (
              <div className="settings-restart" role="status">
                <RotateCw size={18} />
                <div>
                  <strong>{say("Restart required", "需要重启")}</strong>
                  <p>
                    {query.data.pending_restart
                      .map((n) => label(n, zh))
                      .join(" · ")}
                  </p>
                </div>
              </div>
            )}
            <div className="settings-layout">
              <nav
                className="settings-tabs"
                aria-label={say("Settings categories", "设置分类")}
              >
                {Object.entries(groups).map(([id, names], index) => (
                  <button
                    type="button"
                    aria-current={group === id ? "page" : undefined}
                    key={id}
                    onClick={() => setGroup(id)}
                  >
                    <span>{String(index + 1).padStart(2, "0")}</span>
                    {names[zh ? 1 : 0]}
                    {query.data.fields.some(
                      (f) => f.group === id && f.name in draft,
                    ) && <i aria-label="Unsaved" />}
                  </button>
                ))}
              </nav>
              <section className="settings-card">
                <header>
                  <span className="eyebrow">
                    {say("CONNECTION SETTINGS", "连接设置")}
                  </span>
                  <h2>{groups[group][zh ? 1 : 0]}</h2>
                  <p>{groups[group][zh ? 3 : 2]}</p>
                  <button
                    type="button"
                    disabled={saving || !query.data.defaults}
                    onClick={fillDefaults}
                  >
                    {say(
                      "Fill empty fields with defaults",
                      "使用默认值填充空字段",
                    )}
                  </button>
                  <p>
                    <small>
                      {say(
                        "Existing values and keys are preserved. Review suggested addresses and save to apply; optional services must be running. Supply model names supported by your provider.",
                        "保留已有配置和密钥。请检查建议地址并保存；可选服务需先启动。模型名称请填写服务商支持的名称。",
                      )}
                    </small>
                  </p>
                </header>
                <Diagnostics
                  key={group}
                  group={group}
                  zh={zh}
                  draft={() => normalizedDraft(group)}
                />
                <fieldset disabled={saving} className="settings-fields">
                  {query.data.fields
                    .filter((f) => f.group === group)
                    .map((field) => {
                      const type = kind(field);
                      const value =
                        field.name in draft
                          ? draft[field.name]
                          : query.data!.values[field.name];
                      const structured = type === "object" || type === "array";
                      const display =
                        structured && !(field.name in draft)
                          ? JSON.stringify(value, null, 2)
                          : String(value ?? "");
                      return (
                        <div
                          className={`setting-field ${structured ? "setting-wide" : ""}`}
                          key={field.name}
                        >
                          <label htmlFor={`setting-${field.name}`}>
                            {label(field.name, zh)}
                            {field.restart && (
                              <span
                                title={say(
                                  "Requires API restart",
                                  "需要重启 API",
                                )}
                              >
                                <RotateCw size={12} />
                                {say("Restart", "重启")}
                              </span>
                            )}
                          </label>
                          {type === "boolean" ? (
                            <label className="setting-toggle">
                              <input
                                id={`setting-${field.name}`}
                                type="checkbox"
                                checked={Boolean(value)}
                                onChange={(e) =>
                                  edit(field.name, e.target.checked)
                                }
                              />
                              <span>
                                {value
                                  ? say("Enabled", "启用")
                                  : say("Disabled", "禁用")}
                              </span>
                            </label>
                          ) : field.schema.enum ? (
                            <select
                              id={`setting-${field.name}`}
                              value={display}
                              onChange={(e) => edit(field.name, e.target.value)}
                            >
                              {field.schema.enum.map((option) => (
                                <option key={option}>{option}</option>
                              ))}
                            </select>
                          ) : structured ? (
                            <textarea
                              id={`setting-${field.name}`}
                              rows={4}
                              spellCheck={false}
                              value={display}
                              onChange={(e) => edit(field.name, e.target.value)}
                            />
                          ) : (
                            <input
                              id={`setting-${field.name}`}
                              type={
                                field.secret
                                  ? "password"
                                  : ["number", "integer"].includes(type)
                                    ? "number"
                                    : "text"
                              }
                              step={type === "integer" ? 1 : "any"}
                              autoComplete="off"
                              spellCheck={false}
                              value={
                                field.secret
                                  ? String(draft[field.name] ?? "")
                                  : display
                              }
                              placeholder={
                                field.secret
                                  ? query.data!.secrets[field.name]
                                    ? say(
                                        "Configured · leave blank to keep",
                                        "已配置 · 留空保留",
                                      )
                                    : say("Not configured", "未配置")
                                  : undefined
                              }
                              onChange={(e) =>
                                edit(
                                  field.name,
                                  ["number", "integer"].includes(type)
                                    ? e.target.value === ""
                                      ? ""
                                      : Number(e.target.value)
                                    : e.target.value,
                                )
                              }
                            />
                          )}
                          {field.secret && (
                            <div className="setting-secret">
                              <small>
                                <KeyRound size={12} />
                                {draft[field.name] === null
                                  ? say(
                                      "Will be cleared on save",
                                      "保存时将清除",
                                    )
                                  : query.data!.secrets[field.name]
                                    ? say(
                                        "Stored securely on server",
                                        "已保存到服务器",
                                      )
                                    : say("No saved key", "尚未保存密钥")}
                              </small>
                              <button
                                type="button"
                                onClick={() => edit(field.name, null)}
                              >
                                {say("Clear key", "清除密钥")}
                              </button>
                            </div>
                          )}
                          <small className="setting-env">
                            {field.name.toUpperCase()}
                          </small>
                        </div>
                      );
                    })}
                </fieldset>
              </section>
            </div>
            <footer className="settings-save">
              <div role="status">
                {saved ? (
                  <>
                    <Check size={17} />
                    {say(
                      "Settings saved. New work uses your updated connections.",
                      "设置已保存。新任务将使用更新后的连接。",
                    )}
                  </>
                ) : dirty ? (
                  say(`${dirty} unsaved changes`, `${dirty} 项未保存更改`)
                ) : (
                  say(
                    "Changes override environment defaults and survive demo resets.",
                    "更改会覆盖环境默认值，并在演示数据重置后保留。",
                  )
                )}
              </div>
              <button disabled={!dirty || saving} onClick={discard}>
                {say("Discard", "放弃更改")}
              </button>
              <button
                className="primary"
                disabled={!dirty || saving}
                onClick={save}
              >
                <Save size={16} />
                {saving
                  ? say("Saving…", "保存中…")
                  : say("Save changes", "保存更改")}
              </button>
            </footer>
          </>
        )
      )}
    </div>
  );
}
