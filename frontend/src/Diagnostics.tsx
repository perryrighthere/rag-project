import { useState } from "react";
import { post } from "./api";

const connections: Record<string, string[]> = {
  chat: ["chat"],
  embedding: ["embedding"],
  vision: ["vision"],
  reranking: ["reranking"],
  parsing: ["mineru"],
  storage: ["minio", "milvus"],
  agents: ["pi", "pi_model"],
};
export default function Diagnostics({
  group,
  draft,
  zh,
}: {
  group: string;
  draft: () => Record<string, unknown>;
  zh: boolean;
}) {
  const [source, setSource] = useState("active");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState("");
  if (!connections[group]) return null;
  async function test(service: string) {
    setBusy(true);
    setResult("");
    try {
      const reply = await post<{
        ok: boolean;
        detail: string;
        elapsed_ms: number;
      }>(`/settings/diagnostics/${service}`, {
        source,
        changes: source === "draft" ? draft() : {},
      });
      setResult(
        `${service} · ${source} · ${reply.ok ? "✓" : "✕"} ${reply.detail} (${reply.elapsed_ms} ms)`,
      );
    } catch (error) {
      setResult(String(error));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="probe-controls">
      <select
        aria-label={zh ? "测试配置" : "Configuration to test"}
        value={source}
        disabled={busy}
        onChange={(e) => {
          setSource(e.target.value);
          setResult("");
        }}
      >
        <option value="active">
          {zh ? "当前运行配置" : "Active configuration"}
        </option>
        <option value="saved">
          {zh ? "保存的配置" : "Saved configuration"}
        </option>
        <option value="draft">
          {zh ? "编辑中的配置" : "Draft configuration"}
        </option>
      </select>
      {connections[group].map((service) => (
        <button
          type="button"
          key={service}
          disabled={busy}
          onClick={() => test(service)}
        >
          {zh ? "测试连接" : "Test connection"} · {service}
        </button>
      ))}
      {["chat", "embedding", "vision", "reranking", "agents"].includes(
        group,
      ) && (
        <small>
          {zh
            ? "模型测试会发送一个小请求，服务商可能收费。"
            : "Model probes send a small request and may incur a charge."}
        </small>
      )}
      <output aria-live="polite">
        {busy ? (zh ? "测试中…" : "Testing…") : result}
      </output>
    </div>
  );
}
