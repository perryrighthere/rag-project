export const API = import.meta.env.DEV
  ? "/api"
  : window.location.pathname.split("/workbench")[0];
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
export async function api<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(API + path, {
    ...options,
    headers: {
      ...(options.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...options.headers,
    },
  });
  const data = await response.json().catch(() => null);
  if (!response.ok)
    throw new ApiError(
      response.status,
      typeof data?.detail === "string"
        ? data.detail
        : JSON.stringify(data?.detail || data || response.statusText),
    );
  return data;
}
export const post = <T>(path: string, body: unknown = {}) =>
  api<T>(path, { method: "POST", body: JSON.stringify(body) });
export const patch = <T>(path: string, body: unknown) =>
  api<T>(path, { method: "PATCH", body: JSON.stringify(body) });
export type Field = {
  name: string;
  type: string;
  required?: boolean;
  filterable?: boolean;
  description?: string;
};
export type KB = {
  kb_id: string;
  name: string;
  description?: string;
  metadata_schema: { fields: Field[] };
  chunking_config: { chunk_size: number; chunk_overlap: number };
  embedding_model?: string;
};
export type Doc = {
  document_id: string;
  filename: string;
  status: string;
  chunk_count: number;
  metadata: Record<string, unknown>;
  error?: string;
  parsed_document?: { markdown_text: string; parser?: string; parse_options?: { extractor?: string; fallback_reason?: string; warnings?: string[] } };
};
export type Task = {
  task_id: string;
  document_id: string;
  status: string;
  result?: { stage?: string };
  error?: string;
};
export type Match = {
  document_id?: string;
  chunk_id: string;
  text: string;
  source_uri?: string;
  heading_path?: string;
  score?: number;
  rerank_score?: number;
};
export type Result = {
  answer?: string;
  matches: Match[];
  agent_trace?: { role: string; content: string }[];
  review_notes?: string;
  rerank_error?: string;
};
export type Run = {
  id: string;
  status: string;
  request: { query: string; orchestrator?: string };
  result?: Result;
  error?: string;
  events: RunEvent[];
};
export type RunEvent = {
  stage: string;
  role?: string;
  status?: string;
  tool?: string;
  input?: string;
  output?: string;
  error?: string;
  content?: string;
  elapsed_ms?: number;
  sequence?: number;
  timestamp?: string;
  tool_call_id?: string;
  model?: string;
  model_calls?: number;
  tool_calls?: number;
};

export type Conversation = {
  id: string;
  kb_id: string | null;
  title: string;
  active_run_id: string | null;
  runs?: Run[];
};
export type Capability = {
  id: string;
  label: string;
  available: boolean;
  reason?: string;
};
export type Report = Result & {
  id: string;
  status: string;
  created_at: string;
  elapsed_ms: number;
  request: { query: string; orchestrator?: string };
  error?: string;
  timings_ms?: Record<string, number>;
};
export type Dataset = {
  name: string;
  description: string;
  documents: {
    id: string;
    title?: string;
    filename?: string;
    markdown: string;
  }[];
  questions: { query: string }[];
};
export const active = (status: string) =>
  status === "pending" || status === "running";
