import { Link } from "react-router-dom";
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  Plus,
  UploadCloud,
  Search,
  FileText,
  CheckCheck,
  Blocks,
  Settings2,
  Trash2,
  ArrowUpRight,
} from "lucide-react";
import {
  api,
  post,
  patch,
  active,
  type KB,
  type Doc,
  type Task,
  type Field,
} from "./api";
import { ErrorBox, Loading, Empty, Modal, Status } from "./components";
import type { Workspace } from "./App";

function MetadataForm({
  fields,
  values,
  onChange,
}: {
  fields: Field[];
  values: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="form-grid">
      {fields.map((f) => (
        <label key={f.name}>
          {f.name} <small>{t(f.required ? "required" : "optional")}</small>
          {f.type === "bool" ? (
            <select
              value={String(values[f.name] ?? "")}
              onChange={(e) =>
                onChange({
                  ...values,
                  [f.name]:
                    e.target.value === ""
                      ? undefined
                      : e.target.value === "true",
                })
              }
            >
              <option value="">—</option>
              <option value="true">true</option>
              <option value="false">false</option>
            </select>
          ) : (
            <input
              required={f.required}
              type={
                ["int", "float"].includes(f.type)
                  ? "number"
                  : f.type === "date"
                    ? "date"
                    : "text"
              }
              step={f.type === "float" ? "any" : undefined}
              value={
                Array.isArray(values[f.name])
                  ? (values[f.name] as string[]).join(", ")
                  : String(values[f.name] ?? "")
              }
              placeholder={
                f.type === "string_array" ? "a, b, c" : f.description
              }
              onChange={(e) =>
                onChange({
                  ...values,
                  [f.name]:
                    e.target.value === ""
                      ? undefined
                      : ["int", "float"].includes(f.type)
                        ? Number(e.target.value)
                        : f.type === "string_array"
                          ? e.target.value
                              .split(",")
                              .map((v) => v.trim())
                              .filter(Boolean)
                          : e.target.value,
                })
              }
            />
          )}
        </label>
      ))}
    </div>
  );
}
function KBEditor({
  kb,
  onClose,
  onSaved,
}: {
  kb?: KB;
  onClose: () => void;
  onSaved: (id: string) => void;
}) {
  const { t } = useTranslation();
  const [name, setName] = useState(kb?.name || "");
  const [description, setDescription] = useState(kb?.description || "");
  const [schema, setSchema] = useState(
    JSON.stringify(kb?.metadata_schema || { fields: [] }, null, 2),
  );
  const [size, setSize] = useState(kb?.chunking_config.chunk_size || 800);
  const [overlap, setOverlap] = useState(
    kb?.chunking_config.chunk_overlap ?? 100,
  );
  const save = useMutation({
    mutationFn: async () => {
      const metadata_schema = JSON.parse(schema);
      const body = {
        name,
        description,
        chunking_config: { chunk_size: size, chunk_overlap: overlap },
      };
      if (!kb)
        return post<KB>("/knowledge-bases", { ...body, metadata_schema });
      await patch(
        `/knowledge-bases/${kb.kb_id}/metadata-schema`,
        metadata_schema,
      );
      return patch<KB>(`/knowledge-bases/${kb.kb_id}`, body);
    },
    onSuccess: (result) => {
      onSaved(result.kb_id);
      onClose();
    },
  });
  return (
    <Modal title={t(kb ? "settings" : "newKB")} onClose={onClose}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          save.mutate();
        }}
      >
        <label>
          {t("name")}
          <input
            autoFocus
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label>
          {t("description")}
          <textarea
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />
        </label>
        <details className="advanced">
          <summary>{t("advanced")}</summary>
          <div className="form-grid">
            <label>
              {t("chunkSize")}
              <input
                type="number"
                min="1"
                value={size}
                onChange={(e) => setSize(+e.target.value)}
              />
            </label>
            <label>
              {t("overlap")}
              <input
                type="number"
                min="0"
                max={size - 1}
                value={overlap}
                onChange={(e) => setOverlap(+e.target.value)}
              />
            </label>
          </div>
          <label>
            {t("schema")}
            <textarea
              className="code-input"
              rows={7}
              value={schema}
              onChange={(e) => setSchema(e.target.value)}
            />
          </label>
        </details>
        <ErrorBox error={save.error} />
        <footer>
          <button type="button" className="secondary" onClick={onClose}>
            {t("cancel")}
          </button>
          <button className="primary" disabled={save.isPending}>
            {t(kb ? "save" : "create")}
          </button>
        </footer>
      </form>
    </Modal>
  );
}
function DocumentRow({
  doc,
  fields,
  task,
  refresh,
}: {
  doc: Doc;
  fields: Field[];
  task?: Task;
  refresh: () => void;
}) {
  const { t } = useTranslation();
  const [editing, setEditing] = useState(false);
  const [metadata, setMetadata] = useState(doc.metadata);
  const mutation = useMutation({
    mutationFn: (action: string) =>
      action === "cancel"
        ? post(`/tasks/${task?.task_id}/cancel`)
        : action === "delete"
          ? api(`/documents/${doc.document_id}`, { method: "DELETE" })
          : action === "metadata"
            ? patch(`/documents/${doc.document_id}/metadata`, { metadata })
            : post(`/documents/${doc.document_id}/${action}`),
    onSuccess: () => {
      refresh();
      setEditing(false);
    },
  });
  const busy = mutation.isPending || !!(task && active(task.status));
  return (
    <>
      <tr>
        <td>
          <div className="file-cell">
            <span className="file-icon">
              <FileText size={20} />
            </span>
            <div>
              <Link to={`/dataset?document=${doc.document_id}`}>
                <strong>{doc.filename}</strong>
              </Link>
              <small>
                {Object.entries(doc.metadata)
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(" · ") || doc.document_id.slice(-12)}
              </small>
            </div>
          </div>
        </td>
        <td>
          <Status
            value={task && active(task.status) ? task.status : doc.status}
          />
          {task?.result?.stage && active(task.status) && (
            <small>{task.result.stage}</small>
          )}
        </td>
        <td className="numeric" data-label={t("chunks")}>
          {doc.chunk_count}
        </td>
        <td>
          <div className="row-actions">
            {task && active(task.status) && (
              <button onClick={() => mutation.mutate("cancel")}>
                {t("cancel")}
              </button>
            )}
            <details>
              <summary aria-label={t("moreActions")}>⋯</summary>
              {doc.status !== "uploaded" && (
                <button
                  disabled={busy}
                  onClick={() => mutation.mutate("parse")}
                >
                  {t("forceParse")}
                </button>
              )}
              <button
                disabled={busy}
                onClick={() => {
                  if (confirm(t("confirmPurge"))) mutation.mutate("purge");
                }}
              >
                {t("purge")}
              </button>
            </details>
            {doc.status === "uploaded" && (
              <button disabled={busy} onClick={() => mutation.mutate("parse")}>
                {t("parse")}
              </button>
            )}
            <button
              disabled={busy}
              onClick={() =>
                mutation.mutate(
                  doc.status === "indexed"
                    ? "reindex"
                    : doc.status === "parsed"
                      ? "index"
                      : "ingest",
                )
              }
            >
              {t(
                doc.status === "indexed"
                  ? "reindex"
                  : doc.status === "parsed"
                    ? "index"
                    : "ingest",
              )}
              <ArrowUpRight size={13} />
            </button>
            <button
              className="icon-button"
              disabled={busy}
              onClick={() => setEditing(true)}
              aria-label={`${t("metadata")} ${doc.filename}`}
            >
              <Settings2 size={16} />
            </button>
            <button
              className="icon-button danger"
              disabled={busy}
              onClick={() => {
                if (confirm(t("confirmDelete"))) mutation.mutate("delete");
              }}
              aria-label={`${t("delete")} ${doc.filename}`}
            >
              <Trash2 size={16} />
            </button>
          </div>
        </td>
      </tr>
      {(doc.error || mutation.error) && (
        <tr>
          <td colSpan={4}>
            <ErrorBox error={mutation.error || doc.error} />
          </td>
        </tr>
      )}
      {editing && (
        <tr>
          <td colSpan={4}>
            <Modal
              title={`${t("metadata")} · ${doc.filename}`}
              onClose={() => setEditing(false)}
            >
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  mutation.mutate("metadata");
                }}
              >
                <MetadataForm
                  fields={fields}
                  values={metadata}
                  onChange={setMetadata}
                />
                {!fields.length && (
                  <p>
                    {t("schema")}: {t("optional")}
                  </p>
                )}
                <ErrorBox error={mutation.error} />
                <footer>
                  <button className="primary" disabled={busy}>
                    {t("save")}
                  </button>
                </footer>
              </form>
            </Modal>
          </td>
        </tr>
      )}
    </>
  );
}
export default function Knowledge({ kb, kbId, setKB }: Workspace) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const [editor, setEditor] = useState<"new" | "edit" | null>(null);
  const [search, setSearch] = useState("");
  const [metadata, setMetadata] = useState<Record<string, unknown>>({});
  const [uploads, setUploads] = useState<
    { name: string; status: string; error?: string; file?: File }[]
  >([]);
  const refresh = () => {
    void client.invalidateQueries({ queryKey: ["docs", kbId] });
    void client.invalidateQueries({ queryKey: ["tasks", kbId] });
  };
  const tasks = useQuery({
    queryKey: ["tasks", kbId],
    queryFn: () => api<Task[]>(`/knowledge-bases/${kbId}/tasks`),
    enabled: !!kb,
    refetchInterval: (q) =>
      q.state.data?.some((v) => active(v.status)) ? 1500 : false,
  });
  const docs = useQuery({
    queryKey: ["docs", kbId],
    queryFn: () => api<Doc[]>(`/knowledge-bases/${kbId}/documents`),
    enabled: !!kb,
    refetchInterval: tasks.data?.some((v) => active(v.status)) ? 1500 : false,
  });
  useEffect(() => {
    if (tasks.dataUpdatedAt)
      void client.invalidateQueries({ queryKey: ["docs", kbId] });
  }, [tasks.dataUpdatedAt, kbId, client]);
  // Refresh final document states when task polling observes completion.
  const visible = (docs.data || []).filter(
    (d) =>
      d.status !== "deleted" &&
      d.filename.toLowerCase().includes(search.toLowerCase()),
  );
  const deleteKB = useMutation({
    mutationFn: () => api(`/knowledge-bases/${kbId}`, { method: "DELETE" }),
    onSuccess: () => {
      setKB("");
      void client.invalidateQueries({ queryKey: ["kbs"] });
    },
  });
  async function upload(files: File[]) {
    const target = kbId;
    const values = { ...metadata };
    setUploads(
      files.map((file) => ({ name: file.name, status: "pending", file })),
    );
    for (const [index, file] of files.entries()) {
      const set = (status: string, error?: string) =>
        setUploads((previous) =>
          previous.map((item, i) =>
            i === index ? { ...item, status, error } : item,
          ),
        );
      set("running");
      try {
        const body = new FormData();
        body.append("file", file);
        body.append("metadata", JSON.stringify(values));
        await api(`/knowledge-bases/${target}/documents`, {
          method: "POST",
          body,
        });
        set("succeeded");
      } catch (error) {
        set("failed", String(error));
      }
    }
    void client.invalidateQueries({ queryKey: ["docs", target] });
  }
  return (
    <div className="page knowledge-page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">01 / {t("knowledge")}</span>
          <h1>{t("knowledgeTitle")}</h1>
          <p>{t("knowledgeDesc")}</p>
        </div>
        <button className="primary" onClick={() => setEditor("new")}>
          <Plus size={17} />
          {t("newKB")}
        </button>
      </div>
      {!kb ? (
        <Empty title={t("noKB")}>{t("noKBDesc")}</Empty>
      ) : (
        <>
          <div className="kb-heading">
            <div>
              <span className="kb-badge">
                <LibraryIcon />
              </span>
              <div>
                <h2>{kb.name}</h2>
                <p>{kb.description || t("grounded")}</p>
              </div>
            </div>
            <div>
              <button
                className="icon-button"
                aria-label={t("knowledgeBaseSettings")}
                onClick={() => setEditor("edit")}
              >
                <Settings2 size={18} />
              </button>
              <button
                className="icon-button danger"
                aria-label={t("delete")}
                disabled={deleteKB.isPending}
                onClick={() => {
                  if (confirm(t("confirmDelete"))) deleteKB.mutate();
                }}
              >
                <Trash2 size={18} />
              </button>
            </div>
          </div>
          <ErrorBox error={deleteKB.error} />
          <div className="stats">
            {[
              {
                label: "documents",
                value:
                  docs.data?.filter((d) => d.status !== "deleted").length || 0,
                Icon: FileText,
              },
              {
                label: "indexed",
                value:
                  docs.data?.filter((d) => d.status === "indexed").length || 0,
                Icon: CheckCheck,
              },
              {
                label: "chunks",
                value:
                  docs.data
                    ?.filter((d) => d.status !== "deleted")
                    .reduce((sum, d) => sum + d.chunk_count, 0) || 0,
                Icon: Blocks,
              },
            ].map(({ label, value, Icon }) => (
              <div className="stat" key={label}>
                <div>
                  <span>{t(label)}</span>
                  <strong>{value.toLocaleString()}</strong>
                </div>
                <Icon size={22} />
              </div>
            ))}
          </div>
          <section className="upload-area">
            <label
              className="dropzone"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (!uploads.some((u) => active(u.status)))
                  void upload(Array.from(e.dataTransfer.files));
              }}
            >
              <input
                type="file"
                multiple
                disabled={uploads.some((u) => active(u.status))}
                onChange={(e) => {
                  void upload(Array.from(e.target.files || []));
                  e.target.value = "";
                }}
                aria-label={t("upload")}
              />
              <span className="upload-icon">
                <UploadCloud size={25} />
              </span>
              <strong>{t("drop")}</strong>
              <span>{t("dropHint")}</span>
            </label>
            {!!kb.metadata_schema.fields.length && (
              <details className="advanced">
                <summary>{t("metadata")}</summary>
                <MetadataForm
                  fields={kb.metadata_schema.fields}
                  values={metadata}
                  onChange={setMetadata}
                />
              </details>
            )}
            {!!uploads.length && (
              <div className="upload-list" aria-label={t("uploadProgress")}>
                {uploads.map((u, i) => (
                  <div key={i}>
                    <span>{u.name}</span>
                    <Status value={u.status} />
                    {u.error && (
                      <>
                        <small className="danger">{u.error}</small>
                        <button onClick={() => u.file && upload([u.file])}>
                          {t("retry")}
                        </button>
                      </>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
          <section className="panel">
            <div className="panel-toolbar">
              <h2>
                {t("sources")} <span className="count">{visible.length}</span>
              </h2>
              <label className="search">
                <Search size={16} />
                <input
                  placeholder={t("searchDocs")}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </label>
            </div>
            <ErrorBox error={docs.error || tasks.error} />
            {docs.isPending ? (
              <Loading />
            ) : !visible.length ? (
              <Empty title={t("noDocs")}>{t("noDocsDesc")}</Empty>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>{t("file")}</th>
                      <th>{t("status")}</th>
                      <th>{t("chunks")}</th>
                      <th>{t("actions")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visible.map((doc) => (
                      <DocumentRow
                        key={doc.document_id}
                        doc={doc}
                        fields={kb.metadata_schema.fields}
                        task={tasks.data?.find(
                          (task) => task.document_id === doc.document_id,
                        )}
                        refresh={refresh}
                      />
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
      {editor && (
        <KBEditor
          kb={editor === "edit" ? kb : undefined}
          onClose={() => setEditor(null)}
          onSaved={(id) => {
            setKB(id);
            void client.invalidateQueries({ queryKey: ["kbs"] });
          }}
        />
      )}
    </div>
  );
}
function LibraryIcon() {
  return <Blocks size={22} />;
}
