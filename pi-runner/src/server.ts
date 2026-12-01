import { createServer } from "node:http";
import { timingSafeEqual } from "node:crypto";
import { analyze, type Input, type Job } from "./agent.js";
import { docker, IMAGE } from "./sandbox.js";

import { runnerToken } from "./auth.js";
import { modelConfig } from "./config.js";

const token = runnerToken();
const jobs = new Map<string, Job>();
const configured = Boolean(process.env.PI_BASE_URL && process.env.PI_MODEL);
let resetting = false;
const previous = await docker([
  "ps",
  "-aq",
  "--filter",
  "label=rag.pi.sandbox=true",
]);
for (const id of previous.trim().split(/\s+/).filter(Boolean))
  await docker(["rm", "-f", id]);

const server = createServer(async (req, res) => {
  const reply = (status: number, body: unknown) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(body));
  };
  const supplied = Buffer.from(req.headers.authorization || "");
  const expected = Buffer.from(`Bearer ${token}`);
  if (
    supplied.length !== expected.length ||
    !timingSafeEqual(supplied, expected)
  ) {
    reply(401, { error: "Unauthorized" });
    return;
  }
  const path = new URL(req.url || "/", "http://runner").pathname;
  try {
    if (req.method === "GET" && path === "/health") {
      const image = await docker(["image", "inspect", IMAGE]).then(
        () => true,
        () => false,
      );
      reply(200, { ready: configured && image, sandbox_ready: image, accepts_model_config: true });
      return;
    }
    if (req.method === "POST" && path === "/jobs") {
      if (resetting) { reply(503, { error: "Runner resetting" }); return; }
      let bytes = 0;
      const chunks: Buffer[] = [];
      for await (const chunk of req) {
        bytes += chunk.length;
        if (bytes > 1000000) {
          reply(413, { error: "Input too large" });
          return;
        }
        chunks.push(chunk);
      }
      const input = JSON.parse(Buffer.concat(chunks).toString()) as Input;
      if (
        !/^[a-f0-9]{32}$/.test(input.id) ||
        (input.max_model_calls !== undefined && (!Number.isInteger(input.max_model_calls) || input.max_model_calls < 1 || input.max_model_calls > 100)) ||
        typeof input.query !== "string" ||
        input.query.length > 4000 ||
        typeof input.evidence_map !== "string" ||
        !Array.isArray(input.evidence) ||
        input.evidence.length > 100 ||
        input.evidence.some(
          (e) => typeof e.chunk_id !== "string" || typeof e.text !== "string",
        )
      ) {
        reply(400, { error: "Invalid job input" });
        return;
      }
      const model = modelConfig(input.model_config);
      if (jobs.has(input.id)) {
        reply(409, { error: "Duplicate job" });
        return;
      }
      if ([...jobs.values()].filter((j) => !j.finished).length >= 2) {
        reply(429, { error: "Runner busy" });
        return;
      }
      const job: Job = {
        status: "running",
        events: [],
        cancel: async () => {
          job.status = "cancelled";
        },
      };
      jobs.set(input.id, job);
      job.done = analyze(input, job, model);
      reply(202, { id: input.id });
      return;
    }
    if (req.method === "DELETE" && path === "/jobs") {
      resetting = true;
      try {
        await Promise.all([...jobs.values()].map(job => job.cancel()));
        await Promise.all([...jobs.values()].map(job => job.done));
        jobs.clear();
        reply(200, { cleared: true });
      } finally { resetting = false; }
      return;
    }
    const match = path.match(/^\/jobs\/([a-f0-9]{32})$/);
    const job = match && jobs.get(match[1]);
    if (!job) {
      reply(404, { error: "Job not found" });
      return;
    }
    if (req.method === "DELETE") await job.cancel();
    else if (req.method !== "GET") {
      reply(405, { error: "Method not allowed" });
      return;
    }
    // Append-only events include tool starts and output while a command is running.
    reply(200, {
      status: job.status,
      result: job.result,
      metrics: {
        model: job.model,
        model_calls: job.model_calls || 0,
        usage: job.total_tokens ? {total_tokens: job.total_tokens} : null,
        tool_calls: new Set(job.events.map(e => e.tool_call_id)).size,
      },
      error: job.error,
      events: job.events,
    });
  } catch {
    reply(400, { error: "Invalid request or runner unavailable" });
  }
});
const sweeper = setInterval(() => {
  for (const [id, job] of jobs)
    if (job.finished && Date.now() - job.finished > 600000) jobs.delete(id);
}, 60000);
server.listen(8081, "0.0.0.0");
for (const signal of ["SIGTERM", "SIGINT"] as const)
  process.on(signal, async () => {
    server.close();
    clearInterval(sweeper);
    await Promise.allSettled(
      [...jobs.values()].filter((j) => !j.finished).map((j) => j.cancel()),
    );
    await Promise.allSettled([...jobs.values()].map((j) => j.done));
    process.exit(0);
  });
