import assert from "node:assert/strict";
import test from "node:test";
import { randomUUID } from "node:crypto";
import { containerArguments, Sandbox } from "../src/sandbox.js";
import { parseResult } from "../src/agent.js";

test("sandbox has no host mounts, network, privileges, or secrets", () => {
  const args = containerArguments("fixture");
  assert.equal(args[args.indexOf("--network") + 1], "none");
  assert.ok(args.includes("--read-only"));
  assert.ok(args.includes("no-new-privileges"));
  assert.equal(args.includes("--privileged"), false);
  assert.equal(args.includes("--volume"), false);
  assert.equal(args.includes("--mount"), false);
  assert.equal(args[args.indexOf("--memory") + 1], "512m");
  assert.equal(args.filter((a) => a === "--env").length, 1);
});
test("Pi cannot cite unprovided evidence", () => {
  const input = {
    id: "x",
    query: "q",
    evidence_map: "",
    evidence: [{ chunk_id: "c1", text: "100" }],
  };
  assert.throws(() =>
    parseResult('{"analysis":"answer","chunk_ids":["invented"]}', input),
  );
  assert.deepEqual(
    parseResult('{"analysis":"answer","chunk_ids":["c1"]}', input).chunk_ids,
    ["c1"],
  );
});
test(
  "real Docker sandbox isolates files, network, environment and cleans up",
  { skip: !process.env.PI_DOCKER_TESTS },
  async () => {
    const sandbox = new Sandbox(`rag-pi-test-${randomUUID()}`);
    try {
      await sandbox.create([{ chunk_id: "c1", text: "100" }]);
      await sandbox.file("write", {
        path: "answer.py",
        content: "print(100 - 40)",
      });
      assert.equal((await sandbox.bash("python answer.py")).trim(), "60");
      await assert.rejects(sandbox.bash("python -c 'raise ValueError(\"fixable\")'"));
      assert.equal((await sandbox.bash("python answer.py")).trim(), "60", "A code error must allow a subsequent repair/run");
      const output = await sandbox.bash(
        `python -c "import os,socket; assert os.getuid()==10001; assert 'PI_API_KEY' not in os.environ; assert not os.path.exists('/var/run/docker.sock'); assert not os.path.exists('/app'); s=socket.socket(); s.settimeout(1); assert s.connect_ex(('1.1.1.1',443)) != 0; print('isolated')"`,
      );
      assert.match(output, /isolated/);
      await assert.rejects(sandbox.file("read", { path: "../../etc/passwd" }));
    } finally {
      await sandbox.remove();
    }
    await assert.rejects(sandbox.bash("true"));
  },
);

test(
  "Pi SDK runs a sandbox tool against a local fake model and returns cited analysis",
  { skip: !process.env.PI_DOCKER_TESTS },
  async () => {
    const { createServer } = await import("node:http");
    const { analyze } = await import("../src/agent.js");
    const requests: Record<string, unknown>[] = [];
    const model = createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      const payload = JSON.parse(body);
      requests.push(payload);
      const hasToolResult = payload.messages.some(
        (m: { role: string }) => m.role === "tool",
      );
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      const delta = hasToolResult
        ? {
            content: '{"analysis":"Remaining budget is 60","chunk_ids":["c1"]}',
          }
        : {
            role: "assistant",
            tool_calls: [
              {
                index: 0,
                id: "call_1",
                type: "function",
                function: {
                  name: "sandbox_bash",
                  arguments: '{"command":"python -c \\"print(100-40)\\""}',
                },
              },
            ],
          };
      if (!hasToolResult)
        delta.tool_calls![0].function.arguments = JSON.stringify({
          command: 'python -c "print(100-40)"',
        });
      res.write(
        `data: ${JSON.stringify({ id: "completion", object: "chat.completion.chunk", created: 1, model: "fake", choices: [{ index: 0, delta, finish_reason: null }] })}\n\n`,
      );
      res.write(
        `data: ${JSON.stringify({ id: "completion", object: "chat.completion.chunk", created: 1, model: "fake", choices: [{ index: 0, delta: {}, finish_reason: hasToolResult ? "stop" : "tool_calls" }] })}\n\n`,
      );
      res.end("data: [DONE]\n\n");
    });
    await new Promise<void>((resolve) => model.listen(0, "127.0.0.1", resolve));
    const address = model.address() as { port: number };
    const previous = {
      base: process.env.PI_BASE_URL,
      model: process.env.PI_MODEL,
      key: process.env.PI_API_KEY,
    };
    process.env.PI_BASE_URL = "http://unused-environment-model.invalid/v1";
    process.env.PI_MODEL = "fake";
    process.env.PI_API_KEY = "fake-key";
    const job: import("../src/agent.js").Job = {
      status: "running",
      events: [],
      cancel: async () => {},
    };
    try {
      await analyze(
        {
          id: randomUUID().replaceAll("-", ""),
          model_config: { base_url: `http://127.0.0.1:${address.port}/v1`, model: "fake", api_key: "job-key" },
          query: "Remaining budget?",
          evidence_map: "c1 budget 100 spend 40",
          evidence: [{ chunk_id: "c1", text: "Budget 100 spend 40" }],
        },
        job,
      );
      assert.equal(job.status, "succeeded", job.error);
      assert.equal(job.events[0].tool, "sandbox_bash");
      assert.equal(job.events[0].status, "running");
      assert.equal(job.events[0].output, undefined);
      assert.equal(job.events.at(-1)?.status, "completed");
      assert.match(String(job.events.at(-1)?.output), /60/);
      assert.ok(job.events.every(e => e.tool_call_id === "call_1"));
      assert.equal(requests.length, 2);
      assert.equal(job.model_calls, 2);
      assert.equal(job.model, "fake");
      assert.deepEqual(
        (requests[0].tools as { function: { name: string } }[])
          .map((t) => t.function.name)
          .sort(),
        ["sandbox_bash", "sandbox_edit", "sandbox_read", "sandbox_write"],
      );
    } finally {
      process.env.PI_BASE_URL = previous.base;
      process.env.PI_MODEL = previous.model;
      process.env.PI_API_KEY = previous.key;
      await new Promise<void>((resolve) => model.close(() => resolve()));
    }
  },
);
