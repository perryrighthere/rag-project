import { test, expect } from "@playwright/test";
async function fixture(page: import("@playwright/test").Page) {
  const kb = {
    kb_id: "kb1",
    name: "Campus policies",
    description: "A shared source of truth for campus life.",
    metadata_schema: { fields: [] },
    chunking_config: { chunk_size: 800, chunk_overlap: 100 },
  };
  let docs = [
    {
      document_id: "d1",
      filename: "Travel reimbursement.pdf",
      status: "indexed",
      chunk_count: 24,
      metadata: { department: "Finance" },
    },
  ];
  const result = {
    answer: "The limit is **450 yuan** per night [c1].",
    matches: [
      {
        chunk_id: "c1",
        heading_path: "Travel policy / Accommodation",
        source_uri: "teaching://travel",
        text: "住宿上限每晚450元。",
        score: 0.91,
      },
    ],
    agent_trace: [
      { role: "Pi Analyst", content: "Compared the limits in c1." },
    ],
  };
  let conversations: any[] = [];
  const runs: any[] = [];
  const polls = new Map<string, number>();
  let reportCreated = false;
  const report = {
    id: "exp1",
    status: "succeeded",
    created_at: "2026-11-30T09:00:00Z",
    elapsed_ms: 312,
    request: { query: "Accommodation limit?", orchestrator: "langgraph_pi" },
    ...result,
  };
  await page.addInitScript(() => {
    localStorage.setItem("rag-language", "en");
    localStorage.setItem("rag-kb", "kb1");
  });
  await page.route("**/api/**", async (route) => {
    const req = route.request(),
      path = new URL(req.url()).pathname.replace("/api", "");
    if (path.endsWith("/events")) {
      await route.abort();
      return;
    }
    let body: unknown = {};
    if (path === "/knowledge-bases") body = [kb];
    else if (path === "/capabilities")
      body = {
        orchestrators: [
          { id: "single", label: "Single agent", available: true },
          { id: "langgraph_pi", label: "LangGraph + Pi", available: true },
        ],
      };
    else if (path.endsWith("/documents") && req.method() === "POST") {
      docs.push({
        document_id: "d2",
        filename: "New policy.txt",
        status: "uploaded",
        chunk_count: 0,
        metadata: { department: "Finance" },
      });
      body = docs[1];
    } else if (path.endsWith("/documents")) body = docs;
    else if (path.endsWith("/tasks")) body = [];
    else if (/\/documents\/d2\/(ingest|index)/.test(path)) {
      docs[1] = { ...docs[1], status: "indexed", chunk_count: 3 };
      body = { task_id: "task2", status: "succeeded" };
    } else if (path === "/conversations" && req.method() === "POST") {
      const c = {
        id: "conv1",
        kb_id: "kb1",
        active_run_id: null,
        title: req.postDataJSON().title,
      };
      conversations = [c];
      body = c;
    } else if (path === "/conversations") body = conversations;
    else if (path === "/conversations/conv1/messages") {
      const run = {
        id: `run${runs.length + 1}`,
        status: "pending",
        request: req.postDataJSON(),
        result,
        events: [
          {
            stage: "pi_tool",
            tool: "sandbox_bash",
            status: "completed",
            input: "print(450)",
            output: "450",
          },
        ],
      };
      runs.push(run);
      body = run;
    } else if (path === "/conversations/conv1")
      body = { ...conversations[0], runs };
    else if (path.startsWith("/runs/")) {
      const run = runs.find((r) => r.id === path.split("/")[2]);
      const count = (polls.get(run.id) || 0) + 1;
      polls.set(run.id, count);
      run.status = count >= 2 ? "succeeded" : "running";
      body = run;
    } else if (path === "/teaching/dataset")
      body = {
        description:
          "Five fictional campus policy documents for learning retrieval.",
        documents: [
          { id: "travel", title: "Travel policy", markdown: "住宿上限450元。" },
        ],
        questions: [{ query: "Accommodation limit?" }],
      };
    else if (path === "/teaching/experiments" && req.method() === "POST") {
      reportCreated = true;
      body = report;
    } else if (path === "/teaching/experiments")
      body = reportCreated ? [report] : [];
    else if (path === "/teaching/experiments/exp1") body = report;
    else if (path.endsWith("/markdown")) {
      await route.fulfill({
        contentType: "text/markdown",
        body: "# Report",
        headers: { "Content-Disposition": 'attachment; filename="exp1.md"' },
      });
      return;
    }
    await route.fulfill({ json: body });
  });
}
async function navigate(page: import("@playwright/test").Page, name: string) {
  const menu = page.getByRole("button", { name: "Open navigation" });
  if (await menu.isVisible()) await menu.click();
  await page.getByRole("link", { name, exact: true }).click();
}
test("document upload, processing and responsive knowledge page", async ({
  page,
}, info) => {
  await fixture(page);
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Your knowledge, connected." }),
  ).toBeVisible();
  await page.getByLabel("Upload documents").setInputFiles({
    name: "New policy.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("policy"),
  });
  await expect(
    page.getByRole("cell", { name: /^New policy.txt department:/ }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Process", exact: true }).click();
  await expect(page.getByText("Indexed", { exact: true })).toHaveCount(2);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.screenshot({
    path: `../output/playwright/knowledge-${info.project.name}.png`,
    fullPage: true,
  });
  await page.getByRole("button", { name: "Language" }).click();
  await expect(
    page.getByRole("heading", { name: "连接知识，发现价值。" }),
  ).toBeVisible();
});
test("saved conversation, Pi activity, citations and follow-up", async ({
  page,
}, info) => {
  await fixture(page);
  await page.goto("/");
  await navigate(page, "Conversations");
  await page.getByLabel("Answer engine").selectOption("langgraph_pi");
  await page
    .getByLabel("Ask a question about your knowledge…")
    .fill("Accommodation limit?");
  await page
    .getByRole("button", { name: "Send question", exact: true })
    .click();
  await expect(page.getByText("Working with your sources…")).toBeVisible();
  await expect(page.getByText("450 yuan", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /1 · Travel policy/ }).click();
  await expect(page.getByText("住宿上限每晚450元。")).toBeVisible();
  await page.screenshot({
    path: `../output/playwright/chat-${info.project.name}.png`,
    fullPage: true,
  });
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page
    .getByLabel("Ask a question about your knowledge…")
    .fill("And for two nights?");
  await page
    .getByRole("button", { name: "Send question", exact: true })
    .click();
  await expect(page.getByText("450 yuan", { exact: true })).toHaveCount(2);
  await page.reload();
  await expect(
    page.getByLabel("Ask a question about your knowledge…"),
  ).toBeVisible();
  if (
    await page.getByRole("button", { name: "Recent conversations" }).isVisible()
  )
    await page.getByRole("button", { name: "Recent conversations" }).click();
  await page
    .getByRole("button", { name: "Accommodation limit?", exact: true })
    .click();
  await expect(page.getByText("450 yuan", { exact: true })).toHaveCount(2);
});
test("experiment, report inspection and export", async ({ page }, info) => {
  await fixture(page);
  await page.goto("/");
  await navigate(page, "Experiments");
  await page
    .getByLabel("Ask a question about your knowledge…")
    .fill("Accommodation limit?");
  await page.getByLabel("Experiment mode").selectOption("chat");
  await page.getByLabel("Answer engine").selectOption("langgraph_pi");
  await page.getByRole("button", { name: "Run experiment" }).click();
  await expect(page.getByText("450 yuan", { exact: true })).toBeVisible();
  await navigate(page, "Reports");
  await page.getByRole("button", { name: /Accommodation limit/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.screenshot({
    path: `../output/playwright/report-${info.project.name}.png`,
    fullPage: true,
  });
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export Markdown" }).click();
  expect((await download).suggestedFilename()).toBe("exp1.md");
});
