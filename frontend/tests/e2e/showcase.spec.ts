import { test, expect } from "@playwright/test";

async function fixture(page: import("@playwright/test").Page) {
  const kb = {
    kb_id: "demo-kb",
    name: "Orbit Cloud · Service operations",
    metadata_schema: { fields: [] },
    chunking_config: { chunk_size: 650, chunk_overlap: 80 },
  };
  const doc = {
    document_id: "demo-doc",
    filename: "02_Monthly_metrics.md",
    status: "indexed",
    chunk_count: 2,
    metadata: { department: "Platform", year: 2025 },
    parsed_document: {
      markdown_text:
        "# Monthly metrics\n\nAvailability is measured monthly.\n\n## April\n51 minutes of unplanned downtime.\n\n| Month | Minutes |\n| --- | --- |\n| April | 51 |",
    },
  };
  const chunks = [
    {
      chunk_id: "c1",
      chunk_index: 0,
      text: "# Monthly metrics\n\n| Month | Days | Downtime |\n| --- | --- | --- |\n| April | 30 | 51 minutes |",
      heading_path: "Monthly metrics / April",
      metadata: doc.metadata,
      source_uri: "demo://operations/2.0.0/monthly-metrics",
      embedding_model: "demo-embedding",
      embedding_dim: 1024,
    },
    {
      chunk_id: "c2",
      chunk_index: 1,
      text: "Planned maintenance is excluded from the error budget.",
      heading_path: "Monthly metrics / Interpretation",
      metadata: doc.metadata,
    },
  ];
  const query =
    "Calculate the April error budget using Python and cite the evidence.";
  const demo = {
    enabled: true,
    session_id: "test-session",
    phase: "ready",
    indexed: 13,
    total: 13,
    collections: [
      {
        kb_id: kb.kb_id,
        id: "operations",
        title: "星河云 · 服务运营",
        title_en: kb.name,
        questions: [
          {
            id: "slo",
            title: "Pi 核验错误预算",
            title_en: "Calculate SLO budgets with Pi",
            query,
            filters: { year: 2025 },
            orchestrator: "langgraph_pi",
          },
          {
            id: "incident",
            title: "协同审查",
            title_en: "Review incidents together",
            query: "Review the incidents",
            filters: {},
            orchestrator: "langgraph_multi",
          },
        ],
      },
    ],
  };
  const events = [
    ...["receive_query", "build_metadata_filter", "retrieve", "rerank"].map(
      (stage, i) => ({ stage, status: "completed", sequence: i + 1 }),
    ),
    {
      stage: "agent",
      role: "Query Analyst",
      status: "completed",
      content: "Identify the monthly SLO and counted downtime.",
      sequence: 5,
    },
    {
      stage: "agent",
      role: "Evidence Mapper",
      status: "completed",
      content: "c1: April has 30 days and 51 minutes of downtime.",
      sequence: 6,
    },
    { stage: "agent", role: "Pi Analyst", status: "running", sequence: 7 },
    {
      stage: "pi_tool",
      tool: "sandbox_bash",
      tool_call_id: "tool1",
      status: "running",
      input: JSON.stringify({
        command: "python -u -c 'print(30*24*60*0.001-51)'",
      }),
      sequence: 8,
    },
  ];
  const run = {
    id: "live-run",
    status: "running",
    request: { query, orchestrator: "langgraph_pi" },
    events,
  };
  const result = {
    answer: "April exceeded its error budget by **7.8 minutes** [c1].",
    matches: [{ chunk_id: "c1", text: chunks[0].text }],
    agent_trace: [
      {
        role: "Citation Reviewer",
        content: "Checked the calculation against c1.",
      },
    ],
  };
  const completed = {
    ...run,
    status: "succeeded",
    events: [
      ...events,
      {
        ...events.at(-1),
        status: "completed",
        output: "-7.8",
        elapsed_ms: 600,
        sequence: 9,
      },
      {
        stage: "agent",
        role: "Pi Analyst",
        status: "completed",
        content: "Remaining budget: -7.8 minutes.",
        sequence: 10,
      },
      {
        stage: "agent",
        role: "Answer Writer",
        status: "completed",
        content: result.answer,
        sequence: 11,
      },
      {
        stage: "agent",
        role: "Citation Reviewer",
        status: "completed",
        content: "Checked the calculation against c1.",
        sequence: 12,
      },
    ],
    result,
  };
  let started = false,
    finished = false;
  await page.addInitScript(() => {
    localStorage.setItem("rag-language", "en");
    localStorage.setItem("rag-kb", "stale-kb-before-reset");
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname.replace("/api", "");
    if (path.endsWith("/events")) {
      await new Promise((resolve) => setTimeout(resolve, 1800));
      finished = true;
      await route.fulfill({
        contentType: "text/event-stream",
        body: `id: 12\nevent: progress\ndata: ${JSON.stringify({ events: completed.events.slice(8), status: "succeeded" })}\n\nevent: result\ndata: ${JSON.stringify(completed)}\n\n`,
      });
      return;
    }
    let body: unknown = {};
    if (path === "/demo") body = demo;
    else if (path === "/knowledge-bases") body = [kb];
    else if (path === "/capabilities")
      body = {
        orchestrators: [
          { id: "langgraph_multi", label: "LangGraph team", available: true },
          { id: "langgraph_pi", label: "LangGraph + Pi", available: true },
        ],
      };
    else if (path.endsWith("/documents/page"))
      body = {
        documents: [doc],
        total: 1,
        offset: 0,
        chunk_count: chunks.length,
        indexed: 1,
      };
    else if (path.endsWith("/chunks/page")) {
      const q = new URL(route.request().url()).searchParams.get("q") || "";
      const filtered = chunks.filter((c) =>
        (c.text + c.heading_path).toLowerCase().includes(q.toLowerCase()),
      );
      body = { chunks: filtered, total: filtered.length, offset: 0 };
    } else if (path.endsWith("/documents")) body = [doc];
    else if (path === "/documents/demo-doc") body = doc;
    else if (path.endsWith("/chunks")) body = { chunks };
    else if (path === "/conversations" && route.request().method() === "POST")
      body = { id: "studio-conv", kb_id: kb.kb_id, title: query };
    else if (path === "/conversations") body = [];
    else if (path.endsWith("/messages")) {
      started = true;
      body = run;
    } else if (path === "/runs/live-run") body = finished ? completed : run;
    await route.fulfill({
      contentType: "application/json",
      body: JSON.stringify(body),
    });
  });
  return {
    started: () => started,
    restart: () => {
      demo.session_id = "new-startup-session";
    },
  };
}

test("explores stored chunks and source after startup replaces stale KB selection", async ({
  page,
}, info) => {
  await fixture(page);
  await page.goto("/#/dataset");
  await expect(
    page.getByRole("heading", { name: "See what your agents see." }),
  ).toBeVisible();
  await expect(page.locator(".chunk-detail")).toContainText("51 minutes");
  await expect(page.locator(".chunk-provenance")).toContainText(
    "demo-embedding",
  );
  await page
    .getByRole("textbox", { name: "Search within chunks…" })
    .fill("maintenance");
  await expect(page.locator(".chunk-detail")).toContainText(
    "Planned maintenance",
  );
  await expect(page.locator(".chunk-choice")).toHaveCount(1);
  await page.getByRole("tab", { name: "Source document" }).click();
  await expect(page.locator(".source-markdown")).toContainText(
    "Availability is measured monthly",
  );
  await expect(page.getByRole("columnheader", { name: "Month" })).toBeVisible();
  await page.getByRole("tab", { name: "Knowledge chunks" }).click();
  await page.getByRole("textbox", { name: "Search within chunks…" }).fill("");
  await page.screenshot({
    path: `../output/playwright/dataset-${info.project.name}.png`,
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("streams actual role handoffs and Pi tool output into the studio", async ({
  page,
}, info) => {
  const { started, restart } = await fixture(page);
  await page.goto("/#/studio");
  await expect(
    page.getByText("Workflow preview", { exact: true }),
  ).toBeVisible();
  expect(started()).toBe(false);
  await page
    .getByRole("button", { name: /Calculate SLO budgets with Pi/ })
    .click();
  await expect(page.getByLabel("Metadata filters (JSON)")).toHaveValue(
    '{\n  "year": 2025\n}',
  );
  await page.getByRole("button", { name: "Run agents" }).click();
  await expect(page.getByText("Live execution", { exact: true })).toBeVisible();
  await expect(page.locator(".pi-console")).toContainText("python -u");
  await expect(
    page.getByRole("button", { name: "Stop generation" }),
  ).toBeVisible();
  await expect(page.locator(".studio-answer")).toContainText("7.8 minutes");
  await expect(page.locator(".console-panes")).toContainText("-7.8");
  await page.getByRole("button", { name: /02 Evidence mapper/ }).click();
  await expect(page.locator(".role-output")).toContainText(
    "c1: April has 30 days",
  );
  await page.screenshot({
    path: `../output/playwright/studio-${info.project.name}.png`,
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  restart();
  await expect(page.getByText("Workflow preview", { exact: true })).toBeVisible(
    { timeout: 15000 },
  );
  await expect(page.locator(".studio-answer")).toHaveCount(0);
});

test("opens an exact citation on the last page of a 10,000-chunk document", async ({
  page,
}) => {
  await fixture(page);
  await page.route("**/documents/demo-doc/chunks/page?**", (route) => {
    const params = new URL(route.request().url()).searchParams;
    const offset =
      params.get("anchor") === "chunk_9999"
        ? 9960
        : Number(params.get("offset"));
    const chunks = Array.from({ length: 40 }, (_, i) => ({
      chunk_id: `chunk_${offset + i}`,
      chunk_index: offset + i,
      text: `Passage ${offset + i}`,
      heading_path: "Ledger",
      metadata: {},
    }));
    return route.fulfill({ json: { total: 10000, offset, chunks } });
  });
  await page.goto("/#/dataset?document=demo-doc&chunk=chunk_9999");
  await expect(page.locator(".chunk-detail")).toContainText("Passage 9999");
  await expect(page.locator(".chunk-choice")).toHaveCount(40);
  await page
    .locator(".chunk-search")
    .getByRole("button", { name: "←" })
    .click();
  await expect(page.locator(".chunk-detail")).toContainText("Passage 9920");
});
