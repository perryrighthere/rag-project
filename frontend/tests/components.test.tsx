import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { Answer, Evidence, EngineSelect } from "../src/components";
import i18n from "../src/i18n";
describe("answer and evidence boundaries", () => {
  it("renders model text without executing raw HTML and opens evidence", () => {
    const onEvidence = vi.fn();
    const { container } = render(
      <Answer
        onEvidence={onEvidence}
        result={{
          answer: "<img src=x onerror=alert(1)>\n\n**Grounded answer**",
          matches: [
            { chunk_id: "c1", text: "Evidence", heading_path: "Policy" },
          ],
        }}
      />,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText("Grounded answer")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Policy/ }));
    expect(onEvidence).toHaveBeenCalledWith("c1");
  });
  it("retains original evidence when switching interface language", async () => {
    render(
      <Evidence
        matches={[{ chunk_id: "c1", text: "原始资料 450 元", score: 0.9 }]}
        selected="c1"
      />,
    );
    await act(() => i18n.changeLanguage("en"));
    expect(screen.getByText("原始资料 450 元")).toBeInTheDocument();
    expect(screen.getByText(/Vector score/)).toBeInTheDocument();
    await act(() => i18n.changeLanguage("zh"));
    expect(screen.getByText(/向量分数/)).toBeInTheDocument();
  });
  it("disables engines whose infrastructure is unavailable", () => {
    render(
      <EngineSelect
        value="single"
        onChange={() => {}}
        options={[
          { id: "single", label: "Single", available: true },
          {
            id: "langgraph_pi",
            label: "Pi",
            available: false,
            reason: "Runner unavailable",
          },
        ]}
      />,
    );
    expect(screen.getByRole("option", { name: /Pi/ })).toBeDisabled();
  });
});

import AgentFlow, { toolCalls } from "../src/AgentFlow";
import type { RunEvent } from "../src/api";
describe("live agent observatory", () => {
  it("merges immutable tool updates without losing original code", () => {
    const events: RunEvent[] = [
      {
        stage: "pi_tool",
        tool: "sandbox_bash",
        tool_call_id: "one",
        status: "running",
        input: '{"command":"print(60)"}',
      },
      {
        stage: "pi_tool",
        tool: "sandbox_bash",
        tool_call_id: "one",
        status: "running",
        output: "6",
      },
      {
        stage: "pi_tool",
        tool: "sandbox_bash",
        tool_call_id: "one",
        status: "completed",
        output: "60",
      },
    ];
    const calls = toolCalls(events);
    expect(calls).toHaveLength(1);
    expect(calls[0][1]).toMatchObject({
      input: '{"command":"print(60)"}',
      output: "60",
      status: "completed",
    });
  });
  it("does not show cancelled agents as still working", async () => {
    await act(() => i18n.changeLanguage("en"));
    const { container } = render(
      <AgentFlow
        engine="langgraph_pi"
        run={{
          id: "cancelled",
          status: "cancelled",
          request: { query: "Q" },
          events: [{ stage: "agent", role: "Pi Analyst", status: "running" }],
        }}
      />,
    );
    expect(container.querySelector(".agent-node.running")).toBeNull();
    expect(container.querySelector(".agent-node.cancelled")).not.toBeNull();
    expect(container.querySelector(".is-live")).toBeNull();
  });
});
