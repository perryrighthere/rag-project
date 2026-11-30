import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import Settings from "../src/Settings";
import i18n from "../src/i18n";

afterEach(() => vi.unstubAllGlobals());

it("fills missing settings without replacing existing connections or credentials", async () => {
  await act(() => i18n.changeLanguage("en"));
  const configuration = {
    values: { chat_base_url: null, chat_model: "existing-model", chat_timeout: 90 },
    secrets: { chat_api_key: true },
    defaults: { chat_base_url: "https://api.openai.com/v1", chat_model: "another-model", chat_timeout: 60, chat_api_key: "must-not-use" },
    pending_restart: [],
    fields: [
      { name: "chat_base_url", group: "chat", schema: { type: "string" } },
      { name: "chat_model", group: "chat", schema: { type: "string" } },
      { name: "chat_timeout", group: "chat", schema: { type: "number" } },
      { name: "chat_api_key", group: "chat", secret: true, schema: { type: "string" } },
    ],
  };
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => configuration });
  vi.stubGlobal("fetch", fetcher);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><Settings /></QueryClientProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "Fill empty fields with defaults" }));
  expect(screen.getByLabelText("LLM base URL")).toHaveValue("https://api.openai.com/v1");
  expect(screen.getByLabelText("Model")).toHaveValue("existing-model");
  expect(screen.getByLabelText("Chat timeout")).toHaveValue(90);
  expect(screen.getByLabelText("LLM API key")).toHaveValue("");
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith(expect.stringContaining("/settings"), expect.objectContaining({ method: "PATCH", body: JSON.stringify({ chat_base_url: "https://api.openai.com/v1" }) })));
});
