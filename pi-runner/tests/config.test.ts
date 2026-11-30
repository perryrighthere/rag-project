import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { modelConfig } from "../src/config.js";
import { runnerToken } from "../src/auth.js";

test("job model settings remain independent and reject invalid endpoints", () => {
  const first = modelConfig({ base_url: "http://model-a/v1", model: "first", api_key: "key-a" });
  const second = modelConfig({ base_url: "http://model-b/v1", model: "second", api_key: "key-b" });
  assert.equal(first.model, "first");
  assert.equal(second.api_key, "key-b");
  for (const url of ["file:///tmp/model", "https://secret@example.com/v1", "http://model/v1?key=secret"]) {
    assert.throws(() => modelConfig({ base_url: url, model: "m", api_key: "key" }));
  }
  assert.throws(() => modelConfig({ base_url: "http://model/v1", model: "", api_key: "key" }));
});

test("default runner authentication persists a generated token and honors explicit tokens", () => {
  const directory = mkdtempSync(join(tmpdir(), "pi-auth-test-"));
  const previous = { token: process.env.PI_RUNNER_TOKEN, file: process.env.PI_RUNNER_TOKEN_FILE };
  try {
    delete process.env.PI_RUNNER_TOKEN;
    process.env.PI_RUNNER_TOKEN_FILE = join(directory, "token");
    const generated = runnerToken();
    assert.match(generated, /^[a-f0-9]{64}$/);
    assert.equal(runnerToken(), generated);
    assert.equal(readFileSync(process.env.PI_RUNNER_TOKEN_FILE, "utf8"), generated);
    process.env.PI_RUNNER_TOKEN = "explicit-token-with-at-least-24-characters";
    assert.equal(runnerToken(), process.env.PI_RUNNER_TOKEN);
  } finally {
    for (const [name, value] of [["PI_RUNNER_TOKEN", previous.token], ["PI_RUNNER_TOKEN_FILE", previous.file]]) {
      if (value === undefined) delete process.env[name!];
      else process.env[name!] = value;
    }
    rmSync(directory, { recursive: true, force: true });
  }
});
