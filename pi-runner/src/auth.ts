import { randomBytes } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

export function runnerToken(): string {
  let token = process.env.PI_RUNNER_TOKEN;
  const path = process.env.PI_RUNNER_TOKEN_FILE;
  if (!token && path) {
    try {
      // Readable by the non-root API through its read-only volume mount.
      writeFileSync(path, randomBytes(32).toString("hex"), { flag: "wx", mode: 0o444 });
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
    token = readFileSync(path, "utf8").trim();
  }
  if (!token || token.length < 24) throw new Error("PI_RUNNER_TOKEN must contain at least 24 characters");
  return token;
}
