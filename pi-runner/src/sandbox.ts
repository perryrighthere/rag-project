import { spawn } from "node:child_process";

export const IMAGE = process.env.PI_SANDBOX_IMAGE || "rag-pi-sandbox:local";
class DockerCommandError extends Error {
  constructor(message: string, readonly timedOut: boolean) { super(message); }
}
export function docker(
  args: string[],
  input = "",
  timeout = 30000,
  onOutput?: (output: string) => void,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const child = spawn("docker", args, { stdio: ["pipe", "pipe", "pipe"] });
    let output = "";
    let expired = false;
    const collect = (data: Buffer) => {
      if (output.length < 16000) {
        output += data.toString().slice(0, 16000 - output.length);
        onOutput?.(output);
      }
    };
    child.stdout.on("data", collect);
    child.stderr.on("data", collect);
    const timer = setTimeout(() => {
      expired = true;
      child.kill("SIGKILL");
    }, timeout);
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (expired || code !== 0)
        reject(
          new DockerCommandError(
            expired
              ? "Sandbox command timed out"
              : output || `Docker exit ${code}`,
            expired || code === 137 || code === 124,
          ),
        );
      else resolve(output);
    });
    child.stdin.on("error", () => {});
    child.stdin.end(input);
  });
}

export function containerArguments(name: string): string[] {
  return [
    "create",
    "--name",
    name,
    "--label",
    "rag.pi.sandbox=true",
    "--network",
    "none",
    "--user",
    "10001:10001",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--cpus",
    "1",
    "--memory",
    "512m",
    "--memory-swap",
    "512m",
    "--pids-limit",
    "64",
    "--tmpfs",
    "/workspace:rw,nosuid,nodev,size=64m,uid=10001,gid=10001,mode=0700",
    "--tmpfs",
    "/tmp:rw,nosuid,nodev,size=16m,uid=10001,gid=10001,mode=0700",
    "--workdir",
    "/workspace",
    "--env",
    "HOME=/workspace",
    IMAGE,
    "sleep",
    "240",
  ];
}

// This script runs inside the sandbox. JSON goes through stdin, never through a host shell.
const FILE_OPERATION = `import json,pathlib,sys
p=json.load(sys.stdin)
root=pathlib.Path('/workspace')
path=(root/p['path']).resolve()
if not path.is_relative_to(root): raise ValueError('Path must stay inside /workspace')
if p['op']=='read':
 if path.stat().st_size>1000000: raise ValueError('File is too large')
 print(path.read_text()[:16000])
else:
 path.parent.mkdir(parents=True,exist_ok=True)
 content=p.get('content','')
 if p['op']=='edit':
  if path.stat().st_size>1000000: raise ValueError('File is too large')
  content=path.read_text()
  if content.count(p['old'])!=1: raise ValueError('Edit requires one exact match')
  content=content.replace(p['old'],p['content'],1)
 path.write_text(content)
 print('Saved '+str(path))`;

export class Sandbox {
  constructor(readonly name: string) {}
  async create(evidence: unknown) {
    await docker(containerArguments(this.name));
    await docker(["start", this.name]);
    await this.file("write", {
      path: "evidence.json",
      content: JSON.stringify(evidence),
    });
  }
  async file(op: string, params: Record<string, unknown>) {
    return docker(
      ["exec", "-i", this.name, "python", "-c", FILE_OPERATION],
      JSON.stringify({ ...params, op }),
    );
  }
  async bash(command: string, onOutput?: (output: string) => void) {
    try {
      return await docker(
        [
          "exec",
          this.name,
          "timeout",
          "--signal=KILL",
          "30s",
          "sh",
          "-c",
          command,
        ],
        "",
        32000,
        onOutput,
      );
    } catch (error) {
      // A code error is recoverable: Pi can inspect and fix its file. A timeout must
      // terminate the container because killing docker exec alone leaves child processes.
      if (error instanceof DockerCommandError && error.timedOut) await this.remove();
      throw error;
    }
  }
  async remove() {
    await docker(["rm", "-f", this.name]).catch(() => {});
  }
}
