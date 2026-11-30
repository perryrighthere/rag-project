/** Model credentials stay in the trusted runner and never enter sandbox evidence. */
export type ModelConfig = { base_url: string; model: string; api_key: string };
export function modelConfig(value?: unknown): ModelConfig {
  const candidate = value === undefined ? {
    base_url: process.env.PI_BASE_URL, model: process.env.PI_MODEL,
    api_key: process.env.PI_API_KEY || "EMPTY",
  } : value;
  if (!candidate || typeof candidate !== "object") throw new Error("Invalid Pi configuration");
  const config = candidate as ModelConfig;
  if (typeof config.base_url !== "string" || typeof config.model !== "string" || !config.model.trim() || config.model.length > 256 || typeof config.api_key !== "string" || config.api_key.length > 16384)
    throw new Error("Invalid Pi configuration");
  const url = new URL(config.base_url);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash)
    throw new Error("Invalid Pi configuration");
  return { base_url: config.base_url, model: config.model, api_key: config.api_key };
}
