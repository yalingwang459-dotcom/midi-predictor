import { LocalNextEngine } from "./backend/local-next.js";
import http from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  backendConfig,
  generatePrediction,
  PredictionError,
} from "./backend/predict.js";

const root = path.resolve(fileURLToPath(new URL("./public/", import.meta.url)));
const json = (res, status, data) => {
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(JSON.stringify(data));
};
async function readJson(req) {
  if (!req.headers["content-type"]?.startsWith("application/json"))
    throw new PredictionError("请求须使用 application/json", 415);
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > 256000) throw new PredictionError("请求过大", 413);
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw new PredictionError("请求 JSON 格式无效", 400);
  }
}
export function createServer({
  config = backendConfig(),
  predict = generatePrediction,
  localEngine = new LocalNextEngine(),
} = {}) {
  let active = 0;
  return http.createServer(async (req, res) => {
    const pathname = new URL(req.url, "http://localhost").pathname;
    if (pathname === "/api/local/status" && req.method === "GET") {
      json(res, 200, await localEngine.status());
      return;
    }
    if (pathname === "/api/config" && req.method === "GET") {
      json(res, 200, {
        ai_configured: !!config.apiKey,
        model: config.model,
        app_version: "0.4-music-evidence",
      });
      return;
    }
    if (
      [
        "/api/predict",
        "/api/agent",
        "/api/local/next",
        "/api/local/arrange",
        "/api/local/install-arranger",
      ].includes(pathname)
    ) {
      if (req.method !== "POST") {
        json(res, 405, { error: "请使用 POST 请求" });
        return;
      }
      if (
        req.headers.origin &&
        req.headers.origin !== `http://${req.headers.host}` &&
        req.headers.origin !== `https://${req.headers.host}`
      ) {
        json(res, 403, { error: "不允许跨站生成请求" });
        return;
      }
      if (active >= 4) {
        json(res, 429, { error: "生成请求过多，请稍后重试" });
        return;
      }
      active++;
      const generationController = new AbortController();
      const cancelGeneration = () => {
        if (!res.writableEnded) generationController.abort();
      };
      res.once("close", cancelGeneration);
      try {
        const input = await readJson(req);
        if (pathname === "/api/agent") input.kind = "daw";
        json(
          res,
          200,
          pathname === "/api/local/install-arranger"
            ? await localEngine.installArranger()
            : pathname === "/api/local/arrange"
              ? await localEngine.arrange(input, {
                  signal: generationController.signal,
                })
              : pathname === "/api/local/next"
                ? await localEngine.predict(input, {
                    prefetch: input.prefetch !== false,
                  })
                : await predict(input, { config }),
        );
      } catch (e) {
        if (!res.destroyed)
          json(res, e.status || 500, {
            error: e instanceof PredictionError ? e.message : "后端发生错误",
            code: e.code || "server_error",
            request_id: e.requestId || null,
          });
      } finally {
        res.off("close", cancelGeneration);
        active--;
      }
      return;
    }
    if (!["GET", "HEAD"].includes(req.method)) {
      res.writeHead(405);
      res.end();
      return;
    }
    try {
      const decoded = decodeURIComponent(pathname);
      const file = path.resolve(
        root,
        "." + (decoded === "/" ? "/index.html" : decoded),
      );
      if (!file.startsWith(root + path.sep)) throw Error();
      const data = await readFile(file);
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader(
        "Content-Type",
        {
          ".html": "text/html; charset=utf-8",
          ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8",
          ".wav": "audio/wav",
          ".json": "application/json; charset=utf-8",
          ".mid": "audio/midi",
        }[path.extname(file)] || "application/octet-stream",
      );
      res.end(req.method === "HEAD" ? undefined : data);
    } catch {
      res.writeHead(404);
      res.end("Not found");
    }
  });
}
if (
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  createServer().listen(
    Number(process.env.PORT) || 3000,
    process.env.HOST || "0.0.0.0",
    () => console.log("MIDI 原型已启动，端口 " + (process.env.PORT || 3000)),
  );
}
