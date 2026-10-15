import { decodeCompactPlan } from "../public/compact-arrangement.js";
import { reviewMusic } from "../public/music-review.js";
import { ensembleSchema } from "../public/ensemble-workflows.js";
import { assessCandidates } from "../public/music-context.js";
import {
  workflowInput,
  workflowPrompt,
  validateWorkflowPlan,
} from "../public/music-workflows.js";
import { AGENT_SCHEMA } from "./agent-schema.js";
import http from "node:http";
import { createHash } from "node:crypto";
import { appendFile, mkdir } from "node:fs/promises";
import path from "node:path";
import {
  nextInput,
  decodeCandidates,
  promptForNext,
  appendCandidate,
  NEXT_SCHEMA,
} from "../public/next-note.js";
import { PredictionError } from "./predict.js";
export function localConfig(env = process.env) {
  const url = new URL(env.OLLAMA_URL || "http://127.0.0.1:11434");
  if (
    url.protocol !== "http:" ||
    !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname) ||
    url.username ||
    url.password ||
    url.pathname !== "/" ||
    url.search ||
    url.hash
  )
    throw Error("OLLAMA_URL 必须是本机 HTTP 地址");
  const timeout = Number(env.LOCAL_TIMEOUT_MS || 120000);
  if (!Number.isInteger(timeout) || timeout < 1000 || timeout > 300000)
    throw Error("LOCAL_TIMEOUT_MS 无效");
  return {
    url: url.origin,
    model: env.LOCAL_MODEL || "qwen3:0.6b",
    arrangementModel: env.LOCAL_ARRANGEMENT_MODEL || "qwen3:4b",
    timeout,
    cacheSize: 64,
    ttl: 60000,
  };
}
const directAgent = new http.Agent({ keepAlive: true, proxyEnv: {} });
export function localJson(url, { body, timeout = 120000, signal } = {}) {
  return new Promise((resolve, reject) => {
    const request = http.request(
      url,
      {
        method: body ? "POST" : "GET",
        agent: directAgent,
        signal,
        headers: body ? { "Content-Type": "application/json" } : {},
      },
      (res) => {
        let text = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          text += chunk;
          if (text.length > 2000000) request.destroy(Error("本地响应过大"));
        });
        res.on("end", () => {
          let data;
          try {
            data = JSON.parse(text);
          } catch {
            reject(Error("Ollama 响应不是 JSON"));
            return;
          }
          if (res.statusCode >= 400) {
            reject(Error(data.error || "Ollama HTTP " + res.statusCode));
            return;
          }
          resolve(data);
        });
        res.on("error", reject);
      },
    );
    request.setTimeout(timeout, () =>
      request.destroy(
        Object.assign(Error("本地推理超时"), { code: "LOCAL_TIMEOUT" }),
      ),
    );
    request.on("error", reject);
    if (body) request.write(JSON.stringify(body));
    request.end();
  });
}
export class LocalNextEngine {
  constructor({
    config = localConfig(),
    request = localJson,
    logFile = path.resolve("logs/local-next.jsonl"),
  } = {}) {
    this.config = config;
    this.request = request;
    this.logFile = logFile;
    this.cache = new Map();
    this.inflight = new Map();
    this.foreground = [];
    this.background = [];
    this.running = false;
    this.stats = { requests: 0, hits: 0, inferences: 0, invalid: 0 };
  }
  key(input) {
    return createHash("sha256")
      .update(JSON.stringify({ model: this.config.model, input }))
      .digest("hex");
  }
  async status() {
    try {
      const tags = await this.request(this.config.url + "/api/tags", {
        timeout: 3000,
      });
      return {
        available: true,
        model: this.config.model,
        arrangement_model: this.config.arrangementModel || this.config.model,
        arrangement_ready:
          tags.models?.some(
            (m) =>
              m.name === (this.config.arrangementModel || this.config.model),
          ) || false,
        installing: !!this.installing,
        model_ready:
          tags.models?.some((m) => m.name === this.config.model) || false,
        quality: "通用文本 LLM 实验，未进行音乐专用训练",
        stats: this.stats,
      };
    } catch {
      return {
        available: false,
        model: this.config.model,
        arrangement_model: this.config.arrangementModel || this.config.model,
        arrangement_ready: false,
        installing: !!this.installing,
        model_ready: false,
        error: "请打开 Ollama 并下载配置模型",
        stats: this.stats,
      };
    }
  }
  async record(value) {
    await mkdir(path.dirname(this.logFile), { recursive: true });
    await appendFile(
      this.logFile,
      JSON.stringify({ timestamp: new Date().toISOString(), ...value }) + "\n",
      { mode: 0o600 },
    );
  }
  drain() {
    if (this.running) return;
    const job = this.foreground.shift() || this.background.shift();
    if (!job) return;
    this.running = true;
    this.currentJob = job;
    Promise.resolve()
      .then(() => job.run(job.controller.signal))
      .then(job.resolve, job.reject)
      .finally(() => {
        this.running = false;
        this.currentJob = null;
        this.drain();
      });
  }
  queued(run, prefetch, key, externalSignal) {
    return new Promise((resolve, reject) => {
      const job = {
        run,
        resolve,
        reject,
        key,
        prefetch,
        controller: new AbortController(),
      };
      if (externalSignal) {
        const cancel = () => {
          job.controller.abort();
          if (this.currentJob !== job) {
            this.foreground = this.foreground.filter((j) => j !== job);
            this.background = this.background.filter((j) => j !== job);
            job.reject(new DOMException("编曲已取消", "AbortError"));
          }
        };
        const cleanup = () =>
          externalSignal.removeEventListener("abort", cancel);
        job.resolve = (value) => {
          cleanup();
          resolve(value);
        };
        job.reject = (error) => {
          cleanup();
          reject(error);
        };
        if (externalSignal.aborted) {
          cancel();
          return;
        }
        externalSignal.addEventListener("abort", cancel, { once: true });
      }
      if (prefetch) this.background.push(job);
      else this.foreground.push(job);
      this.drain();
    });
  }
  async infer(input, prefetch = false) {
    const key = this.key(input),
      hit = this.cache.get(key);
    if (hit && Date.now() - hit.saved < this.config.ttl) {
      this.cache.delete(key);
      this.cache.set(key, hit);
      return { ...hit.result, cache_hit: true, model_called: false };
    }
    if (this.inflight.has(key)) {
      if (!prefetch) {
        const index = this.background.findIndex((j) => j.key === key);
        if (index >= 0) {
          const [job] = this.background.splice(index, 1);
          job.prefetch = false;
          this.foreground.push(job);
        }
        if (this.currentJob?.prefetch && this.currentJob.key !== key)
          this.currentJob.controller.abort();
      }
      return this.inflight.get(key);
    }
    if (
      (!prefetch && this.foreground.length >= 8) ||
      (prefetch && this.background.length >= 3)
    )
      throw new PredictionError(
        "本地推理队列已满，请稍后重试",
        429,
        "local_queue_full",
      );
    if (!prefetch && this.currentJob?.prefetch && this.currentJob.key !== key)
      this.currentJob.controller.abort();
    const promise = this.queued(
      async (signal) => {
        const start = performance.now();
        this.stats.inferences++;
        let data;
        try {
          data = await this.request(this.config.url + "/api/generate", {
            timeout: this.config.timeout,
            signal,
            body: {
              model: this.config.model,
              prompt: promptForNext(input),
              format: NEXT_SCHEMA,
              stream: false,
              think: false,
              keep_alive: "10m",
              options: {
                num_predict: 192,
                num_ctx: 2048,
                temperature: 0.5,
                seed: 42 + (input.variation || 0),
              },
            },
          });
        } catch (e) {
          throw new PredictionError(
            e.code === "ECONNREFUSED"
              ? "无法连接本机 Ollama，请先打开 Ollama"
              : String(e.message).includes("not found")
                ? "本地模型未安装，请运行 ollama pull " + this.config.model
                : "本地推理失败：" + e.message,
            503,
            "local_inference_failed",
          );
        }
        let candidates;
        try {
          candidates = decodeCandidates(JSON.parse(data.response), input);
        } catch (e) {
          this.stats.invalid++;
          throw new PredictionError(
            "本地模型结果验证失败：" + e.message,
            422,
            "local_validation_failed",
          );
        }
        const assessments = assessCandidates(candidates, input);
        candidates = assessments.map((a) => a.note);
        const result = {
          candidates,
          assessments,
          cache_hit: false,
          model_called: true,
          model: this.config.model,
          inference_ms: performance.now() - start,
          runtime: {
            load_ms: (data.load_duration || 0) / 1e6,
            prefill_ms: (data.prompt_eval_duration || 0) / 1e6,
            decode_ms: (data.eval_duration || 0) / 1e6,
            prompt_tokens: data.prompt_eval_count ?? null,
            cached_prompt_tokens: data.prompt_eval_cached_count ?? null,
            output_tokens: data.eval_count ?? null,
          },
          quality:
            "通用文本 LLM 实验，未进行音乐专用训练；候选顺序不是校准概率",
        };
        await this.record({
          event: prefetch ? "prefetch" : "inference",
          input,
          result,
          validation: { passed: true },
        });
        this.cache.set(key, { saved: Date.now(), result });
        while (this.cache.size > this.config.cacheSize)
          this.cache.delete(this.cache.keys().next().value);
        return result;
      },
      prefetch,
      key,
    );
    this.inflight.set(key, promise);
    try {
      return await promise;
    } finally {
      this.inflight.delete(key);
    }
  }
  async predict(value, { prefetch = true } = {}) {
    let input;
    try {
      input = nextInput(value);
    } catch (e) {
      throw new PredictionError(e.message, 400, "invalid_local_input");
    }
    const start = performance.now();
    this.stats.requests++;
    try {
      const result = await this.infer(input);
      if (result.cache_hit) this.stats.hits++;
      const response = {
        ...result,
        latency_ms: performance.now() - start,
        context_hash: this.key(input),
      };
      await this.record({
        event: "served",
        input,
        result: response,
        validation: { passed: true },
      });
      // Only one level, up to three branches. Do not recursively explode the tree.
      if (prefetch)
        for (const note of result.candidates)
          this.infer(appendCandidate(input, note), true).catch(() => {});
      return response;
    } catch (e) {
      await this.record({
        event: "failed",
        input,
        error: { code: e.code || "local_error", message: e.message },
        latency_ms: performance.now() - start,
        validation: {
          passed: e.code === "local_validation_failed" ? false : null,
        },
      });
      throw e;
    }
  }
  async installArranger() {
    if (this.installing) return this.installing;
    const model = this.config.arrangementModel || this.config.model;
    this.installing = this.request(this.config.url + "/api/pull", {
      timeout: 900000,
      body: { model, stream: false },
    })
      .then(() => ({ model, installed: true }))
      .catch((e) => {
        throw new PredictionError(
          "编曲模型下载失败：" + e.message,
          503,
          "model_download_failed",
        );
      })
      .finally(() => {
        this.installing = null;
      });
    return this.installing;
  }
  async arrange(value, { signal: externalSignal } = {}) {
    let input;
    try {
      input = workflowInput(value);
    } catch (e) {
      throw new PredictionError(e.message, 400, "invalid_workflow");
    }
    if (this.foreground.length >= 8)
      throw new PredictionError("本地任务排队过多", 429);
    if (this.currentJob?.prefetch) this.currentJob.controller.abort();
    const start = performance.now(),
      key = "arrange:" + this.key(input);
    try {
      const result = await this.queued(
        async (signal) => {
          const model = this.config.arrangementModel || this.config.model;
          const attempts = [];
          let feedback = "";
          for (let attempt = 0; attempt < 3; attempt++) {
            const attemptStart = performance.now();
            let data;
            try {
              data = await this.request(this.config.url + "/api/generate", {
                timeout: Math.max(this.config.timeout, 300000),
                signal,
                body: {
                  model,
                  prompt: workflowPrompt(input) + feedback,
                  format: input.requirements
                    ? ensembleSchema(input)
                    : AGENT_SCHEMA,
                  stream: false,
                  think: false,
                  keep_alive: "10m",
                  options: {
                    num_predict: input.requirements ? 16384 : 6144,
                    num_ctx: input.requirements ? 16384 : 8192,
                    temperature: 0.65,
                    seed: (input.seed ?? 42) + attempt,
                  },
                },
              });
            } catch (e) {
              throw new PredictionError(
                e.code === "ECONNREFUSED"
                  ? "请先打开本机 Ollama"
                  : "本地编曲请求失败：" +
                    e.message +
                    "。请检查编曲模型是否已下载。",
                503,
                "local_arrangement_failed",
              );
            }
            let plan;
            try {
              const raw = JSON.parse(data.response);
              plan = validateWorkflowPlan(
                input.requirements ? decodeCompactPlan(raw, input) : raw,
                input,
              );
            } catch (e) {
              attempts.push({
                attempt: attempt + 1,
                passed: false,
                elapsed_ms: performance.now() - attemptStart,
                error: e.message,
                result: data.response,
              });
              if (attempt === 2) {
                await this.record({
                  event: "arrangement_validation_failed",
                  input,
                  model,
                  attempts,
                });
                throw new PredictionError(
                  "声部生成结果验证失败（已纠正重试两次）：" + e.message,
                  422,
                  "local_workflow_validation_failed",
                );
              }
              feedback =
                "\nValidation feedback: " +
                e.message +
                ". Regenerate the ENTIRE complete plan for ALL operation_specs, not just one voice. Previous invalid JSON: " +
                String(data.response).slice(0, 24000);
              continue;
            }
            attempts.push({
              attempt: attempt + 1,
              passed: true,
              elapsed_ms: performance.now() - attemptStart,
              runtime: {
                eval_count: data.eval_count ?? null,
                prompt_eval_count: data.prompt_eval_count ?? null,
                eval_duration_ns: data.eval_duration ?? null,
                prompt_eval_duration_ns: data.prompt_eval_duration ?? null,
              },
              raw_result: data.response,
            });
            return {
              plan,
              model,
              attempts,
              seed: input.seed ?? 42,
              analysis: input.analysis ?? null,
              voice_plan: input.voice_plan ?? null,
              review: input.requirements ? reviewMusic(plan, input) : null,
              pipeline_version: input.requirements
                ? "music-evidence-v1"
                : "legacy-voice",
              output_format: input.requirements
                ? "compact-relative-beats-v1"
                : "canonical-operations",
              latency_ms: performance.now() - start,
              quality: "本地通用模型；结构完整不代表音乐质量已验证",
            };
          }
        },
        false,
        key,
        externalSignal,
      );
      await this.record({
        event: "arrangement",
        input,
        result,
        validation: { passed: true },
      });
      return result;
    } catch (e) {
      await this.record({
        event: "arrangement_failed",
        input,
        validation: {
          passed: e.code === "local_workflow_validation_failed" ? false : null,
        },
        error: { message: e.message, code: e.code },
        latency_ms: performance.now() - start,
      });
      throw e;
    }
  }
  async idle() {
    while (this.running || this.foreground.length || this.background.length)
      await new Promise((r) => setTimeout(r, 5));
  }
  clear() {
    this.cache.clear();
  }
}
