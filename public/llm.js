import { validateInput, validateContinuation } from "./continuation.js";

// The browser sends musical data only. Provider credentials and model configuration stay in the backend.
export class BackendPredictor {
  constructor(mode) {
    this.mode = mode;
    this.metadata = null;
  }
  async predict(input) {
    const clean = validateInput(input);
    let response;
    try {
      response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...clean, mode: this.mode }),
      });
    } catch {
      throw Error("无法连接后端，请确认服务已启动。原旋律已保留。");
    }
    let result;
    try {
      result = await response.json();
    } catch {
      throw Error("后端返回了无效响应，原旋律已保留。");
    }
    if (!response.ok)
      throw Error(result.error || `后端请求失败（HTTP ${response.status}）`);
    const notes = validateContinuation({ notes: result.notes }, clean);
    this.metadata = result;
    return notes;
  }
}
