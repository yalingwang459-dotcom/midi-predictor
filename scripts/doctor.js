import { fileURLToPath } from "node:url";
import path from "node:path";
import { backendConfig } from "../backend/predict.js";
import { keyProblem, connectionFailure } from "../backend/connection.js";
export async function diagnose({
  env = process.env,
  fetchImpl = fetch,
  output = console.log,
} = {}) {
  output("MIDI Agent 连接检查（不显示密钥，不调用音乐生成接口）");
  output("Node.js：" + process.version);
  output(
    "HTTPS/HTTP 代理环境变量：" +
      (env.HTTPS_PROXY || env.HTTP_PROXY || env.https_proxy || env.http_proxy
        ? "已设置"
        : "未设置"),
  );
  let config;
  try {
    config = backendConfig(env);
  } catch {
    output("后端参数格式错误，请检查 LLM_TIMEOUT_MS 和 MIDI_LOG_DIR");
    return 1;
  }
  const problem = keyProblem(config.apiKey);
  if (problem) {
    output(problem);
    return 1;
  }
  output("密钥：已设置，字符格式检查通过（尚未验证有效性）");
  output("正在检查 API 认证与模型列表，最多等待 20 秒…");
  try {
    const r = await fetchImpl("https://api.openai.com/v1/models", {
      headers: { Authorization: "Bearer " + config.apiKey.trim() },
      signal: AbortSignal.timeout(20000),
    });
    output("API HTTP 状态：" + r.status);
    if (!r.ok) {
      const hints = {
        401: "密钥无效、已撤销或不属于当前 API 项目",
        403: "API 权限或地区访问被拒绝",
        429: "请求受限，请检查 API 账户额度",
        421: "代理或网关未正确路由请求",
      };
      output(hints[r.status] || "API 请求失败，请依据 HTTP 状态排查");
      return 1;
    }
    const data = await r.json();
    output(
      "API 认证连接正常；配置模型：" +
        (data.data?.some((m) => m.id === config.model)
          ? "在可用模型列表中"
          : "未出现在模型列表中，请检查 OPENAI_MODEL"),
    );
    output("此检查只验证认证和模型列表；尚未验证实际音乐生成。");
    return 0;
  } catch (e) {
    output(connectionFailure(e).message);
    return 1;
  }
}
if (
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
)
  process.exitCode = await diagnose();
