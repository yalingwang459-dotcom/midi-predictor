// Return only safe diagnostics. Never echo headers, credentials, or raw error messages.
export function keyProblem(key) {
  if (!key || !key.trim())
    return "后端未配置 OPENAI_API_KEY（云环境也可使用 LLM_API_KEY），原旋律已保留";
  if (!/^[\x21-\x7e]+$/.test(key.trim()))
    return "API 密钥格式无效：含中文、空白或换行。请检查 .env 的 OPENAI_API_KEY 行，不要将说明文字或模型名称粘贴到密钥中";
  return null;
}
export function connectionFailure(error) {
  const errors = [],
    seen = new Set();
  function walk(e) {
    if (!e || seen.has(e) || seen.size > 12) return;
    seen.add(e);
    errors.push(e);
    walk(e.cause);
    if (Array.isArray(e.errors)) e.errors.forEach(walk);
  }
  walk(error);
  const codes = errors
    .map((e) => e.code)
    .filter((c) => typeof c === "string" && /^[A-Z][A-Z0-9_]{0,60}$/.test(c));
  const code = codes[0] || "FETCH_FAILED";
  const hints = {
    ECONNREFUSED: "代理端口拒绝连接，请确认 FlClash 已开启且代理端口正确",
    ECONNRESET: "连接被重置，请检查代理线路，或切换节点后重试",
    EPIPE: "连接被中断，请检查代理线路",
    ENOTFOUND: "DNS 无法解析 API 地址",
    EAI_AGAIN: "DNS 暂时无法解析 API 地址",
    ETIMEDOUT: "连接超时，请确认程序所在终端设置了代理",
    UND_ERR_CONNECT_TIMEOUT: "连接超时，请确认程序所在终端设置了代理",
    UND_ERR_HEADERS_TIMEOUT: "等待 API 响应超时，请检查代理线路",
    UND_ERR_SOCKET: "连接被代理或远端中断，请检查代理线路",
    CERT_HAS_EXPIRED: "TLS 证书已过期，请检查系统时间和代理证书",
    UNABLE_TO_VERIFY_LEAF_SIGNATURE: "无法验证 TLS 证书，请检查代理证书配置",
    DEPTH_ZERO_SELF_SIGNED_CERT: "发现未受信任的自签名证书，请检查代理证书配置",
    SELF_SIGNED_CERT_IN_CHAIN: "证书链含未受信任证书，请检查代理证书配置",
    ERR_TLS_CERT_ALTNAME_INVALID: "TLS 证书与目标域名不匹配",
    UND_ERR_INVALID_ARG: "请求头或代理地址格式无效，请检查 .env",
    ERR_INVALID_CHAR: "请求头包含无效字符，请检查密钥格式",
  };
  if (errors.some((e) => e.name === "TimeoutError" || e.name === "AbortError"))
    return { code: "REQUEST_TIMEOUT", message: "模型请求超时，请稍后重试" };
  return {
    code,
    message: `无法连接 OpenAI：${hints[code] || "请求未能建立，请检查程序代理设置及线路"}（${code}）`,
  };
}
