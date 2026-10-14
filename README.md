# 旋律续写工作台

中文钢琴卷帘窗，支持 **规则演示（不是 AI）** 和 **真实 AI（OpenAI LLM）** 两种模式。已有旋律始终在本地编辑，真实 AI 仅生成待接受的建议，不会自动修改正式旋律。

## 本机启动

安装 **Node.js 24.5 或以上**（推荐 Node.js 24 最新版）。在项目文件夹打开终端：

```sh
npm start
```

在本机浏览器打开 `http://localhost:3000`。停止服务：终端按 Ctrl+C。运行应用不需要安装额外依赖。

要使用真实 AI，先把 `.env.example` 复制为 `.env`，用文本编辑器填写：

```dotenv
OPENAI_API_KEY=你的真实OpenAI密钥
OPENAI_MODEL=gpt-4.1-mini
```

`npm start` 会读取 `.env`，并通过 Node 的环境代理支持连接 API。已有进程环境变量优先于 `.env`。每次更改密钥或模型后，先 Ctrl+C 停止，再重新 `npm start`。`.env` 已被 Git 忽略；不要提交或分享它，也不要把密钥填入音乐要求或聊天。没有密钥时，规则演示仍可使用，AI 模式会明确说明未配置。

| 后端环境变量 | 是否必需 | 用途与默认值 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 真实 AI 必需 | OpenAI API 密钥，仅后端读取 |
| `OPENAI_MODEL` | 可选 | 模型名称，默认 `gpt-4.1-mini`；须支持 Responses API 和严格 Structured Outputs，且你的 API 账号有权限 |
| `LLM_TIMEOUT_MS` | 可选 | 每次模型调用超时，默认 `60000` 毫秒；范围 1000–180000 |
| `MIDI_LOG_DIR` | 可选 | 研究日志目录，默认项目下 `logs`；须可写，不能放入 `public` |
| `PORT` | 可选 | 服务端口，默认 `3000` |
| `HOST` | 可选 | `.env.example` 为 `127.0.0.1`；云环境需要外部连接时使用 `0.0.0.0` |
| `LLM_API_KEY` | 云环境可用 | `OPENAI_API_KEY` 未设置时的后端密钥别名。云平台的代理秘密禁止 `OPENAI_` 前缀，所以云环境使用此变量，目标域名为 `api.openai.com` |

有网络代理时，可在进程环境中配置标准 `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY`。本机地址应加入 `NO_PROXY`。不关闭 TLS 校验。OpenAI API 使用 HTTPS 固定地址 `https://api.openai.com/v1/responses`，不会向前端发送密钥。

## 使用

1. 用内置示例，或点击“导入 MIDI”，再选择一个音符轨道。
2. 点击空格添加音符；点击已有音符选择，用下方按钮删除或更新时值、力度。拖动右侧边缘可调整时值。
3. 设置速度、拍号、调性和续写小节数。选择“规则演示”或“真实 AI”，填写音乐要求（如“延续原动机，温柔抒情，最后回到主音”），点击续写。
4. 蓝色是正式旋律，金色是未接受建议。卷帘窗获得焦点后，Tab 接受、Esc 取消；也可使用按钮。没有建议时 Tab 保持正常焦点导航。
5. 播放可以包含建议预览。导出始终只含正式旋律。请求失败会显示原因并保留原旋律，不会偷偷改用规则模式。

真实 AI 会把已有音符、调性、拍号、速度、音乐要求和续写时间范围发送给 OpenAI。使用严格 JSON Schema 要求 `{ "notes": [...] }`，后端再次验证结构、音高、力度、正时值、时间范围、单声部重叠、MIDI 精度和可导出性。验证失败时，将具体错误和上次输出反馈给模型；**首次生成 + 最多两次纠错（总计最多 3 次请求）**。网络、超时、鉴权、额度、模型拒绝和未完成输出会直接报错，不重试这些问题。每次调用均可能产生 API 费用。

生成期间修改旋律、参数、音乐要求或模式，会使旧结果失效。Esc 可丢弃正在生成的建议；已发送的模型请求仍会结束并被记录，可能产生费用。建议未接受时不写入正式旋律。

所有时间使用四分音符拍；6/8 每小节为 3 拍。编辑网格为 0.25 拍，导出精度为 1/960 拍。同音高重叠会被拒绝，不同音高重叠可用于编辑和弦；续写结果要求单声部。导入保留原拍位置，导出量化到 MIDI 精度。

支持标准 MIDI 格式 0/1、PPQ 时间、轨道选择和力度；导出单轨格式 0。仅采用文件起始处速度、拍号、调性，不保留中途变化、乐器、踏板或其他轨道。播放使用浏览器合成音色。文件上限 10 MB；不支持 SMPTE 或格式 2。

## 研究日志

默认路径为 `logs/predictions.jsonl`，每行是 JSON，可用文本编辑器查看，或导入 Python/pandas。每次生成写入 `started` 和完成记录，共享 `request_id`；中断进程可能只留下 started。规则演示和 AI 均记录，便于用相同旋律、参数与要求比较：

- UTC 时间、请求 ID、模式、配置模型、提示版本 `melody-v1`、完整输入与续写范围。
- 每次模型尝试的原始输出、解析结果、具体验证错误、反馈内容、耗时；成功后记录最终音符。
- 总耗时、尝试次数、生成成功或失败、验证 passed/failed/not_run。API 调用失败时验证为 not_run。
- API 返回的实际模型、响应 ID、供应商请求 ID和 token 使用量（如果有）。

日志包含旋律和音乐要求，且会持续累积；可自行归档或删除。日志不保存 API 密钥，不通过网页提供下载，不放入 Git。目录须在前端静态目录之外；日志无法写入时会报错，而不是悄悄丢失记录。

## 验证

```sh
npm ci
npm test
npx playwright install chromium # 已有 /usr/bin/chromium 时可跳过
npm run test:e2e
```

核心测试包含真实 HTTP 后端集成、模拟 Responses API 成功/纠错/拒绝/超时/额度/缺少密钥、日志、音符校验及 MIDI 往返；浏览器测试覆盖编辑、多轨选择、模式、音乐要求、失败保留、过期响应和 Tab/Esc。模拟测试不等于线上模型已验证；线上调用需你配置有效密钥、模型权限与 API 网络访问。

## 实现与官方文档核对

本次核对使用 OpenAI 官方 SDK 最新 README 和 Responses API 类型说明（2026-10-13）。官方文档站点在本环境返回 403，采用同属 OpenAI 官方仓库的文档和类型契约核实 `model`、`instructions`、`input`、`store`、`text.format`、`json_schema`、`strict` 及 `output` 中的 `output_text` / `refusal` 和未完成状态处理。这里用 Node 原生 fetch 调用已核对的 REST 契约，无 SDK 隐式网络重试。

- [官方 SDK 使用文档](https://github.com/openai/openai-node/blob/master/README.md)
- [官方 Responses API 类型说明](https://github.com/openai/openai-node/blob/master/src/resources/responses/responses.ts)
- [官方 Structured Outputs 指南](https://developers.openai.com/api/docs/guides/structured-outputs)
- [官方 Responses API 参考](https://developers.openai.com/api/reference/resources/responses/methods/create)

`public/llm.js` 的 `BackendPredictor` 是前端异步接口；`backend/predict.js` 执行真实调用和日志；`public/continuation.js` 为前后端共同验证契约。音乐结构是 `pitch、start_beat、duration_beats、velocity`。后续更换供应商时保留该接口和校验即可。
