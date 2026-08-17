# dsh-llm-vision

一个 DeepSeek Harness（DSH）的 **LLM 适配器插件**，用于接入任意 **OpenAI 兼容的视觉模型**（多模态大模型）。插件在 `ctx.llm` 上注册 `openai-vision` 提供方路由，声明 `text + image` 输入模态，把会话中用户上传的图片（通过 `ctx.attachments` 读取持久化字节）编码为 `data:<mime>;base64,<bytes>` 数据 URL，以 OpenAI 标准的 `image_url` content part 发送给模型，并把流式响应翻译回 DSH 的 `StreamChunk` 协议。

支持任何提供 OpenAI 兼容 `/chat/completions` 接口的视觉模型：

| 提供方 | 说明 |
| --- | --- |
| OpenAI | `gpt-4o`、`gpt-4o-mini`、`gpt-4.1`、`gpt-4.1-mini`（默认端点与默认模型目录） |
| 阿里云百炼 | DashScope 兼容模式：`qwen-vl-max`、`qwen2.5-vl-72b-instruct` 等，`baseURL` 指向 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 智谱 GLM | `glm-4v-plus`、`glm-4v-flash`，`baseURL` 指向 `https://open.bigmodel.cn/api/paas/v4` |
| Moonshot | `moonshot-v1-8k-vision-preview` 等 |
| SiliconFlow | `Qwen/Qwen2.5-VL-72B-Instruct` 等 |
| OpenRouter | 任意带视觉的模型 id |
| 自建网关 | vLLM / Ollama / LiteLLM 等任意 OpenAI 兼容端点 |

> 也支持 DeepSeek 官方视觉模型路线：把 `baseURL` 指向 DeepSeek 的 OpenAI 兼容端点即可。

## 与 DSH 的对接方式

- **图片来源**：Web 界面会话里用户附加的图片，经 `attachment-local` 服务持久化后以 `ImageBlock` 出现在模型请求中；本插件通过 `ctx.attachments.readImage()` 取回字节。
- **能力声明**：`resolveModel()` / `listModels()` 对所有模型声明 `inputModalities: ['text', 'image']`，因此会话的图片准入预检会放行。
- **配置热更新**：连接事实（baseURL、模型目录、密钥引用）每次请求重新解析；`llm-vision:` 用户设置节（Web 的 Models 页面会写入）变更后下一次请求即生效，无需重启。
- **密钥**：通过凭据服务解析 `OPENAI_API_KEY`（可配置 `apiKeyEnv`），与 `llm-deepseek` 完全一致。

## 目录结构

```
dsh-llm-vision/
├── package.json          # @deepseek-ai/dsh-llm-vision 工作区包描述
├── tsconfig.json         # 移入仓库后使用的项目配置（extends 仓库 base）
├── tsconfig.verify.json  # 在仓库外做本地类型检查的独立配置（见下文「本地验证」）
├── README.md
├── src/
│   ├── index.ts          # 插件入口：name/inject/Config 模式 + apply()（注册路由、设置节、发现）
│   ├── adapter.ts        # VisionAdapter：fetch + SSE 流式调用，看门狗超时/中止处理
│   ├── serialize.ts      # 消息 → OpenAI 兼容 wire 格式（图片 → base64 data URL）
│   ├── translate.ts      # SSE payload → DSH StreamChunk（含 reasoning/tool-call 块）
│   ├── sse.ts            # SSE 帧解析（eventsource-parser，[DONE] 终止）
│   └── types.ts          # OpenAI 兼容 wire 类型
└── tests/
    ├── serialize.spec.ts # 含图片序列化关键用例
    └── translate.spec.ts
```

实现完全对齐 DSH 的适配器契约（`packages/llm/llm-deepseek` 为参照实现）：`usage` 先于 `finish` 且 `finish` 之后无任何 chunk、tool 参数为原始 JSON 字符串、块索引按首现顺序分配、错误只走「抛出 `LlmError`」或「`finish {kind:'error'|'aborted'}`」两条路径、`options.signal` 全程透传、每次请求携带 `attributionHeaders()`。

## 接入步骤

### 方案 A：作为工作区包接入（推荐，正式）

1. 把整个 `dsh-llm-vision/` 目录移到仓库中：`packages/llm/llm-vision/`（`package.json` 的 `exports`/`files` 与 `tsconfig.json` 的相对路径都按这个位置书写）。
2. 安装并构建：

   ```sh
   pnpm install
   pnpm --filter @deepseek-ai/dsh-llm-vision build
   ```

3. 在 `packages/bundle/base/cordis.patch.yml` 的 `insert:` 列表里加一行（与 `llm-deepseek` 并列）：

   ```yaml
   - id: llm-vision
     name: '@deepseek-ai/dsh-llm-vision'
   ```

   （或者只加到你自己的 profile `cordis.patch.yml` 的 insert 列表，例如 `~/.dsh/profiles/web/cordis.patch.yml`。）
4. 重启 DSH 进程；Web 的 Models 页面会出现 **OpenAI Vision** 提供方。
5. 在 `~/.dsh/settings.yaml` 里配置（或直接用 Models 页面）：

   ```yaml
   llm-vision:
     apiKeyEnv: OPENAI_API_KEY
     baseURL: https://api.openai.com/v1
     models:
       - id: gpt-4o
         name: GPT-4o
         contextWindow: 128000
         maxTokens: 16384
   ```

   并把密钥存入凭据库（Models 页面会写 `~/.dsh/.credentials.yaml`）或导出为环境变量 `OPENAI_API_KEY`。
6. 在会话里把默认模型切换为 `openai-vision / gpt-4o`（或你配置的模型），上传图片提问即可。

### 方案 B：从仓库外直接挂载（快速试用）

如果你的 DSH profile 的 `node_modules` 里已有本包（例如把 `dsh-llm-vision` 链接进 profile 的 workspace），在 profile 的 `cordis.patch.yml` 加：

```yaml
- insert:
    - id: llm-vision
      name: '@deepseek-ai/dsh-llm-vision'
```

然后按方案 A 第 4~6 步配置。注意：方案 B 无法利用仓库的 tsdown 构建产物管理，发布/升级需要自己维护。

## 配置项（`llm-vision:` 设置节 / cordis.yml 条目）

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `apiKeyEnv` | `OPENAI_API_KEY` | 每次请求解析的凭据引用（环境变量名） |
| `baseURL` | `https://api.openai.com/v1`（或 `$VISION_BASE_URL`） | 端点基址，自动追加 `/chat/completions` |
| `models` | gpt-4o / gpt-4o-mini / gpt-4.1 / gpt-4.1-mini | 告示性模型目录（选择器展示；未列出的模型 id 也可直接用，回退声明同样支持图片） |
| `maxTokens` | 4096 | 默认输出上限；模型自己的 `maxTokens` 与显式请求值优先 |
| `defaultContextWindow` | 128000 | 未在目录中给出 contextWindow 时使用的上下文容量 |
| `streamIdleTimeoutMs` | 300000 | 流读取空闲超时（毫秒） |
| `retryPolicy` | 正常默认 | 提供方请求重试策略 |

所有字段可选。未配置密钥时请求会以 `MISSING_CREDENTIAL` 失败（而非插件加载失败）。

### 示例：阿里云百炼 Qwen-VL（DashScope 兼容模式）

```yaml
llm-vision:
  apiKeyEnv: DASHSCOPE_API_KEY
  baseURL: https://dashscope.aliyuncs.com/compatible-mode/v1
  models:
    - id: qwen-vl-max
      name: Qwen-VL-Max
      contextWindow: 32768
      maxTokens: 2048
```

### 示例：智谱 GLM-4V

```yaml
llm-vision:
  apiKeyEnv: ZHIPU_API_KEY
  baseURL: https://open.bigmodel.cn/api/paas/v4
  models:
    - id: glm-4v-plus
      name: GLM-4V-Plus
      contextWindow: 8192
      maxTokens: 2048
```

## 行为细节与限制

- 图片以 base64 data URL 发送；gif 只发送首帧（依赖提供方行为），png/jpeg/webp 正常。
- 一条 user 消息中文本与图片合并为一个 parts 数组；`tool-result` 若含图片，会作为 `role: 'tool'` 消息的 parts 数组发送（部分严格网关可能不接受 tool 消息带图片，属提供方限制）。
- 系统消息中出现图片会以 `UNSUPPORTED_CONTENT` 拒绝。
- 未挂载附件服务（`ctx.attachments`）时，携带图片的请求以 `UNSUPPORTED_CONTENT` 失败——正常 DSH 部署（base bundle 含 `attachment-local`）不受影响。
- 思考链：`reasoning_content` 增量会翻译为 `reasoning-delta`（Qwen 等会输出）；assistant 历史消息在带 tool-call 的回合回传 `reasoning_content`。
- 本插件不处理 `stop` 之外不被 OpenAI 兼容端点支持的选项；遇到无法满足的 `GenerateOptions` 字段按契约抛出 `UNSUPPORTED`。

## 本地验证（仓库外开发）

仓库外没有工作区链接，可用已构建的 profile 包做类型检查（无需 `pnpm install`）：

```sh
node E:/DeepseekHarness/deepseek-harness-master/node_modules/typescript/bin/tsc -p tsconfig.verify.json
```

`tsconfig.verify.json` 通过 `paths` 把 `@deepseek-ai/*` 解析到 `$DSH_HOME/profiles/node_modules/@deepseek-ai/*` 的已构建类型声明（与正在运行的 DSH 完全同源），`@types/node` 解析到仓库的 node_modules。若路径与你的环境不同，改这两个映射即可。

## 测试

移入仓库后（方案 A）运行：

```sh
pnpm --filter @deepseek-ai/dsh-llm-vision test
```

测试覆盖：文本/系统/助手/工具消息序列化、**图片 → base64 data URL 的三种形态**（纯图片 user 消息、图文混合、tool-result 内图片）、无附件服务时的 `UNSUPPORTED_CONTENT`、SSE 翻译（文本/推理/并行工具调用/用量/错误码），以及**端到端冒烟测试**（本地 mock OpenAI 兼容服务器：验证图片 data URL 真实上送、文本-only 请求不读取附件、图片请求在无附件服务时提前失败）。
