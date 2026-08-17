/**
 * OpenAI-compatible chat-completions wire format with vision content parts.
 * Types only. This is the de-facto standard spoken by OpenAI (gpt-4o / 4.1),
 * Alibaba Qwen-VL (DashScope compatible mode), Zhipu GLM-4V, Moonshot,
 * SiliconFlow, OpenRouter, and most self-hosted gateways, so one adapter
 * serves every vision model behind an OpenAI-compatible endpoint.
 *
 * @module dsh-llm-vision/types
 */

/** Request body for `POST {baseURL}/chat/completions`. */
export interface WireRequest {
  model: string
  messages: WireMessage[]
  stream: true
  stream_options: { include_usage: true }
  tools?: WireTool[]
  temperature?: number
  max_tokens?: number
  /** Stop sequences (OpenAI `stop`); mapped from `GenerateOptions.stop`. */
  stop?: string[]
}

/** User/tool content: a plain string, or a parts array once any image is present. */
export type WireUserContent = string | WireContentPart[]

/** Visible text part. */
export interface WireTextPart {
  type: 'text'
  text: string
}

/**
 * Image part. `url` is a `data:<mime>;base64,<bytes>` data URL (always, for
 * this adapter — bytes come from the durable attachment service) or an
 * http(s) URL when a caller supplies one.
 */
export interface WireImagePart {
  type: 'image_url'
  image_url: { url: string }
}

/** One user/tool content part. */
export type WireContentPart = WireTextPart | WireImagePart

/** System-role message: a single string of instructions. */
export interface WireSystemMessage {
  role: 'system'
  content: string
}

/** User-role message; string content when text-only, parts when images are present. */
export interface WireUserMessage {
  role: 'user'
  content: WireUserContent
}

/** Tool-role message: the result of one tool call, keyed by its call id. */
export interface WireToolMessage {
  role: 'tool'
  tool_call_id: string
  content: WireUserContent
}

/**
 * Assistant-role history message. The harness replays `content: ""` (never
 * null) on tool-call-only turns — some gateways reject null.
 */
export interface WireAssistantMessage {
  role: 'assistant'
  content: string | null
  /**
   * CoT passback. REQUIRED on assistant turns that carried tool calls;
   * ignored on tool-call-free turns (we omit it there to save tokens).
   * Qwen-family endpoints emit `reasoning_content` in deltas; OpenAI's own
   * chat-completions vision models ignore it.
   */
  reasoning_content?: string
  tool_calls?: WireToolCall[]
}

/** One entry of the request `messages` array, discriminated on `role`. */
export type WireMessage = WireSystemMessage | WireUserMessage | WireAssistantMessage | WireToolMessage

/** A completed tool call replayed on an assistant history message; `arguments` is the raw JSON string. */
export interface WireToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

/** One entry of the request `tools` array; `parameters` is a JSON Schema object. */
export interface WireTool {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, unknown>
  }
}

/** One parsed SSE `data:` payload (a chat.completion.chunk). */
export interface WireChunk {
  choices?: WireChoice[]
  /** Arrives attached to the finish chunk and/or as a trailing usage-only chunk. */
  usage?: WireUsage | null
}

/** One streamed choice (requests always ask for a single one); `finish_reason` is non-null only on its terminal chunk. */
export interface WireChoice {
  delta?: WireDelta
  finish_reason?: string | null
}

/** The incremental content of one streamed choice; any subset of fields may be present per chunk. */
export interface WireDelta {
  role?: string
  /** Visible text. Null/empty on reasoning/tool-call chunks. */
  content?: string | null
  /**
   * Thinking-mode CoT. The FIRST chunk carries an empty string (must not
   * open a reasoning block); absent entirely in non-thinking mode.
   */
  reasoning_content?: string | null
  tool_calls?: WireToolCallDelta[]
}

/** A streamed fragment of one tool call; fragments sharing an `index` concatenate into one call. */
export interface WireToolCallDelta {
  /** Disambiguates parallel tool calls; stable across a call's deltas. */
  index: number
  /** Present on the first delta of each call only. */
  id?: string
  type?: 'function'
  function?: {
    /** Present on the first delta of each call only. */
    name?: string
    /** Argument JSON fragment (concatenate across deltas). */
    arguments?: string
  }
}

/**
 * Wire token accounting (OpenAI-compatible). `prompt_tokens` may include
 * cache hits on some providers; `mapUsage` subtracts
 * `prompt_tokens_details.cached_tokens` to keep the harness convention of
 * disjoint counts.
 */
export interface WireUsage {
  prompt_tokens: number
  completion_tokens: number
  prompt_tokens_details?: { cached_tokens?: number }
  completion_tokens_details?: { reasoning_tokens?: number }
}

/** Non-2xx error body. */
export interface WireError {
  error?: { message?: string; type?: string; code?: string }
}
