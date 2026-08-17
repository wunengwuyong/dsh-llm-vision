/**
 * Serialize harness messages into OpenAI-compatible chat completions with
 * vision content parts. User text and images become a parts array (`text`
 * plus `image_url` carrying a `data:<mime>;base64,<bytes>` URL), assistant
 * text becomes `content`, tool calls become `tool_calls`, and tool results
 * become separate `role: 'tool'` messages. Image bytes are resolved through
 * the durable attachment service, so a request that carries images requires
 * it; unknown declaration-merged block types are skipped, mirroring the
 * DeepSeek adapter's documented extension fallback.
 *
 * @module dsh-llm-vision/serialize
 */

import { contentHasImage, LlmError } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import type { AttachmentStore } from '@deepseek-ai/dsh-attachment'
import type {
  WireAssistantMessage,
  WireContentPart,
  WireMessage,
  WireRequest,
  WireTool,
  WireUserContent,
} from './types.ts'

/** Join the text blocks of a message (used for user/tool-result content). */
function flattenText(blocks: ContentBlock[]): string {
  return blocks
    .filter(block => block.type === 'text')
    .map(block => block.text)
    .join('')
}

/** Read one image reference's verified bytes as a base64 data URL. */
async function imageDataUrl(
  block: Extract<ContentBlock, { type: 'image' }>,
  attachments: AttachmentStore,
): Promise<string> {
  const stored = await attachments.readImage(block.attachment)
  return `data:${stored.ref.mediaType};base64,${Buffer.from(stored.data).toString('base64')}`
}

/**
 * Convert user-facing blocks to wire content: a plain string when text-only,
 * a parts array when any image (or nested tool-result image) is present.
 * @param blocks - user or tool-result content blocks.
 * @param attachments - durable byte resolver; required when an image is reached.
 * @returns the wire content for one user/tool message.
 */
async function userContent(
  blocks: readonly ContentBlock[],
  attachments?: AttachmentStore,
): Promise<WireUserContent> {
  const parts: WireContentPart[] = []
  for (const block of blocks) {
    switch (block.type) {
      case 'text':
        if (block.text.length > 0) parts.push({ type: 'text', text: block.text })
        break
      case 'image': {
        if (attachments === undefined) {
          throw new LlmError('llm-vision: image input requires the durable attachment service', 'UNSUPPORTED_CONTENT')
        }
        parts.push({ type: 'image_url', image_url: { url: await imageDataUrl(block, attachments) } })
        break
      }
      case 'tool-result': {
        const nested = await userContent(block.content, attachments)
        if (typeof nested === 'string') {
          if (nested.length > 0) parts.push({ type: 'text', text: nested })
        } else {
          parts.push(...nested)
        }
        break
      }
      default:
        // Other merge-extensible blocks are not user-input vocabulary here.
        break
    }
  }
  if (parts.every(part => part.type === 'text')) return parts.map(part => part.text).join('')
  return parts
}

/** Serialize one assistant message (text + reasoning + tool calls). */
function serializeAssistant(message: Message): WireAssistantMessage {
  const text = flattenText(message.content)
  const reasoning = message.content
    .filter(block => block.type === 'reasoning')
    .map(block => block.text)
    .join('')
  const toolCalls = message.content
    .filter(block => block.type === 'tool-call')
    .map(block => ({
      id: block.id,
      type: 'function' as const,
      function: { name: block.name, arguments: block.arguments },
    }))

  return {
    role: 'assistant',
    // Text-less turns send "" — NEVER null. Pure tool-call turns: the
    // official samples replay message.content verbatim (which is "") and
    // some gateways reject null outright. Reasoning-ONLY turns: the API
    // rejects null-content/no-tool_calls assistant messages with a 400, and
    // since the message sits durably in the session log, a null here bricks
    // every later turn of that session.
    content: text,
    // Passback rule: reasoning_content returns on tool-call turns; it is
    // ignored on plain turns, so we drop it there to save tokens.
    ...toolCalls.length > 0 && reasoning.length > 0 ? { reasoning_content: reasoning } : {},
    ...toolCalls.length > 0 ? { tool_calls: toolCalls } : {},
  }
}

/**
 * Serialize the conversation. `tool-result` blocks become standalone
 * `{role: 'tool'}` messages; the harness puts each tool result in its own
 * user-role message, so a mixed user message contributes its content first
 * and its tool results as separate wire messages after.
 * @param messages - the harness conversation, in order.
 * @param attachments - durable byte resolver; required when any image is present.
 * @returns the wire messages; order preserved, each tool result expanded into its own entry.
 */
export async function serializeMessages(
  messages: Message[],
  attachments?: AttachmentStore,
): Promise<WireMessage[]> {
  const wire: WireMessage[] = []
  for (const message of messages) {
    if (message.role === 'system') {
      if (contentHasImage(message.content)) {
        throw new LlmError('llm-vision: cannot represent an image in a system message', 'UNSUPPORTED_CONTENT')
      }
      wire.push({ role: 'system', content: flattenText(message.content) })
      continue
    }
    if (message.role === 'assistant') {
      wire.push(serializeAssistant(message))
      continue
    }
    // user role: tool results ride in user messages in the harness
    // vocabulary, but OpenAI wants them as role:'tool' messages.
    const toolResults = message.content.filter(block => block.type === 'tool-result')
    const regular = message.content.filter(block => block.type !== 'tool-result')
    const content = await userContent(regular, attachments)
    const hasContent = typeof content === 'string' ? content.length > 0 : content.length > 0
    if (hasContent || toolResults.length === 0) {
      wire.push({ role: 'user', content })
    }
    for (const result of toolResults) {
      const resultContent = await userContent(result.content, attachments)
      wire.push({
        role: 'tool',
        tool_call_id: result.toolCallId,
        // Empty tool output still needs SOME content on the wire.
        content: typeof resultContent === 'string' && resultContent.length === 0 ? '(no output)' : resultContent,
      })
    }
  }
  return wire
}

/**
 * Build the full wire request. Always streaming (`stream: true`, usage
 * reporting on); optional fields are omitted rather than sent as null, so
 * provider defaults apply.
 * @param options - the harness request (model, history, system, tools, sampling).
 * @param attachments - durable byte resolver; required when any message carries an image.
 * @returns the chat-completions request body.
 */
export async function serializeRequest(
  options: GenerateOptions,
  attachments?: AttachmentStore,
): Promise<WireRequest> {
  const messages: WireMessage[] = []
  if (options.system !== undefined) {
    messages.push({ role: 'system', content: options.system })
  }
  messages.push(...await serializeMessages(options.messages, attachments))

  const tools: WireTool[] | undefined = options.tools?.map(tool => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }))

  return {
    model: options.model,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    ...tools !== undefined && tools.length > 0 ? { tools } : {},
    ...options.temperature !== undefined ? { temperature: options.temperature } : {},
    ...options.maxTokens === undefined ? {} : { max_tokens: options.maxTokens },
    ...options.stop !== undefined ? { stop: options.stop } : {},
  }
}
