import { describe, expect, it } from 'vitest'
import { AttachmentId } from '@deepseek-ai/dsh-attachment'
import type { AttachmentStore, ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import { CallId, createMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import { serializeMessages, serializeRequest } from '../src/serialize.ts'

const pngRef: ImageAttachmentRef = {
  attachmentId: AttachmentId(`sha256:${'a'.repeat(64)}`),
  mediaType: 'image/png',
  bytes: 3,
  width: 1,
  height: 1,
}

/** 0x01 0x02 0x03 encodes to base64 `AQID`. */
const pngData = Uint8Array.of(1, 2, 3)

function mockAttachments(data: Uint8Array = pngData): AttachmentStore {
  return {
    readImage: (ref: ImageAttachmentRef) => Promise.resolve({ ref, data }),
  } as unknown as AttachmentStore
}

const image: ContentBlock = { type: 'image', attachment: pngRef }

function request(overrides: Partial<GenerateOptions> = {}): GenerateOptions {
  return { provider: 'openai-vision', model: 'gpt-4o', messages: [], ...overrides }
}

describe('serializeMessages', () => {
  it('maps user text to string content', async () => {
    const wire = await serializeMessages([
      createUserMessage({
        content: [{ type: 'text', text: 'hello ' }, { type: 'text', text: 'world' }],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'user', content: 'hello world' }])
  })

  it('maps system-role messages in history', async () => {
    const wire = await serializeMessages([
      createMessage({
        role: 'system', content: [{ type: 'text', text: 'be brief' }],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'system', content: 'be brief' }])
  })

  it('maps plain assistant text without reasoning_content', async () => {
    const wire = await serializeMessages([
      createMessage({
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'thinking…' },
          { type: 'text', text: 'answer' },
        ],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'assistant', content: 'answer' }])
  })

  it('passes reasoning_content back on tool-call turns', async () => {
    const wire = await serializeMessages([
      createMessage({
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'I should check the weather.' },
          { type: 'tool-call', id: CallId('call-1'), name: 'get_weather', arguments: '{"city":"Paris"}' },
        ],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{
      role: 'assistant',
      content: '',
      reasoning_content: 'I should check the weather.',
      tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }],
    }])
  })

  it('turns tool results into role:tool messages', async () => {
    const wire = await serializeMessages([
      createUserMessage({
        content: [{
          type: 'tool-result',
          toolCallId: CallId('call-1'),
          content: [{ type: 'text', text: 'Sunny 22C' }],
        }],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'tool', tool_call_id: 'call-1', content: 'Sunny 22C' }])
  })

  it('sends a sentinel for empty tool-result content', async () => {
    const wire = await serializeMessages([
      createUserMessage({
        content: [{ type: 'tool-result', toolCallId: CallId('call-1'), content: [] }],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'tool', tool_call_id: 'call-1', content: '(no output)' }])
  })

  it('splits mixed user text + tool results into separate wire messages', async () => {
    const wire = await serializeMessages([
      createUserMessage({
        content: [
          { type: 'text', text: 'context note' },
          { type: 'tool-result', toolCallId: CallId('call-1'), content: [{ type: 'text', text: 'ok' }] },
        ],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([
      { role: 'user', content: 'context note' },
      { role: 'tool', tool_call_id: 'call-1', content: 'ok' },
    ])
  })

  it('skips plugin-added block types (merge-extensible ContentBlockMap)', async () => {
    const wire = await serializeMessages([
      createUserMessage({
        content: [
          { type: 'chart', data: 'x' } as unknown as ContentBlock,
          { type: 'text', text: 'see chart' },
        ],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ])
    expect(wire).toEqual([{ role: 'user', content: 'see chart' }])
  })

  it('emits an empty user message rather than dropping block-less messages', async () => {
    const wire = await serializeMessages([createUserMessage({
      content: [],
      source: { kind: 'plugin', plugin: 'test' },
    })])
    expect(wire).toEqual([{ role: 'user', content: '' }])
  })

  it('serializes a content-less, tool-call-less assistant message as "" content, never null', async () => {
    const wire = await serializeMessages([createMessage({
      role: 'assistant', content: [],
      source: { kind: 'plugin', plugin: 'test' },
    })])
    expect(wire).toEqual([{ role: 'assistant', content: '' }])
  })
})

describe('serializeMessages: vision', () => {
  it('turns an image block into an image_url part with a base64 data URL', async () => {
    const wire = await serializeMessages(
      [
        createUserMessage({
          content: [
            { type: 'text', text: 'what is in this image?' },
            image,
          ],
          source: { kind: 'plugin', plugin: 'test' },
        }),
      ],
      mockAttachments(),
    )
    expect(wire).toEqual([{
      role: 'user',
      content: [
        { type: 'text', text: 'what is in this image?' },
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } },
      ],
    }])
  })

  it('keeps an images-only user message as a parts array (never dropped)', async () => {
    const wire = await serializeMessages(
      [createUserMessage({ content: [image], source: { kind: 'plugin', plugin: 'test' } })],
      mockAttachments(),
    )
    expect(wire).toEqual([{
      role: 'user',
      content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } }],
    }])
  })

  it('resolves images inside tool-result content as parts on the tool message', async () => {
    const wire = await serializeMessages(
      [
        createUserMessage({
          content: [{
            type: 'tool-result',
            toolCallId: CallId('call-1'),
            content: [image],
          }],
          source: { kind: 'plugin', plugin: 'test' },
        }),
      ],
      mockAttachments(),
    )
    expect(wire).toEqual([{
      role: 'tool',
      tool_call_id: 'call-1',
      content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } }],
    }])
  })

  it('keeps a user message that mixes images and tool results', async () => {
    const wire = await serializeMessages(
      [
        createUserMessage({
          content: [
            image,
            { type: 'tool-result', toolCallId: CallId('call-1'), content: [{ type: 'text', text: 'ok' }] },
          ],
          source: { kind: 'plugin', plugin: 'test' },
        }),
      ],
      mockAttachments(),
    )
    expect(wire).toEqual([
      { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } }] },
      { role: 'tool', tool_call_id: 'call-1', content: 'ok' },
    ])
  })

  it('fails loud when an image is present but no attachment service is supplied', async () => {
    await expect(serializeMessages(
      [createUserMessage({ content: [image], source: { kind: 'plugin', plugin: 'test' } })],
    )).rejects.toMatchObject({ code: 'UNSUPPORTED_CONTENT' })
  })

  it('rejects an image in a system-role message', async () => {
    await expect(serializeMessages([
      createMessage({
        role: 'system',
        content: [image],
        source: { kind: 'plugin', plugin: 'test' },
      }),
    ], mockAttachments())).rejects.toMatchObject({ code: 'UNSUPPORTED_CONTENT' })
  })
})

describe('serializeRequest', () => {
  const history: Message[] = [createUserMessage({
    content: [{ type: 'text', text: 'hi' }],
    source: { kind: 'plugin', plugin: 'test' },
  })]

  it('always streams with usage and maps the basics', async () => {
    const wire = await serializeRequest(request({ messages: history }))
    expect(wire).toEqual({
      model: 'gpt-4o',
      messages: [{ role: 'user', content: 'hi' }],
      stream: true,
      stream_options: { include_usage: true },
    })
  })

  it('prepends the system prompt', async () => {
    const wire = await serializeRequest(request({ messages: history, system: 'be helpful' }))
    expect(wire.messages[0]).toEqual({ role: 'system', content: 'be helpful' })
    expect(wire.messages[1]).toEqual({ role: 'user', content: 'hi' })
  })

  it('maps sampling params and stop sequences', async () => {
    const wire = await serializeRequest(request({ messages: history, temperature: 0.2, maxTokens: 100, stop: ['END'] }))
    expect(wire.temperature).toBe(0.2)
    expect(wire.max_tokens).toBe(100)
    expect(wire.stop).toEqual(['END'])
  })

  it('maps tools to the wire function shape', async () => {
    const wire = await serializeRequest(request({
      messages: history,
      tools: [
        { name: 'a', description: 'A', parameters: { type: 'object', properties: {} } },
        { name: 'b', description: 'B', parameters: { type: 'object', properties: { x: { type: 'string' } } } },
      ],
    }))
    expect(wire.tools).toEqual([
      { type: 'function', function: { name: 'a', description: 'A', parameters: { type: 'object', properties: {} } } },
      { type: 'function', function: { name: 'b', description: 'B', parameters: { type: 'object', properties: { x: { type: 'string' } } } } },
    ])
  })

  it('omits an empty tools array', async () => {
    const wire = await serializeRequest(request({ messages: history, tools: [] }))
    expect(wire.tools).toBeUndefined()
  })

  it('resolves an image through the attachment service in a full request', async () => {
    const wire = await serializeRequest(
      request({
        messages: [createUserMessage({ content: [image], source: { kind: 'plugin', plugin: 'test' } })],
      }),
      mockAttachments(),
    )
    expect(wire.messages).toEqual([{
      role: 'user',
      content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } }],
    }])
  })
})
