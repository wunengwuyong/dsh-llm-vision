import { afterEach, describe, expect, it } from 'vitest'
import { createServer, type Server } from 'node:http'
import { once } from 'node:events'
import type { AddressInfo } from 'node:net'
import { AttachmentId } from '@deepseek-ai/dsh-attachment'
import type { AttachmentStore, ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import { resolveRetryPolicy } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'
import { VisionAdapter } from '../src/adapter.ts'

/** 0x01 0x02 0x03 encodes to base64 `AQID`. */
const pngRef: ImageAttachmentRef = {
  attachmentId: AttachmentId(`sha256:${'a'.repeat(64)}`),
  mediaType: 'image/png',
  bytes: 3,
  width: 1,
  height: 1,
}

/** An attachment store whose readImage increments `reads.count` when called. */
function attachmentStore(reads?: { count: number }): AttachmentStore {
  return {
    readImage: (ref: ImageAttachmentRef) => {
      if (reads !== undefined) reads.count += 1
      return Promise.resolve({ ref, data: Uint8Array.of(1, 2, 3) })
    },
  } as unknown as AttachmentStore
}

const SSE = (payload: object): string => `data: ${JSON.stringify(payload)}\n\n`

const servers: Server[] = []

afterEach(async () => {
  while (servers.length > 0) {
    const server = servers.pop()
    if (server !== undefined) await new Promise<void>(resolve => server.close(() => resolve()))
  }
})

/** Spin up a mock OpenAI-compatible endpoint that captures the request body. */
async function mockEndpoint(respond: (body: unknown) => string): Promise<{ url: string; bodies: unknown[] }> {
  const bodies: unknown[] = []
  const server = createServer((req, res) => {
    let raw = ''
    req.setEncoding('utf8')
    req.on('data', (chunk: string) => { raw += chunk })
    req.on('end', () => {
      bodies.push(JSON.parse(raw) as unknown)
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      res.end(respond(JSON.parse(raw) as unknown))
    })
  })
  servers.push(server)
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const { port } = server.address() as AddressInfo
  return { url: `http://127.0.0.1:${port}/v1`, bodies }
}

function connection(baseURL: string) {
  return {
    apiKeyEnv: credentialRef('OPENAI_API_KEY'),
    baseURL,
    maxTokens: 4096,
    defaultContextWindow: 128_000,
    models: [],
    streamIdleTimeoutMs: 30_000,
    retryPolicy: resolveRetryPolicy(undefined, 'llm-vision: test'),
  }
}

function request(overrides: Partial<GenerateOptions> = {}): GenerateOptions {
  return { provider: 'openai-vision', model: 'gpt-4o', messages: [], ...overrides }
}

async function collect(stream: AsyncIterable<StreamChunk>): Promise<StreamChunk[]> {
  const out: StreamChunk[] = []
  for await (const chunk of stream) out.push(chunk)
  return out
}

describe('VisionAdapter.stream', () => {
  it('sends an image as a base64 data URL and streams the response', async () => {
    const { url, bodies } = await mockEndpoint(() =>
      SSE({ choices: [{ delta: { role: 'assistant', content: null, reasoning_content: '' } }] })
      + SSE({ choices: [{ delta: { content: 'A ' } }] })
      + SSE({ choices: [{ delta: { content: 'cat' } }] })
      + SSE({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 120, completion_tokens: 3 } })
      + 'data: [DONE]\n\n')

    const adapter = new VisionAdapter({
      options: () => connection(url),
      resolveApiKey: () => Promise.resolve('test-key'),
      resolveAttachments: () => attachmentStore(),
    })

    const chunks = await collect(adapter.stream(request({
      messages: [{
        id: 'msg-1' as never,
        role: 'user',
        source: { kind: 'plugin', plugin: 'test' },
        content: [
          { type: 'text', text: 'what is in this image?' },
          { type: 'image', attachment: pngRef },
        ],
      }],
    })))

    // The wire request carried the image as a data URL.
    const wire = bodies[0] as { model: string; messages: { role: string; content: unknown }[] }
    expect(wire.model).toBe('gpt-4o')
    expect(wire.messages[0]).toMatchObject({
      role: 'user',
      content: [
        { type: 'text', text: 'what is in this image?' },
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } },
      ],
    })

    // The response streamed through translate.
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'text' },
      { type: 'text-delta', index: 0, text: 'A ' },
      { type: 'text-delta', index: 0, text: 'cat' },
      { type: 'block-end', index: 0, block: { type: 'text', text: 'A cat' } },
      { type: 'usage', usage: { inputTokens: 120, outputTokens: 3 } },
      { type: 'finish', reason: { kind: 'stop' } },
    ])
  })

  it('does not consult attachments for text-only requests', async () => {
    const { url } = await mockEndpoint(() =>
      SSE({ choices: [{ delta: { content: 'hi' } }] })
      + SSE({ choices: [{ delta: {}, finish_reason: 'stop' }] })
      + 'data: [DONE]\n\n')

    const reads = { count: 0 }
    const adapter = new VisionAdapter({
      options: () => connection(url),
      resolveApiKey: () => Promise.resolve('test-key'),
      resolveAttachments: () => attachmentStore(reads),
    })

    const chunks = await collect(adapter.stream(request({
      messages: [{
        id: 'msg-1' as never,
        role: 'user',
        source: { kind: 'plugin', plugin: 'test' },
        content: [{ type: 'text', text: 'hi' }],
      }],
    })))

    expect(reads.count).toBe(0)
    expect(chunks.some(chunk => chunk.type === 'finish' && chunk.reason.kind === 'stop')).toBe(true)
  })

  it('fails with UNSUPPORTED_CONTENT when images are present but no attachment service is mounted', async () => {
    const { url } = await mockEndpoint(() => '')
    const adapter = new VisionAdapter({
      options: () => connection(url),
      resolveApiKey: () => Promise.resolve('test-key'),
      // No resolveAttachments hook: the durable service is absent.
    })

    await expect(collect(adapter.stream(request({
      messages: [{
        id: 'msg-1' as never,
        role: 'user',
        source: { kind: 'plugin', plugin: 'test' },
        content: [{ type: 'image', attachment: pngRef }],
      }],
    })))).rejects.toMatchObject({ code: 'UNSUPPORTED_CONTENT' })
  })
})
