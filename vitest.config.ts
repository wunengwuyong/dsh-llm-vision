// @ts-nocheck
/**
 * Repository-outside test runner config: resolves the @deepseek-ai/* package
 * graph against the built packages of a running dsh web profile
 * ($DSH_HOME/profiles/node_modules) instead of pnpm workspace links, so the
 * unit tests execute without touching the monorepo. Exported as a plain
 * object (no `import ... from 'vitest/config'`) because this directory has no
 * node_modules of its own to resolve vitest from; the runner binary supplies
 * the framework.
 */
export default {
  resolve: {
    alias: [
      {
        find: 'vitest',
        replacement: 'E:/DeepseekHarness/deepseek-harness-master/node_modules/vitest/dist/index.js',
      },
      {
        find: '@deepseek-ai',
        replacement: 'C:/Users/huang/.dsh/profiles/node_modules/@deepseek-ai',
      },
      {
        find: 'eventsource-parser/stream',
        replacement: 'C:/Users/huang/.dsh/profiles/node_modules/eventsource-parser/dist/stream.js',
      },
      {
        find: 'eventsource-parser',
        replacement: 'C:/Users/huang/.dsh/profiles/node_modules/eventsource-parser/dist/index.js',
      },
    ],
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.spec.ts'],
  },
}
