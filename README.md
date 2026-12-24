# Pi Virtual Model Router

A cost-aware virtual model router for [Pi](https://pi.dev) using `pi.registerVirtualModel()`.

It registers `router/auto` and chooses a physical model and thinking level for each request:

- **Architect**: planning, architecture, and complex reasoning
- **Review**: code review, debugging, and verification
- **Build**: well-defined implementation, refactors, and tests
- **Quick**: simple questions, summaries, and compaction

Requires Pi **1.11.0 or newer** and a classifier model available through your Pi provider authentication.

## Install

From npm:

```bash
pi install npm:pi-smart-auto-router
```

From git:

```bash
pi install git:github.com/yssf-io/pi-smart-auto-router
```

Or try it for one invocation without installing it into settings:

```bash
pi -e npm:pi-smart-auto-router --model router/auto
```

Then start or reload Pi, select `router/auto` with `/model`, or run:

```bash
pi --model router/auto
```

## Default routing

The defaults use models available through OpenCode Go and Mistral. Change them for your own providers and subscription before using the router.

| Role        | Default provider/model            | Thinking |
| ----------- | --------------------------------- | -------- |
| `architect` | `mistral/mistral-5-flash`         | `high`   |
| `review`    | `mistral/mistral-5-flash`         | `medium` |
| `build`     | `opencode-go/deepseek-v4.1-flash` | `low`    |
| `quick`     | `mistral/mistral-5-nano`          | `low`    |

`mistral-5-flash` does not support `medium`; Pi clamps that setting upward to `high`.

The classifier defaults to:

1. `opencode-go/gemini-decision-2`
2. `opencode/gemini-decision-2`

The extension uses Pi's native `ctx.modelRegistry.classify()` API and a three-second shared deadline across classifier candidates. If classification fails or times out, it falls back to the previous model or `build`.

## Configure your models

Edit `ROUTING_CONFIG` near the top of `extensions/smart-router.ts`:

```ts
export const ROUTING_CONFIG: RoutingConfig = {
  roles: {
    architect: {
      provider: "your-provider",
      id: "your-architect-model",
      thinkingLevel: "high",
      capacityFallback: "build",
    },
    review: {
      provider: "your-provider",
      id: "your-review-model",
      thinkingLevel: "medium",
      capacityFallback: "build",
    },
    build: {
      provider: "your-provider",
      id: "your-build-model",
      thinkingLevel: "low",
      capacityFallback: "quick",
    },
    quick: {
      provider: "your-provider",
      id: "your-quick-model",
      thinkingLevel: "low",
      capacityFallback: "build",
    },
  },
  classifier: {
    candidates: [
      { provider: "your-classifier-provider", id: "your-decision-model" },
    ],
    timeoutMs: 3_000,
  },
  // ...
};
```

Then run `/reload`.

The package has no runtime model dependencies other than Pi's host-provided packages. Provider credentials are managed by Pi (`/login` or environment variables) and are never included in this package.

## Cache-aware behavior

- Only `reason: "user"` requests invoke the classifier.
- Continuation and ordinary retry requests stay on the exact `failed ?? previous` physical model and thinking level.
- Rate-limit, overload, and temporary-capacity retries use the role's `capacityFallback`, enabling cross-provider failover.
- `direct` requests, such as compaction summaries, always route to `quick`.
- The selected phase is stored in `request.state` on the session branch.
- With an active phase, a phase-shift probability below `0.75` stays pinned to the previous physical model to protect the prompt cache.
- Depth `3` classifications can promote `build` or `quick` to `architect`.

## Manual pin

Override automatic routing for the current session:

```text
/pin architect
/pin review
/pin build
/pin quick
/pin auto
```

`/pin auto` clears the session pin. Pins are stored as session entries, so they follow the active session branch and survive reloads. They do not change defaults for other sessions. Select `router/auto` for the router to run.

## Diagnostics

Set `diagnostics.enabled` to `true` (the default) to write JSONL records to:

```text
~/.pi/agent/smart-router.log
```

Inspect recent records:

```bash
tail -n 20 ~/.pi/agent/smart-router.log
```

Show classifier attempts only:

```bash
rg '"event":"classifier"' ~/.pi/agent/smart-router.log | tail -n 10
```

Each `classifier` record contains the provider/model, duration, status, probabilities, depth, usage, and error when available. Each `route` record contains the final physical model, thinking level, route reason, and router state. Records for the same request share a `requestId`.

### Privacy

The published default is designed not to record conversation text:

```ts
diagnostics: {
  enabled: true,
  logFile: "~/.pi/agent/smart-router.log",
  conversation: "none",
  includeSystem: false,
  includeToolResults: false,
  includeThinking: false,
  includeToolCalls: false,
  maxMessages: 12,
  maxCharsPerMessage: 4_000,
  rawClassifierResult: true,
}
```

For local tuning, set `conversation: "recent"` to include recent user/assistant text and the exact classifier input. For full diagnostics, use `"full"` and opt in to system messages, tool results, thinking, and tool calls. Messages are bounded by `maxMessages` and `maxCharsPerMessage`.

Image base64 data is never written to diagnostics. Even with verbosity enabled, the log can contain private prompts or tool output, so review and protect it before sharing.

Set `diagnostics.enabled: false` or `conversation: "none"` to control what is written. The same diagnostics exist in the source used by this package; there is no hidden telemetry.

## Package development

The package is intentionally a single, dependency-free TypeScript extension:

```text
pi-smart-router/
├── package.json
├── extensions/
│   └── smart-router.ts
└── README.md
```

Check what npm will publish:

```bash
npm pack --dry-run
```

Publish (after creating the GitHub repository and logging in to npm):

```bash
npm login
npm publish
```

The `pi-package` keyword and `pi.extensions` manifest make the package discoverable in the [Pi package gallery](https://pi.dev/packages).

