# llm-agent-policy

[English](./README.md) | [简体中文](./README.zh-CN.md)

A capability-preserving `llm.ChatModel` decorator that runs typed policy gates (guardrails) at request, response, and stream boundaries.

Part of the [llm-agent ecosystem](https://github.com/costa92/llm-agent-ecosystem).

## Install

```bash
go get github.com/costa92/llm-agent-policy
```

```go
import "github.com/costa92/llm-agent-policy"
```

The module targets Go 1.26 and depends only on `github.com/costa92/llm-agent` and `github.com/costa92/llm-agent-contract` (the `llm` contract package). It adds no third-party dependencies.

## What it provides

`policy` wraps any `llm.ChatModel` and runs a chain of **gates** at five lifecycle positions. Each gate inspects the request/response and returns a `Decision`; the decorator enforces it without changing the wrapped model's capabilities.

### Entry points

- `Wrap(model llm.ChatModel, gates ...Gate) llm.ChatModel` — convenience constructor; equivalent to `WrapConfig(model, Config{Gates: gates})`.
- `WrapConfig(model llm.ChatModel, cfg Config) llm.ChatModel` — structured-option constructor. Both return a wrapper that preserves the inner model's optional capabilities (`llm.ToolCaller`, `llm.Embedder`, `llm.StructuredOutputs`) via an 8-way type switch, so the policy layer is transparent to downstream tool/embed/schema use.
- `Config{ Gates []Gate; OnDecision func(Decision) }` — `OnDecision` fires synchronously for every non-`Allow` decision (nil-safe; panics are recovered). It cannot block the request path.

### The gate seam

```go
type Gate interface {
    Inspect(ctx context.Context, ev Event) Decision
    Name() string
}
```

- `Event{ Kind EventKind; Req *llm.Request; Resp *llm.Response; Delta *llm.StreamEvent }` — the typed union passed to a gate. `EventKind` is one of `PreGenerate`, `PostGenerate`, `PreStream`, `StreamDelta`, `PostStream`.
- `Decision{ Action DecisionAction; Reason string; Replacement string; Gate string }` — `DecisionAction` is one of `Allow`, `Block`, `Redact`, `Replace`. `Allow` is the zero value (a gate that returns nothing is non-interfering). `Gate` is populated by the decorator from `Name()`.

Gates run in registration order. The first `Block` wins and short-circuits the chain (surfaced as `*BlockedError`). `Replace` rewrites the request (last user-role `Message.Content`, else `SystemPrompt`) and continues. `Redact` rewrites the response or stream delta in place and continues.

### Block errors

- `ErrBlocked` — the umbrella sentinel; detect with `errors.Is(err, policy.ErrBlocked)`.
- `BlockedError{ Gate, Reason string; Decision Decision; Wrapped error }` — the rich error; satisfies `errors.Is` against `ErrBlocked` and unwraps `Wrapped`. Introspect with `errors.As`.

### Built-in gates

- `NewInjectionScanner() Gate` — request-side prompt-injection detection. Scans `SystemPrompt` + all message content against four named patterns (`instruction_override`, `disregard_above`, `role_override`, `prompt_exfiltration`); first match `Block`s with that name as `Decision.Reason`.
- `NewMaxInputLen(n int) Gate` — request-side byte cap. `Block`s (`Reason: "length_exceeded"`) when total input bytes exceed `n`; the bound is inclusive (`total == n` allows). A non-positive `n` disables enforcement.
- `NewPIIRedactor(opts ...PIIOption) Gate` — redacts email, phone, and IPv4 matches. On `PreGenerate` it `Replace`s the last user message; on `PostGenerate` it `Redact`s the response text (`Reason: "pii_redacted"`). Per-delta stream redaction is off by default; enable it with the `WithStreamRedaction()` option.

## Usage

Compose the built-in gates with `Wrap`:

```go
guarded := policy.Wrap(model,
    policy.NewInjectionScanner(),
    policy.NewMaxInputLen(32_000),
    policy.NewPIIRedactor(),
)

resp, err := guarded.Generate(ctx, req)
if errors.Is(err, policy.ErrBlocked) {
    var be *policy.BlockedError
    if errors.As(err, &be) {
        log.Printf("blocked by %s: %s", be.Gate, be.Reason)
    }
}
```

Use `WrapConfig` to observe decisions:

```go
guarded := policy.WrapConfig(model, policy.Config{
    Gates:      []policy.Gate{policy.NewPIIRedactor()},
    OnDecision: func(d policy.Decision) { log.Printf("%s: %s", d.Gate, d.Reason) },
})
```

Custom gates implement the `Gate` interface and switch on `ev.Kind`.

## Relationship to the ecosystem

`policy` was extracted from the core `llm-agent` module (Phase A extraction) and operates on the `llm.ChatModel` contract from `llm-agent-contract`. The decorator mirrors the `otelmodel.Wrap` shape; the documented composition stack is:

```go
policy.Wrap(otelmodel.Wrap(provider))
```

The outer policy layer denies before the request is observed, the middle layer (`otelmodel`) records telemetry, and the inner provider does the call.

## Development

```bash
GOWORK=off go vet ./...
GOWORK=off go build ./...
GOWORK=off go test ./... -count=1
```
