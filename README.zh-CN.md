# llm-agent-policy

[English](./README.md) | [简体中文](./README.zh-CN.md)

一个保留能力的 `llm.ChatModel` 装饰器，在请求、响应和流式边界处运行类型化的策略门控（gate，护栏）。

属于 [llm-agent 生态](https://github.com/costa92/llm-agent-ecosystem)的一部分。

## 安装

```bash
go get github.com/costa92/llm-agent-policy
```

```go
import "github.com/costa92/llm-agent-policy"
```

本 module 面向 Go 1.26，仅依赖 `github.com/costa92/llm-agent` 与 `github.com/costa92/llm-agent-contract`（即 `llm` 契约包），不引入任何第三方依赖。

## 提供的能力

`policy` 包装任意 `llm.ChatModel`，在五个生命周期位置运行一条 **门控（gate）** 链。每个 gate 检查请求/响应并返回一个 `Decision`；装饰器在不改变被包装模型能力的前提下执行该决策。

### 入口

- `Wrap(model llm.ChatModel, gates ...Gate) llm.ChatModel` —— 便捷构造器；等价于 `WrapConfig(model, Config{Gates: gates})`。
- `WrapConfig(model llm.ChatModel, cfg Config) llm.ChatModel` —— 结构化选项构造器。两者都返回一个通过 8 路类型断言保留内层模型可选能力（`llm.ToolCaller`、`llm.Embedder`、`llm.StructuredOutputs`）的包装器，因此策略层对下游的工具/嵌入/schema 使用是透明的。
- `Config{ Gates []Gate; OnDecision func(Decision) }` —— `OnDecision` 对每个非 `Allow` 决策同步触发（nil 安全；panic 会被恢复），它无法阻塞请求路径。

### gate 扩展接缝

```go
type Gate interface {
    Inspect(ctx context.Context, ev Event) Decision
    Name() string
}
```

- `Event{ Kind EventKind; Req *llm.Request; Resp *llm.Response; Delta *llm.StreamEvent }` —— 传给 gate 的类型化联合。`EventKind` 为 `PreGenerate`、`PostGenerate`、`PreStream`、`StreamDelta`、`PostStream` 之一。
- `Decision{ Action DecisionAction; Reason string; Replacement string; Gate string }` —— `DecisionAction` 为 `Allow`、`Block`、`Redact`、`Replace` 之一。`Allow` 是零值（不返回任何内容的 gate 即为不干预）。`Gate` 字段由装饰器从 `Name()` 填充。

gate 按注册顺序运行。第一个 `Block` 胜出并短路整条链（以 `*BlockedError` 形式抛出）。`Replace` 重写请求（最后一条 user 角色的 `Message.Content`，否则为 `SystemPrompt`）并继续。`Redact` 就地重写响应或流式 delta 并继续。

### 阻断错误

- `ErrBlocked` —— 伞形哨兵错误；用 `errors.Is(err, policy.ErrBlocked)` 检测。
- `BlockedError{ Gate, Reason string; Decision Decision; Wrapped error }` —— 富错误；对 `ErrBlocked` 满足 `errors.Is`，并对 `Wrapped` 满足 unwrap。用 `errors.As` 内省。

### 内置 gate

- `NewInjectionScanner() Gate` —— 请求侧的提示词注入检测。对 `SystemPrompt` 加全部消息内容按四个命名模式（`instruction_override`、`disregard_above`、`role_override`、`prompt_exfiltration`）扫描；首个命中即 `Block`，并以该模式名作为 `Decision.Reason`。
- `NewMaxInputLen(n int) Gate` —— 请求侧的字节上限。当输入总字节数超过 `n` 时 `Block`（`Reason: "length_exceeded"`）；上界为闭区间（`total == n` 放行）。非正的 `n` 将关闭强制。
- `NewPIIRedactor(opts ...PIIOption) Gate` —— 对 email、phone、IPv4 的匹配进行 PII 脱敏。在 `PreGenerate` 时 `Replace` 最后一条 user 消息；在 `PostGenerate` 时 `Redact` 响应文本（`Reason: "pii_redacted"`）。逐 delta 的流式脱敏默认关闭；通过 `WithStreamRedaction()` 选项开启。

## 用法

用 `Wrap` 组合内置 gate：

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

用 `WrapConfig` 观察决策：

```go
guarded := policy.WrapConfig(model, policy.Config{
    Gates:      []policy.Gate{policy.NewPIIRedactor()},
    OnDecision: func(d policy.Decision) { log.Printf("%s: %s", d.Gate, d.Reason) },
})
```

自定义 gate 实现 `Gate` 接口并在 `ev.Kind` 上分发。

## 与生态的关系

`policy` 从核心 `llm-agent` module 中抽取而来（Phase A extraction），基于 `llm-agent-contract` 的 `llm.ChatModel` 契约工作。该装饰器复刻 `otelmodel.Wrap` 的形态；推荐的组合栈为：

```go
policy.Wrap(otelmodel.Wrap(provider))
```

外层策略层在请求被观测前先行拒绝，中间层（`otelmodel`）记录遥测，内层 provider 执行调用。

## 开发

```bash
GOWORK=off go vet ./...
GOWORK=off go build ./...
GOWORK=off go test ./... -count=1
```
