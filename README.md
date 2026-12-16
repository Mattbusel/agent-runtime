# agent-runtime: Agents that run like infrastructure.

[![Crates.io](https://img.shields.io/crates/v/llm-agent-runtime.svg)](https://crates.io/crates/llm-agent-runtime) [![docs.rs](https://docs.rs/llm-agent-runtime/badge.svg)](https://docs.rs/llm-agent-runtime) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Agents are services now. *Build them like services.*** Most agent frameworks are scripts that grew. llm-agent-runtime is a Rust crate on Tokio: ReAct and plan-execute loops, memory and a knowledge graph, streaming Anthropic and OpenAI providers, and a message bus so agents can talk to each other. Every agent can be tested with no API key.

| **2** | **0** | **152** | **6** |
|---|---|---|---|
| [reasoning loops: ReAct and plan-execute](https://github.com/Mattbusel/agent-runtime) | [API keys needed to test an agent](https://github.com/Mattbusel/agent-runtime) | [crates.io downloads](https://crates.io/crates/llm-agent-runtime) | [GitHub stars](https://github.com/Mattbusel/agent-runtime/stargazers) |

```sh
cargo add llm-agent-runtime --features anthropic,openai
```

ReAct · plan-execute · memory · knowledge graph · message bus · mock provider for tests

**Already done.**

- **ReAct and plan-execute.** Two proven reasoning patterns as library primitives.
- **Memory and a knowledge graph.** State an agent can query, not only a transcript.
- **A message bus.** Agents that hand work to each other inside one runtime.

**Where this goes.**

- **Agent systems with the reliability of servers.** Built so an agent fleet can be deployed, observed and tested like any other Rust service.

Project site: https://mattbusel.github.io/agent-runtime/

## Install

```toml
llm-agent-runtime = { version = "1.76", features = ["anthropic", "openai"] }
```

## Use

```rust,no_run
use llm_agent_runtime::prelude::*;
use llm_agent_runtime::providers::AnthropicProvider;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), AgentRuntimeError> {
    let api_key = std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY not set");
    let provider = Arc::new(AnthropicProvider::new(api_key));

    let runtime = AgentRuntime::builder()
        .with_agent_config(AgentConfig::new(10, "claude-sonnet-4-6"))
        .build();

    let session = runtime
        .run_agent_with_provider(AgentId::new("agent-1"), "What is 6 * 7?", provider)
        .await?;

    println!("Answer: {}", session.final_answer().unwrap_or_default());
    Ok(())
}
```

[Docs](https://docs.rs/llm-agent-runtime) · [crates.io](https://crates.io/crates/llm-agent-runtime)

More: [docs/DETAILS.md](docs/DETAILS.md)

License: MIT