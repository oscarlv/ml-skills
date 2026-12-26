---
name: llm-agents
description: >
  Design and orchestrate LLM-powered agents using ReAct, Plan-and-Execute, LangGraph state machines,
  CrewAI multi-agent crews, tool/function calling, memory systems, and human-in-the-loop interrupts.
  Use when building tool-using agents, multi-step reasoning loops, or multi-agent workflows.
  For system prompts and tool descriptions see llm-prompt-engineering; for runtime safety see llm-guardrails.
---

# LLM Agents

LLM agents extend language models with tool use, structured reasoning loops, persistent state,
and multi-agent collaboration. Orchestration manages control flow, retries, checkpoints, and
human approvals across multi-step execution.

Tested with: `langgraph>=1.0`, `langchain>=1.0`, `crewai>=1.0`, `openai>=1.0`.

## When to Use

- Building a tool-using agent with structured function-calling arguments
- Orchestrating multi-step workflows with branching, loops, or checkpoints (LangGraph)
- Coordinating specialized agents in sequential or hierarchical teams (CrewAI)
- Adding short-term sliding buffers or semantic long-term memory
- Pausing execution for human approval on high-stakes actions (HITL)

## Architecture Selection

Start with the simplest pattern that solves the task; add orchestration complexity only when a
single tool-calling loop fails.

| Pattern | Control Flow | Best For | Key Tradeoff |
|---|---|---|---|
| **ReAct** | Think → Act → Observe loop | Single-agent QA, lookups, simple tool chains | Low overhead; can drift on long plans |
| **Plan-and-Execute** | Plan once → execute steps → replan | Multi-step tasks with clear decomposition | More predictable; extra planner LLM calls |
| **State Graph (LangGraph)** | Explicit typed state + conditional edges | Cyclic workflows, retries, HITL, checkpoints | Medium learning curve; highest control |
| **Multi-Agent (CrewAI / Hierarchical)** | Role-based crew or supervisor + workers | Distinct domains with >15-20 tools total | Higher token cost and latency |

```
ReAct:                          Plan-and-Execute:
Think → Act → Observe → ...     Plan → Step 1 → Step 2 → Replan

Hierarchical (Supervisor):      Peer Collaboration:
Supervisor                      Agent A ↔ Agent B
  ├─ Worker 1                     ↕         ↕
  ├─ Worker 2                   Agent C ↔ Agent D
  └─ Worker 3
```

## 1. Tool-Calling Loop (OpenAI SDK)

Use `strict: True` with `additionalProperties: false` to enforce schema-validated tool arguments.
Under strict mode, every property must appear in `required`, and JSON Schema `default` values are
ignored — apply defaults in your tool handler after parsing.

```python
import json
from openai import OpenAI

client = OpenAI()

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_database",
            "description": "Search the product database for items matching a query.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "category": {"type": "string", "enum": ["electronics", "clothing", "books"]},
                    "max_results": {"type": "integer", "description": "Max results (use 5 if unspecified)"},
                },
                "required": ["query", "category", "max_results"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a location.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    },
]

def run_agent(user_message: str, execute_tool, max_iterations: int = 5) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools."},
        {"role": "user", "content": user_message},
    ]

    for _ in range(max_iterations):
        response = client.chat.completions.create(
            model="gpt-5-mini", messages=messages, tools=tools
        )
        choice = response.choices[0]
        message = choice.message

        if choice.finish_reason == "length":
            return "Response truncated — raise max_tokens or shorten context."

        if not message.tool_calls:
            return message.content or ""

        # Documented round-trip: convert SDK message object to a plain dict
        messages.append(message.model_dump(exclude_none=True))
        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(tool_call.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            })

    return "Max iterations reached."
```

## 2. LangGraph Workflows & `create_agent`

For a standard tool-calling loop, use `langchain.agents.create_agent` — it replaces the
deprecated `langgraph.prebuilt.create_react_agent` and accepts a `"provider:model"` string,
middleware, and a checkpointer:

```python
from langchain.agents import create_agent

agent = create_agent("openai:gpt-5-mini", tools=[search_database, get_weather])
result = agent.invoke({"messages": [{"role": "user", "content": "Weather in Tokyo?"}]})
```

Use `StateGraph` directly when you need explicit typed state, branching, cycles, or multi-stage
pipelines. Use plain `add_edge` for linear transitions and reserve `add_conditional_edges` for
actual branches:

```python
import operator
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

llm = ChatOpenAI(model="gpt-5-mini")

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next_action: str

def researcher(state: AgentState) -> dict:
    response = llm.invoke(
        [{"role": "system", "content": "Research the topic thoroughly."}] + state["messages"]
    )
    return {"messages": [response], "next_action": "analyze"}

def analyzer(state: AgentState) -> dict:
    response = llm.invoke(
        [{"role": "system", "content": "Analyze the research findings."}] + state["messages"]
    )
    return {"messages": [response], "next_action": "write"}

def writer(state: AgentState) -> dict:
    response = llm.invoke(
        [{"role": "system", "content": "Write a concise summary."}] + state["messages"]
    )
    return {"messages": [response], "next_action": "end"}

workflow = StateGraph(AgentState)
workflow.add_node("research", researcher)
workflow.add_node("analyze", analyzer)
workflow.add_node("write", writer)

workflow.add_edge(START, "research")
workflow.add_edge("research", "analyze")
workflow.add_edge("analyze", "write")
workflow.add_edge("write", END)

app = workflow.compile()
result = app.invoke({"messages": [{"role": "user", "content": "Summarize MLOps trends"}]})
```

## 3. Multi-Agent Orchestration (CrewAI)

```python
from crewai import Agent, Task, Crew, Process

researcher = Agent(
    role="ML Research Analyst",
    goal="Research the latest MLOps tools and best practices",
    backstory="Expert ML engineer with deep knowledge of the MLOps ecosystem",
    tools=[search_tool, web_scraper],
    llm="gpt-5-mini",
)

architect = Agent(
    role="ML Systems Architect",
    goal="Design scalable ML pipeline architectures",
    backstory="Senior architect experienced in production ML platforms",
    tools=[diagram_tool],
    llm="gpt-5-mini",
)

writer = Agent(
    role="Technical Writer",
    goal="Create clear, actionable technical documentation",
    backstory="Technical writer specialized in ML systems",
    llm="gpt-5-mini",
)

research_task = Task(
    description="Research current MLOps tooling for {topic}",
    expected_output="Research report comparing available tools",
    agent=researcher,
)
design_task = Task(
    description="Design an architecture for {topic} using the research",
    expected_output="Architecture document with component breakdown",
    agent=architect,
)
doc_task = Task(
    description="Write user-facing documentation based on the architecture",
    expected_output="Clear, actionable documentation",
    agent=writer,
)

crew = Crew(
    agents=[researcher, architect, writer],
    tasks=[research_task, design_task, doc_task],
    process=Process.sequential,
    verbose=True,
)
result = crew.kickoff(inputs={"topic": "feature store implementation"})
```

## 4. Agent Memory

Combine a bounded short-term buffer with a vector-backed long-term store (cache embeddings on
write rather than re-encoding every lookup). See [references/REFERENCE.md](references/REFERENCE.md)
for Chroma-backed semantic and episodic memory examples.

```python
import numpy as np

class AgentMemory:
    def __init__(self, summarize_fn, embed_fn, max_short_term: int = 20):
        self.short_term: list[dict] = []
        self.long_term: list[tuple[dict, np.ndarray]] = []
        self.max_short_term = max_short_term
        self.summarize_fn = summarize_fn
        self.embed_fn = embed_fn

    def add(self, message: dict) -> None:
        self.short_term.append(message)
        if len(self.short_term) > self.max_short_term:
            summary_text = self.summarize_fn(self.short_term[:5])
            vec = np.asarray(self.embed_fn(summary_text), dtype=np.float32)
            vec = vec / max(np.linalg.norm(vec), 1e-12)
            self.long_term.append(({"content": summary_text}, vec))
            self.short_term = self.short_term[5:]

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.long_term:
            return []
        q = np.asarray(self.embed_fn(query), dtype=np.float32)
        q = q / max(np.linalg.norm(q), 1e-12)
        scored = [(mem, float(q @ vec)) for mem, vec in self.long_term]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [mem for mem, _ in scored[:top_k]]
```

## 5. Human-in-the-Loop (LangGraph `interrupt()`)

Use `interrupt()` inside a node and resume with `Command(resume=...)` backed by a checkpointer
(`InMemorySaver` for dev, persistent store for prod). This replaces node-granular
`interrupt_before=[...]` when you need to pass a payload and receive a decision back.

```python
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

def sensitive_action(state: AgentState) -> dict:
    decision = interrupt({
        "question": "Approve this action?",
        "action": state["next_action"],
    })
    if decision != "approve":
        return {"messages": [{"role": "assistant", "content": "Action cancelled by user."}]}
    return {"messages": [{"role": "assistant", "content": execute_sensitive_tool(state)}]}

graph = StateGraph(AgentState)
graph.add_node("sensitive_action", sensitive_action)
graph.add_edge(START, "sensitive_action")
graph.add_edge("sensitive_action", END)

app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "t1"}}

paused = app.invoke({"messages": [], "next_action": "delete_records"}, config=config)
print(paused["__interrupt__"])  # payload sent to reviewer

resumed = app.invoke(Command(resume="approve"), config=config)
```

## Best Practices

1. **Limit tool count and scope** — keep under 15-20 tools per agent; split into sub-agents beyond that.
2. **Never fake a sandbox** — `eval`/`exec` with stripped `__builtins__` and substring blocklists are trivially escapable. Use an AST whitelist for arithmetic (see [scripts/build_agent.py](scripts/build_agent.py)) and a container (`--network=none`, read-only rootfs, non-root) or hosted sandbox (E2B, Modal) for arbitrary code.
3. **Enforce max iterations and timeouts** — cap loop iterations (typically 5-25) and per-tool timeouts to prevent runaway costs.
4. **Validate tool arguments with strict schemas** — enable `strict: True` and return structured tool responses instead of raw API payloads.
5. **Handle tool errors inside the loop** — return concise error messages to the model so it can recover or ask for help.
6. **Checkpoint long-running graphs** — persist state for resume, replay, and human-in-the-loop approvals.
7. **Require HITL for irreversible actions** — gate deletions, emails, external writes, and PII access behind `interrupt()`.
8. **Trace every step** — log thought, tool call, arguments, observation, and token count per iteration.

## Scripts

- [scripts/build_agent.py](scripts/build_agent.py) — Tool-using ReAct agent builder with AST-safe arithmetic calculator (`safe_eval_arithmetic`), memory, and structured `AgentResult`.
- [scripts/multi_agent.py](scripts/multi_agent.py) — Multi-agent orchestrator supporting sequential, parallel, and hierarchical routing with execution traces.

## References

- [references/REFERENCE.md](references/REFERENCE.md) — Framework comparison matrix (LangGraph, CrewAI, AutoGen, Semantic Kernel, Haystack), Plan-and-Execute/LATS/Reflexion patterns, vector/episodic memory, code-execution isolation guidance, and failure-mode debugging.

## Related Skills

- **Upstream:** `llm-deployment` (model endpoint the agent calls)
- **Downstream:** `observability` (agent/tool call tracing and token monitoring) · `llm-guardrails` (runtime tool-use and input/output safety)
- **See also:** `llm-prompt-engineering` (system prompts and tool descriptions) · `llm-evaluation` (end-to-end task and tool-accuracy evals) · `cost-optimization` (managing multi-step token spend)
