"""A small tool-calling agent loop (LangGraph) with limits and approvals enforced in code.

Used for the orchestrator and for both specialists. Per request it:
  * caps model calls (`max_model_calls`) and runs per tool (`tool_limits`);
  * only executes tools in its own registry (an allow-list built in code);
  * pauses with `interrupt()` before any tool named in `approval_required`.

"Per request" means per invoke: callers pass fresh zeroed counters as input, and
a resume (`Command(resume=...)`) keeps the counters from the paused run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt


class ToolNotAllowed(KeyError):
    """Raised when an agent asks its registry for a tool outside its allow-list."""


@dataclass
class AgentTool:
    name: str
    description: str
    parameters: dict 
    run: Callable[[dict, RunnableConfig], Awaitable[str]]

    def spec(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class ToolRegistry:
    """The only tools an agent can see or run."""
    tools: dict[str, AgentTool] = field(default_factory=dict)

    def get(self, name: str) -> AgentTool:
        if name not in self.tools:
            raise ToolNotAllowed(name)
        return self.tools[name]

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self.tools)


@dataclass(frozen=True)
class Limits:
    max_model_calls: int
    tool_limits: dict[str, int]  
    default_tool_limit: int = 3


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    model_calls: int
    tool_counts: dict[str, int]


def fresh_input(messages: list[BaseMessage]) -> dict:
    """Input for a new request: new messages plus zeroed counters."""
    return {"messages": messages, "model_calls": 0, "tool_counts": {}}


def text_of(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def build_agent(
    *,
    name: str,
    model: Any,
    system_prompt: str,
    registry: ToolRegistry,
    limits: Limits,
    approval_required: frozenset[str] = frozenset(),
    checkpointer: Any = None,
):
    specs = [t.spec() for t in registry.tools.values()]
    # parallel_tool_calls is OpenAI-only; Gemini rejects it (extra extra calls are skipped in tools_node anyway).
    extra = {"parallel_tool_calls": False} if type(model).__module__.startswith("langchain_openai") else {}
    bound = model.bind_tools(specs, **extra) if specs else model

    async def model_node(state: AgentState) -> dict:
        if state["model_calls"] >= limits.max_model_calls:
            msg = f"[{name}] Stopped: reached the limit of {limits.max_model_calls} model calls for this request."
            return {"messages": [AIMessage(content=msg)]}
        reply = await bound.ainvoke([SystemMessage(content=system_prompt), *state["messages"]])
        return {"messages": [reply], "model_calls": state["model_calls"] + 1}

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) and isinstance(last, AIMessage) and not _is_stop(last) else END

    def _is_stop(msg: AIMessage) -> bool:
        return text_of(msg).startswith(f"[{name}] Stopped")

    async def tools_node(state: AgentState, config: RunnableConfig) -> Command:
        calls = state["messages"][-1].tool_calls
        first, rest = calls[0], calls[1:]
        counts = dict(state["tool_counts"])
        out: list[BaseMessage] = []

        # One tool call at a time (keeps approvals simple); answer the others so history stays valid.
        for extra in rest:
            out.append(ToolMessage(content="Skipped: only one tool call per step is allowed. Call it again if still needed.",
                                   tool_call_id=extra["id"], name=extra["name"]))

        tool_name, args = first["name"], first.get("args") or {}
        try:
            tool = registry.get(tool_name)
        except ToolNotAllowed:
            out.insert(0, ToolMessage(content=f"Error: tool '{tool_name}' is not available to this agent.",
                                      tool_call_id=first["id"], name=tool_name))
            return Command(update={"messages": out}, goto="model")

        cap = limits.tool_limits.get(tool_name, limits.default_tool_limit)
        if counts.get(tool_name, 0) >= cap:
            out.insert(0, ToolMessage(content=f"Error: tool limit reached for '{tool_name}'.",
                                      tool_call_id=first["id"], name=tool_name))
            stop = AIMessage(content=f"[{name}] Stopped: '{tool_name}' can run at most {cap} time(s) per request.")
            return Command(update={"messages": [*out, stop]}, goto=END)

        if tool_name in approval_required:
            # Pauses the whole graph (and any parent graph) until the app resumes with a decision.
            decision = interrupt({"agent": name, "tool": tool_name, "args": args})
            approved = decision.get("approved") if isinstance(decision, dict) else bool(decision)
            if not approved:
                counts[tool_name] = counts.get(tool_name, 0) + 1
                out.insert(0, ToolMessage(
                    content="REJECTED: the guest did not approve this action. It was NOT performed.",
                    tool_call_id=first["id"], name=tool_name))
                return Command(update={"messages": out, "tool_counts": counts}, goto="model")

        try:
            result = await tool.run(args, config)
        except GraphBubbleUp:  # an interrupt raised by a nested specialist must keep travelling up
            raise
        except Exception as exc:  # clear reply to the model instead of a crash
            result = f"Error: {type(exc).__name__}: {exc}"
        counts[tool_name] = counts.get(tool_name, 0) + 1
        out.insert(0, ToolMessage(content=result if isinstance(result, str) else json.dumps(result),
                                  tool_call_id=first["id"], name=tool_name))
        return Command(update={"messages": out, "tool_counts": counts}, goto="model")

    g = StateGraph(AgentState)
    g.add_node("model", model_node)
    g.add_node("tools", tools_node)
    g.set_entry_point("model")
    g.add_conditional_edges("model", after_model, {"tools": "tools", END: END})
    return g.compile(checkpointer=checkpointer)
