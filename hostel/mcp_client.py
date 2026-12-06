"""Loads tools from the MCP server as AgentTools, filtered by an allow-list.

The guest id is never part of the schema the model sees. It is injected here from
the logged-in session (the GuestContext in the run config), so a model cannot
read or change another guest's booking.
"""

from __future__ import annotations

import copy
import json
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig
from mcp import Client, StdioServerParameters

from .agent_loop import AgentTool, ToolRegistry
from .context import context_from

INJECTED = ("guest_id", "room")  # supplied by the app, never by the model


def stdio_server() -> StdioServerParameters:
    """Launch hostel/mcp_server.py as a subprocess speaking MCP over stdio."""
    return StdioServerParameters(command=sys.executable, args=["-m", "hostel.mcp_server"])


def _inline_refs(schema: dict) -> dict:
    """Replace "$ref" pointers into "$defs" with the definitions themselves.

    Gemini ignores "$defs"/"$ref" ("key '$defs' is not supported in schema"), which would hide the
    structure of nested models such as OrderLine.
    """
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return walk({**defs[ref.rsplit("/", 1)[1]], **extra})
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema) if defs else schema


def _hide_injected(schema: dict) -> dict:
    s = _inline_refs(copy.deepcopy(schema))
    for field in INJECTED:
        s.get("properties", {}).pop(field, None)
        if field in s.get("required", []):
            s["required"].remove(field)
    return s


def _render(result: Any) -> str:
    data = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if data:
        return json.dumps(data.get("result", data) if list(data) == ["result"] else data)
    return "".join(getattr(c, "text", "") for c in result.content)


async def load_tools(client: Client, allowed: frozenset[str]) -> ToolRegistry:
    """Return a registry holding exactly the `allowed` MCP tools (no others, ever)."""
    listed = {t.name: t for t in (await client.list_tools()).tools}
    missing = allowed - set(listed)
    if missing:
        raise RuntimeError(f"MCP server is missing expected tools: {sorted(missing)}")

    def make(name: str) -> AgentTool:
        t = listed[name]
        takes_guest = "guest_id" in t.input_schema.get("properties", {})

        async def run(args: dict, config: RunnableConfig) -> str:
            call_args = {k: v for k, v in args.items() if k not in INJECTED}  # anything the model sent is dropped
            if takes_guest:
                ctx = context_from(config)
                if ctx is None:
                    return json.dumps({"ok": False, "error": "No logged-in guest in this session."})
                call_args.update(guest_id=ctx.guest_id, room=ctx.room)
            return _render(await client.call_tool(name, call_args))

        return AgentTool(name=name, description=t.description or name,
                         parameters=_hide_injected(t.input_schema), run=run)

    return ToolRegistry({n: make(n) for n in sorted(allowed)})
