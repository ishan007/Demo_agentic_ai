"""Who the guest is, as set by the app at login.

GuestContext is created once by the app (never from chat text or model output) and
travels in the run config. The orchestrator hands it to every specialist, and every
MCP tool call gets guest_id and room from it. The model never sees these fields.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig


@dataclass(frozen=True)
class GuestContext:
    guest_id: str
    room: str
    name: str = ""


def make_config(ctx: GuestContext, thread_id: str) -> RunnableConfig:
    return {"configurable": {"guest": ctx, "thread_id": thread_id}, "recursion_limit": 60}


def context_from(config: RunnableConfig) -> GuestContext | None:
    ctx = (config.get("configurable") or {}).get("guest")
    return ctx if isinstance(ctx, GuestContext) else None
