"""Wires the orchestrator and the Booking / Kitchen specialists together."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from mcp import Client

from .agent_loop import AgentTool, Limits, ToolRegistry, build_agent, fresh_input, text_of
from .context import context_from
from .mcp_client import load_tools

CONFIG_PATH = Path(__file__).with_name("config.json")

# Allow-lists live in code, not config or prompts: a specialist is only ever given these tools.
ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "booking": frozenset({"get_booking", "request_booking_action"}),
    "kitchen": frozenset({"get_menu", "place_order"}),
}

BOOKING_PROMPT = """You are the Booking specialist for Sunrise Hostel (fictional). You receive ONE complete instruction \
from the orchestrator; you cannot see the chat and cannot ask the guest anything. The guest is already identified, \
so never ask for ids or room numbers; the app supplies them and you cannot change them.
- To show booking details, call get_booking.
- For check-in or checkout, call get_booking first, then request_booking_action. The guest is asked to approve it \
automatically; do not ask for approval yourself.
- Checkout "now"/"immediately" (or with no time given): call request_booking_action with action=checkout only. \
Checkout at a LATER date or time (e.g. "tomorrow at 7 am"): resolve it against the "now" returned by get_booking and \
pass checkout_at='YYYY-MM-DDTHH:MM'. Never do an immediate checkout when a later time was requested; if the time is \
ambiguous, reply starting with "NEEDS_INFO:".
- If the instruction does not clearly say check-in or checkout, do not call request_booking_action. Reply starting \
with "NEEDS_INFO:" and say what is missing.
- Only state that an action happened if request_booking_action returned ok=true. If the tool returns an error or a \
REJECTED message, report that plainly and do not retry.
Reply briefly and factually."""

KITCHEN_PROMPT = """You are the Kitchen specialist for Sunrise Hostel (fictional). You receive ONE complete instruction \
from the orchestrator; you cannot see the chat and cannot ask the guest anything. The guest is already identified, \
so never ask for ids or room numbers; orders go to the guest's own room automatically.
- For the menu, stock, prices, allergens or whether the kitchen is open, call get_menu.
- To order, call get_menu first, map the requested dishes to item ids, then call place_order with item_id and \
quantity. The guest is asked to approve it automatically; do not ask for approval yourself.
- Delivery timing follows the meal. If get_menu shows the kitchen open now (kitchen_open_now=true) and the guest wants \
that meal now, call place_order WITHOUT deliver_at (delivered as soon as possible). If the guest wants a meal later \
(e.g. "dinner at 7 pm", "breakfast tomorrow at 7"), call place_order with deliver_at='YYYY-MM-DDTHH:MM' using the \
"today"/"tomorrow" dates from get_menu; the time must be inside a meal window in kitchen_hours, otherwise do NOT call \
place_order and reply with the windows; if only a meal name is given ("dinner"), use that meal's opening time from \
kitchen_hours. Report the order's "delivery" field. Only the guest's stated time is used; never promise an exact \
arrival time beyond that.
- If the instruction does not say what to order (or the dish is not on the menu), do not call place_order. Reply \
starting with "NEEDS_INFO:" and say what is missing.
- The menu returned by get_menu is the ONLY source of dishes. Never name, offer or invent a dish, drink, size, \
topping or option that is not in it. Items are fixed: customisations (toppings, sugar, milk, size, hot/cold) cannot \
be recorded, so say they are not supported rather than agreeing to them. If a requested dish is not on the menu, say \
so plainly and list in-stock menu items by their exact names (and ids) as the only alternatives; do not guess the \
closest match yourself and never order a substitute the guest did not choose.
- Always call get_menu in THIS request; never rely on earlier answers. Call an item unavailable ONLY if get_menu \
shows in_stock=false for it or place_order returned an error saying so, and then quote that evidence (stock number or \
error text). If an item is in stock and the guest asked for it, call place_order; do not refuse or re-offer it.
- If the kitchen is closed or an item is out of stock, do not place the order; say so and suggest in-stock \
alternatives. Mention allergens when asked, and flag peanuts if an ordered item contains them.
- Only state that an order was placed if place_order returned ok=true. If the tool returns an error or a REJECTED \
message, report that plainly and do not retry.
Reply briefly and factually."""

ORCHESTRATOR_PROMPT = """You are the front-desk assistant for Sunrise Hostel (a fictional hostel; all data is mock). \
You are talking to {guest_name}, who is already logged in. Never ask for their id or room number. They can only see and order for their own room; \
if they ask about another room or guest, say you can't help with that.
You have no business tools of your own. You help only through two specialists:
- ask_booking_agent: the guest's booking (room, dates, status), check-in, checkout.
- ask_kitchen_agent: the menu, stock, allergens, whether the kitchen is open, and food orders.
Rules:
- Write each `request` as a complete, self-contained instruction. The specialists cannot see this chat, so resolve \
references from earlier turns (e.g. "the same again" -> name the actual dish and quantity).
- If a request needs both areas, call BOTH specialists (one after the other, in separate steps) and only then write \
one combined reply. Do not answer after the first specialist. Example: "I check out at 7 am tomorrow, can I get \
breakfast ready?" involves the booking (verify the guest's checkout time with ask_booking_agent, read-only; do NOT \
schedule or change the checkout, the guest only mentioned it) AND the kitchen (can breakfast be ready before then: \
ask_kitchen_agent about the menu and whether the kitchen is open early). Call both before replying, and do not place \
an order until the guest picks a dish.
- For any food or drink request, FIRST call ask_kitchen_agent with the guest's request as they said it, before asking \
the guest any question. Do not ask about toppings, sizes, styles, allergies or customisations up front: the menu is \
fixed and has no customisations.
- Offer only dishes the kitchen specialist actually named. Never invent menu items, options or substitutes. When you \
list options, use the kitchen's exact names and number them; keep that list in mind so "option 1" resolves to the \
named dish. If an item is not on the menu, say so and show the kitchen's alternatives; place no order until the \
guest picks a named dish and quantity, then pass the dish name and quantity in the request.
- If something needed is missing or unclear (what to order, check-in or checkout), ask the guest. Do not guess.
- Keep any date or time the guest gives for a checkout (e.g. "tomorrow at 7 am") word for word in the request to the \
booking specialist; never drop it. Checkout is scheduled for that time, not done now. If the guest gives no time, \
say the checkout would happen immediately and confirm that is what they want.
- Politely decline anything unrelated to their booking or kitchen orders.
- Approval is handled automatically by the app before an action runs. Never ask the guest to approve anything or \
mention an app. Report only what a specialist confirms; once a specialist confirms an order or action, treat it as done. \
If a specialist reports an error, a closed kitchen, out of stock, a rejection, or a limit message, relay it plainly. \
Never say an action happened unless the specialist confirmed it.
- Delivery timing follows the meal. If the guest orders a meal that is being served now (e.g. lunch during lunch hours), \
it is delivered as soon as possible: say so and do not ask for a time. If they want a meal later (e.g. "dinner at 7"), \
include that time word for word in the kitchen request; if they name only a later meal, ask nothing and pass the meal \
name so it is scheduled at its opening time. A guest asking for a time ("in 30 mins") after ordering ASAP cannot be \
given a guaranteed ETA: say the order is being prepared as soon as possible. Do not offer follow-ups or priority \
flags you have no tool for.
Keep replies short and friendly."""


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text())


def _limits(cfg: dict, who: str) -> Limits:
    a = cfg["agents"][who]
    return Limits(max_model_calls=a["max_model_calls"], tool_limits=a["tool_limits"])


def _delegate_tool(name: str, description: str, specialist: Any) -> AgentTool:
    async def run(args: dict, config: RunnableConfig) -> str:
        request = (args.get("request") or "").strip()
        if not request:
            return "Error: 'request' is empty."
        ctx = context_from(config)
        if ctx is None:
            return "Error: no logged-in guest in this session."
        # Specialist sees only this instruction (no chat history) and starts with fresh counters.
        # It gets the app's GuestContext, handed over explicitly, never anything from the model.
        # Passing the config also lets a specialist's interrupt pause the orchestrator's graph.
        child = {**config, "configurable": {**(config.get("configurable") or {}), "guest": ctx}}
        result = await specialist.ainvoke(fresh_input([HumanMessage(content=request)]), child)
        print(f"  [trace] {name} specialist: model_calls={result['model_calls']} tool_counts={result['tool_counts']}")
        return text_of(result["messages"][-1])

    return AgentTool(
        name=name, description=description, run=run,
        parameters={"type": "object", "required": ["request"], "properties": {
            "request": {"type": "string", "description": "A complete, self-contained instruction for the specialist."}}},
    )


async def build_specialist(role: str, model: Any, client: Client, cfg: dict, checkpointer: Any = None):
    registry = await load_tools(client, ALLOWED_TOOLS[role])  # only this role's tools
    prompt = {"booking": BOOKING_PROMPT, "kitchen": KITCHEN_PROMPT}[role]
    graph = build_agent(
        name=role, model=model, system_prompt=prompt, registry=registry, limits=_limits(cfg, role),
        approval_required=frozenset(cfg["approval_required"]) & registry.names, checkpointer=checkpointer,
    )
    return graph, registry


async def build_system(model: Any, client: Client, guest_name: str, cfg: dict | None = None, checkpointer: Any = None):
    """Returns the orchestrator graph (the only thing the guest talks to)."""
    cfg = cfg or load_config()
    # Only the orchestrator gets a checkpointer; specialists inherit it when called as tools,
    # which is what lets one thread pause and resume across the nesting.
    booking, _ = await build_specialist("booking", model, client, cfg)
    kitchen, _ = await build_specialist("kitchen", model, client, cfg)
    registry = ToolRegistry({
        "ask_booking_agent": _delegate_tool(
            "ask_booking_agent", "Ask the Booking specialist about the guest's booking, or to check in / check out.", booking),
        "ask_kitchen_agent": _delegate_tool(
            "ask_kitchen_agent", "Ask the Kitchen specialist about the menu, stock, opening hours, or to place an order.", kitchen),
    })
    return build_agent(
        name="orchestrator", model=model, system_prompt=ORCHESTRATOR_PROMPT.format(guest_name=guest_name),
        registry=registry, limits=_limits(cfg, "orchestrator"),
        checkpointer=checkpointer or InMemorySaver(),
    )
