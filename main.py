"""Sunrise Hostel assistant (CLI).   Usage:  python main.py --guest G002

The guest is "logged in" via --guest; they never type an id or room number.
The MCP server is launched as a subprocess over stdio.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command
from mcp import Client

from hostel.agent_loop import fresh_input, text_of
from hostel.agents import build_system
from hostel.context import GuestContext, make_config
from hostel.mcp_client import stdio_server

DATA = Path(__file__).parent / "data"


def make_model() -> ChatGoogleGenerativeAI:
    load_dotenv()
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("api_key"))



def describe(payload: dict) -> str:
    """Readable text for the approval prompt (display only; the decision is enforced in code)."""
    tool, args = payload["tool"], payload["args"]
    if tool == "request_booking_action":
        if args.get("action") == "checkout":
            when = args.get("checkout_at")
            return f"CHECKOUT scheduled for {when.replace('T', ' ')}" if when else "CHECKOUT immediately (NOW)"
        return f"{args.get('action', '?').replace('_', '-').upper()} for your booking"
    if tool == "place_order":
        menu = {m["id"]: m for m in json.loads((DATA / "menu.json").read_text())}
        lines = [f"  {l.get('quantity', 1)} x {menu.get(l.get('item_id'), {}).get('name', l.get('item_id'))}"
                 f" (${menu.get(l.get('item_id'), {}).get('price', '?')} each)" for l in args.get("items", [])]
        return "ORDER to your room:\n" + "\n".join(lines)
    return f"{tool} {args}"


def ask_approval(payload: dict) -> dict:
    print(f"\n  [approval needed - {payload['agent']} agent]\n  {describe(payload)}")
    while True:
        answer = input("  approve? (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return {"approved": True}
        if answer in ("n", "no"):
            return {"approved": False}


async def chat(guest_id: str) -> None:
    guests = {g["id"]: g for g in json.loads((DATA / "guests.json").read_text())}
    if guest_id not in guests:
        raise SystemExit(f"Unknown guest '{guest_id}'. Known: {', '.join(guests)}")
    g = guests[guest_id]
    name = g["name"]
    ctx = GuestContext(guest_id=guest_id, room=g["room"], name=name)  # set by the app at login

    async with Client(stdio_server()) as client:
        graph = await build_system(make_model(), client, name)
        config = make_config(ctx, str(uuid.uuid4()))
        print(f"Sunrise Hostel assistant - logged in as {name}. Type 'quit' to leave.\n")
        while True:
            try:
                text = input("you> ").strip()
            except EOFError:
                break
            if text.lower() in ("quit", "exit"):
                break
            if not text:
                continue
            payload: object = fresh_input([HumanMessage(content=text)])
            while True:  # loops once per approval pause
                result = await graph.ainvoke(payload, config)
                print(f"[trace] model_calls={result['model_calls']} tool_counts={result['tool_counts']}")
                if "__interrupt__" not in result:
                    break
                payload = Command(resume=ask_approval(result["__interrupt__"][0].value))
            print(f"\nassistant> {text_of(result['messages'][-1])}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--guest", required=True, help="logged-in guest id, e.g. G002")
    asyncio.run(chat(ap.parse_args().guest))
