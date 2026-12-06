"""Sunrise Hostel MCP server (mock data).

Serves the four business tools. Run standalone over stdio:

    python -m hostel.mcp_server

State lives in memory for the life of the server process; the JSON files in
data/ are only read, never written.

Every rule here (status checks, kitchen hours, stock) is enforced in code, so
it holds no matter what the model asks for. Tools return {"ok": bool, ...}
instead of raising, so callers always get a clear, relayable reply.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_QTY_PER_ITEM = 5
MAX_SCHEDULE_DAYS = 2


class OrderLine(BaseModel):
    item_id: str = Field(description="Menu item id, e.g. 'M001'")
    quantity: int = Field(default=1, description="How many portions (1-5)")


def _now() -> datetime:
    """Current time; HOSTEL_NOW=2026-12-02T13:00 overrides it for demos/tests."""
    override = os.getenv("HOSTEL_NOW")
    return datetime.fromisoformat(override) if override else datetime.now()


def build_server(data_dir: Path | str = DEFAULT_DATA_DIR, now: Callable[[], datetime] = _now) -> MCPServer:
    data_dir = Path(data_dir)
    load = lambda name: json.loads((data_dir / name).read_text())  # noqa: E731
    guests = {g["id"]: g for g in copy.deepcopy(load("guests.json"))}
    menu = {m["id"]: m for m in copy.deepcopy(load("menu.json"))}
    meals = load("kitchen_hours.json")["meals"]
    orders: list[dict] = []

    server = MCPServer("sunrise-hostel")

    def open_meal(at: datetime | None = None) -> str | None:
        t = (at or now()).strftime("%H:%M")
        for meal, h in meals.items():
            if h["opens"] <= t < h["closes"]:
                return meal
        return None

    def authorize(guest_id: str, room: str) -> tuple[dict | None, dict | None]:
        """Returns (guest, None) or (None, error). The room must be the guest's own."""
        g = guests.get(guest_id)
        if not g:
            return None, {"ok": False, "error": f"No booking found for guest '{guest_id}'."}
        if room != g["room"]:
            return None, {"ok": False, "error": f"Access denied: room {room} is not your room. "
                                                "You can only view or order for your own room."}
        apply_due_checkout(g)
        return g, None

    def apply_due_checkout(g: dict) -> None:
        """A scheduled checkout takes effect once its time has passed."""
        due = g.get("scheduled_checkout")
        if due and g["status"] == "checked-in" and now() >= datetime.fromisoformat(due):
            g["status"] = "checked-out"
            g["checkout"] = due[:10]
            g.pop("scheduled_checkout")

    def view(g: dict) -> dict:
        v = {k: g[k] for k in ("id", "name", "room", "check_in", "checkout", "status")}
        if g.get("scheduled_checkout"):
            v["scheduled_checkout"] = g["scheduled_checkout"]
        return v

    # ---------------------------------------------------------------- booking
    @server.tool()
    def get_booking(guest_id: str, room: str) -> dict:
        """Return the guest's own booking: room, dates and status."""
        g, err = authorize(guest_id, room)
        if err:
            return err
        return {"ok": True, "now": now().strftime("%Y-%m-%dT%H:%M"), "booking": view(g)}

    @server.tool()
    def request_booking_action(
        guest_id: str, room: str, action: Literal["check_in", "checkout"], checkout_at: str | None = None,
    ) -> dict:
        """Check the guest in or out. Without checkout_at the change is immediate. For a LATER checkout pass
        checkout_at as a local ISO datetime 'YYYY-MM-DDTHH:MM' (e.g. '2026-12-07T07:00'); the guest then stays
        checked in until that time. checkout_at is only valid with action 'checkout'."""
        g, err = authorize(guest_id, room)
        if err:
            return err
        if checkout_at is not None:
            if action != "checkout":
                return {"ok": False, "error": "checkout_at can only be used with action 'checkout'."}
            try:
                when = datetime.fromisoformat(checkout_at)
            except ValueError:
                return {"ok": False, "error": f"Invalid checkout_at '{checkout_at}'. Use 'YYYY-MM-DDTHH:MM'."}
            if when <= now():
                return {"ok": False, "error": f"checkout_at must be in the future (now is {now():%Y-%m-%dT%H:%M})."}
            if g["status"] != "checked-in":
                return {"ok": False, "error": f"Cannot schedule checkout: booking status is '{g['status']}', not 'checked-in'."}
            g["scheduled_checkout"] = when.strftime("%Y-%m-%dT%H:%M")
            return {"ok": True, "message": f"Checkout scheduled for {g['scheduled_checkout']}.", "booking": view(g)}
        today = now().date().isoformat()
        if action == "check_in":
            if g["status"] != "booked":
                return {"ok": False, "error": f"Cannot check in: booking status is '{g['status']}', not 'booked'."}
            if g["check_in"] > today:
                return {"ok": False, "error": f"Cannot check in yet: arrival date is {g['check_in']} (today is {today})."}
            g["status"] = "checked-in"
        elif action == "checkout":
            if g["status"] != "checked-in":
                return {"ok": False, "error": f"Cannot check out: booking status is '{g['status']}', not 'checked-in'."}
            g["status"] = "checked-out"
            g.pop("scheduled_checkout", None)
        else:
            return {"ok": False, "error": f"Unknown action '{action}'. Use 'check_in' or 'checkout'."}
        return {"ok": True, "message": f"{action} completed.", "booking": view(g)}

    # ---------------------------------------------------------------- kitchen
    @server.tool()
    def get_menu() -> dict:
        """Return the menu with prices, allergens and stock, plus whether the kitchen is open now."""
        meal = open_meal()
        return {
            "ok": True,
            "now": now().strftime("%H:%M"),
            "today": now().strftime("%Y-%m-%d"),
            "tomorrow": (now() + timedelta(days=1)).strftime("%Y-%m-%d"),
            "kitchen_open_now": meal is not None,
            "current_meal": meal,
            "kitchen_hours": meals,
            "items": [{**m, "in_stock": m["stock"] > 0} for m in menu.values()],
        }

    @server.tool()
    def place_order(
        guest_id: str, room: str, items: list[OrderLine], deliver_at: str | None = None,
    ) -> dict:
        """Place a food order for the guest's room. Reduces stock. Without deliver_at the order is delivered as soon
        as possible and the kitchen must be open now. For a meal LATER (e.g. dinner tonight) pass deliver_at as a local
        ISO datetime 'YYYY-MM-DDTHH:MM'; it must be in the future and inside a kitchen meal window."""
        g, err = authorize(guest_id, room)
        if err:
            return err
        if g["status"] != "checked-in":
            return {"ok": False, "error": f"Cannot order: only checked-in guests can order (status is '{g['status']}')."}
        when: datetime | None = None
        if deliver_at is not None:
            try:
                when = datetime.fromisoformat(deliver_at)
            except ValueError:
                return {"ok": False, "error": f"Invalid deliver_at '{deliver_at}'. Use 'YYYY-MM-DDTHH:MM'."}
            if when <= now():
                return {"ok": False, "error": f"deliver_at must be in the future (now is {now():%Y-%m-%dT%H:%M}). "
                                              "Omit it for delivery as soon as possible."}
            if when.date() > now().date() + timedelta(days=MAX_SCHEDULE_DAYS):
                return {"ok": False, "error": f"Orders can be scheduled at most {MAX_SCHEDULE_DAYS} days ahead."}
            last = g.get("scheduled_checkout") or f"{g['checkout']}T23:59"
            if when > datetime.fromisoformat(last):
                return {"ok": False, "error": f"deliver_at is after the guest's checkout ({last.replace('T', ' ')})."}
            if open_meal(when) is None:
                return {"ok": False, "error": f"The kitchen is closed at {when:%H:%M}. Hours: {_hours_text(meals)}."}
        elif open_meal() is None:
            return {"ok": False, "error": f"The kitchen is closed now ({now().strftime('%H:%M')}). Hours: {_hours_text(meals)}."}
        if not items:
            return {"ok": False, "error": "The order has no items."}

        wanted: dict[str, int] = {}
        for line in items:
            if line.item_id not in menu:
                return {"ok": False, "error": f"Unknown menu item '{line.item_id}'."}
            if not 1 <= line.quantity <= MAX_QTY_PER_ITEM:
                return {"ok": False, "error": f"Quantity for {line.item_id} must be 1-{MAX_QTY_PER_ITEM}."}
            wanted[line.item_id] = wanted.get(line.item_id, 0) + line.quantity
        # Validate everything before touching stock: all-or-nothing.
        for item_id, qty in wanted.items():
            m = menu[item_id]
            if m["stock"] == 0:
                return {"ok": False, "error": f"'{m['name']}' is out of stock."}
            if qty > m["stock"]:
                return {"ok": False, "error": f"Only {m['stock']} of '{m['name']}' left; {qty} requested."}

        lines = []
        for item_id, qty in wanted.items():
            menu[item_id]["stock"] -= qty
            m = menu[item_id]
            lines.append({"item_id": item_id, "name": m["name"], "quantity": qty,
                          "line_total": round(m["price"] * qty, 2), "allergens": m["allergens"]})
        order = {"order_id": f"O{len(orders) + 1:03d}", "room": g["room"], "lines": lines,
                 "delivery": f"scheduled for {when:%H:%M}" if when else "as soon as possible",
                 "total": round(sum(l["line_total"] for l in lines), 2)}
        orders.append(order)
        return {"ok": True, "message": "Order placed.", "order": order}

    return server


def _hours_text(meals: dict) -> str:
    return ", ".join(f"{m} {h['opens']}-{h['closes']}" for m, h in meals.items())


if __name__ == "__main__":
    build_server().run("stdio")
