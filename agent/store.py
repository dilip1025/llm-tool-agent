"""SQLite-backed business system the agent operates on: orders, shipments, refunds, tickets.

In production this would be calls to real order-management / helpdesk APIs; the
tool layer only sees this class, so swapping it for HTTP clients is local.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import date, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, customer TEXT, email TEXT, items TEXT, total REAL,
    status TEXT, ordered_on TEXT, delivered_on TEXT, carrier TEXT, eta TEXT
);
CREATE TABLE IF NOT EXISTS shipment_events (order_id TEXT, at TEXT, location TEXT, event TEXT);
CREATE TABLE IF NOT EXISTS refunds (refund_id TEXT PRIMARY KEY, order_id TEXT, amount REAL, reason TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, order_id TEXT, summary TEXT, priority TEXT, status TEXT
);
"""


class SupportStore:
    def __init__(self, path: str = ":memory:", today: date | None = None) -> None:
        self.today = today or date.today()
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    # ------------------------------------------------------------------ seed
    def seed_demo_data(self) -> None:
        d = lambda days: (self.today + timedelta(days=days)).isoformat()  # noqa: E731
        orders = [
            ("A1001", "Priya", "priya@example.com", ["Wireless earbuds"], 2499, "delivered", d(-9), d(-5), "BlueDart", None),
            ("A1002", "Rahul", "rahul@example.com", ["Smartwatch"], 15999, "shipped", d(-2), None, "Delhivery", d(2)),
            ("A1003", "Anita", "anita@example.com", ["Phone case"], 899, "delivered", d(-50), d(-45), "Ekart", None),
            ("A1004", "Vikram", "vikram@example.com", ["USB-C cable", "Charger"], 1648, "processing", d(0), None, None, d(5)),
            ("A1005", "Meera", "meera@example.com", ["Laptop"], 74999, "delivered", d(-6), d(-3), "BlueDart", None),
        ]
        events = [
            ("A1001", d(-8), "Mumbai hub", "Shipped"),
            ("A1001", d(-5), "Pune", "Delivered"),
            ("A1002", d(-1), "Gurugram hub", "Shipped"),
            ("A1002", d(0), "Bengaluru sort centre", "In transit"),
            ("A1003", d(-45), "Chennai", "Delivered"),
            ("A1005", d(-3), "Hyderabad", "Delivered"),
        ]
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(o[0], o[1], o[2], json.dumps(o[3]), *o[4:]) for o in orders],
            )
            self._db.executemany("INSERT INTO shipment_events VALUES (?,?,?,?)", events)

    # --------------------------------------------------------------- queries
    def get_order(self, order_id: str) -> dict | None:
        row = self._db.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone()
        if not row:
            return None
        order = dict(row)
        order["items"] = json.loads(order["items"])
        return order

    def shipment_events(self, order_id: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT at, location, event FROM shipment_events WHERE order_id = ? ORDER BY at", (order_id.upper(),)
        ).fetchall()
        return [dict(r) for r in rows]

    def refunds_for(self, order_id: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM refunds WHERE order_id = ?", (order_id.upper(),)).fetchall()
        return [dict(r) for r in rows]

    def create_refund(self, order_id: str, amount: float, reason: str, status: str) -> dict:
        refund = {"refund_id": "R-" + uuid.uuid4().hex[:8].upper(), "order_id": order_id.upper(),
                  "amount": round(amount, 2), "reason": reason, "status": status}
        with self._lock, self._db:
            self._db.execute("INSERT INTO refunds VALUES (:refund_id,:order_id,:amount,:reason,:status)", refund)
        return refund

    def create_ticket(self, summary: str, priority: str, order_id: str | None = None) -> dict:
        ticket = {"ticket_id": "T-" + uuid.uuid4().hex[:8].upper(), "order_id": order_id.upper() if order_id else None,
                  "summary": summary, "priority": priority, "status": "open"}
        with self._lock, self._db:
            self._db.execute("INSERT INTO tickets VALUES (:ticket_id,:order_id,:summary,:priority,:status)", ticket)
        return ticket

    def tickets(self) -> list[dict]:
        return [dict(r) for r in self._db.execute("SELECT * FROM tickets").fetchall()]
