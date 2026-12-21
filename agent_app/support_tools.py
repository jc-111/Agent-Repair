"""Customer-support tools backed by the SQLite sandbox."""

from __future__ import annotations

from contextlib import closing

from . import sandbox_db as db
from .recovery import Tool, ToolError, ToolRegistry

ORDER_ID = {"type": "string", "pattern": "^ORD-[0-9]{4}$", "description": "Order ID, as shown on the receipt."}
CUSTOMER_ID = {"type": "string", "pattern": "^C-[0-9]{4}$", "description": "Customer ID from find_customer."}
CATEGORIES = ["shipping", "refund", "billing", "product_issue", "account"]
PRIORITIES = ["low", "normal", "high", "urgent"]
CANCEL_REASONS = ["customer_request", "duplicate_order", "payment_issue"]

SYSTEM_PROMPT = (
    "You are a customer support agent for an online store. Use the tools to look up customers and "
    "orders, open support tickets and cancel orders. Identify the customer by email before acting on "
    "their account, and only take write actions the customer asked for. If a tool call is rejected, "
    "read the feedback and send one corrected call. When you are done, reply to the customer with a "
    "short summary of what you found or did."
)


def build_registry(db_path) -> ToolRegistry:
    def one(sql, params):
        rows = db.query(db_path, sql, params)
        return rows[0] if rows else None

    def find_customer(args, _key):
        row = one("SELECT id, name, email, tier FROM customers WHERE lower(email) = lower(?)", (args["email"],))
        if not row:
            raise ToolError("customer_not_found", "No customer has this email address.")
        return {"customer": row}

    def get_order(args, _key):
        row = one("SELECT * FROM orders WHERE id = ?", (args["order_id"],))
        if not row:
            raise ToolError("order_not_found", f"No order {args['order_id']} exists.")
        return {"order": row}

    def list_orders(args, _key):
        if not one("SELECT id FROM customers WHERE id = ?", (args["customer_id"],)):
            raise ToolError("customer_not_found", f"No customer {args['customer_id']} exists.")
        sql, params = "SELECT * FROM orders WHERE customer_id = ?", [args["customer_id"]]
        if "status" in args:
            sql += " AND status = ?"
            params.append(args["status"])
        return {"orders": db.query(db_path, sql + " ORDER BY id", params)}

    def create_ticket(args, key):
        if not one("SELECT id FROM customers WHERE id = ?", (args["customer_id"],)):
            raise ToolError("customer_not_found", f"No customer {args['customer_id']} exists.")
        order_id = args.get("order_id")
        if order_id:
            order = one("SELECT customer_id FROM orders WHERE id = ?", (order_id,))
            if not order:
                raise ToolError("order_not_found", f"No order {order_id} exists.")
            if order["customer_id"] != args["customer_id"]:
                raise ToolError("order_customer_mismatch", f"Order {order_id} does not belong to this customer.")

        def write(conn):
            cur = conn.execute(
                "INSERT INTO tickets (customer_id, order_id, category, priority, subject, description, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (args["customer_id"], order_id, args["category"], args["priority"], args["subject"],
                 args["description"], db.now()))
            return {"ticket_id": f"T-{cur.lastrowid:04d}", "status": "open"}
        return db.idempotent_write(db_path, key, "create_ticket", write)

    def cancel_order(args, key):
        def write(conn):
            order = conn.execute("SELECT status FROM orders WHERE id = ?", (args["order_id"],)).fetchone()
            if not order:
                raise ToolError("order_not_found", f"No order {args['order_id']} exists.")
            if order["status"] != "processing":
                raise ToolError("not_cancellable",
                                f"Order {args['order_id']} is {order['status']}; only processing orders can be cancelled.")
            conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (args["order_id"],))
            conn.execute("INSERT INTO cancellations VALUES (?, ?, ?)", (args["order_id"], args["reason"], db.now()))
            return {"order_id": args["order_id"], "status": "cancelled"}
        return db.idempotent_write(db_path, key, "cancel_order", write)

    return ToolRegistry([
        Tool("find_customer", "Look up a customer by email address.",
             {"type": "object", "required": ["email"], "properties": {
                 "email": {"type": "string", "minLength": 3, "description": "Customer email address."}}},
             find_customer),
        Tool("get_order", "Get one order: status, items, total and owner.",
             {"type": "object", "required": ["order_id"], "properties": {"order_id": ORDER_ID}},
             get_order),
        Tool("list_orders", "List a customer's orders, optionally filtered by status.",
             {"type": "object", "required": ["customer_id"], "properties": {
                 "customer_id": CUSTOMER_ID,
                 "status": {"type": "string", "enum": ["processing", "shipped", "delivered", "cancelled"],
                            "description": "Only return orders with this status."}}},
             list_orders),
        Tool("create_ticket", "Open a support ticket for a customer. Creates a record; call it once per issue.",
             {"type": "object", "required": ["customer_id", "category", "priority", "subject", "description"],
              "properties": {
                  "customer_id": CUSTOMER_ID,
                  "order_id": {**ORDER_ID, "description": "Related order, if any."},
                  "category": {"type": "string", "enum": CATEGORIES, "description": "Ticket category."},
                  "priority": {"type": "string", "enum": PRIORITIES, "description": "How urgent the issue is."},
                  "subject": {"type": "string", "minLength": 3, "maxLength": 120, "description": "One-line summary."},
                  "description": {"type": "string", "minLength": 1, "description": "What the customer reported."}}},
             create_ticket, writes=True, max_per_run=1),
        Tool("cancel_order", "Cancel an order that has not shipped yet.",
             {"type": "object", "required": ["order_id", "reason"], "properties": {
                 "order_id": ORDER_ID,
                 "reason": {"type": "string", "enum": CANCEL_REASONS, "description": "Why the order is cancelled."}}},
             cancel_order, writes=True, max_per_run=1),
    ])


def table_counts(db_path) -> dict:
    with closing(db.connect(db_path)) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("tickets", "cancellations", "idempotency")}
