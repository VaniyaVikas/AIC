"""Built-in local tools (safe, validated)."""

from __future__ import annotations

import ast
import json
import operator
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, EmailStr, Field

from src.core.config import get_settings
from src.core.constants import Permission, RiskLevel
from src.core.exceptions import ToolExecutionError
from src.core.policy import Principal
from src.services.mailer import send_email
from src.tools.base import ToolRegistry, ToolSpec

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic only (no names, calls, attributes)."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolExecutionError("Exponent too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ToolExecutionError("Unsupported expression")

    try:
        return ev(ast.parse(expression, mode="eval").body)
    except ZeroDivisionError as exc:
        raise ToolExecutionError("Division by zero") from exc
    except SyntaxError as exc:
        raise ToolExecutionError("Invalid expression") from exc


class CalcArgs(BaseModel):
    expression: str = Field(min_length=1, max_length=200)


class EmptyArgs(BaseModel):
    pass


class SendEmailArgs(BaseModel):
    to: EmailStr
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=5000)


class CreateTicketArgs(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    category: str = Field(default="general", max_length=50)
    description: str = Field(default="", max_length=2000)


async def _calc(args: CalcArgs, _p: Principal) -> str:
    return str(safe_eval(args.expression))


async def _now(_a: EmptyArgs, _p: Principal) -> str:
    return datetime.now(UTC).isoformat()


async def _send_email(args: SendEmailArgs, p: Principal) -> str:
    """Delivers via SMTP when configured, else local outbox. Gated by human approval (HIGH risk)."""
    return await send_email(
        get_settings(), str(args.to), args.subject, args.body, sent_by=p.user_id
    )


async def _create_ticket(args: CreateTicketArgs, p: Principal) -> str:
    tickets = Path(get_settings().workspace_dir) / "tickets"
    tickets.mkdir(parents=True, exist_ok=True)
    ticket_id = "T-" + uuid.uuid4().hex[:8].upper()
    (tickets / f"{ticket_id}.json").write_text(
        json.dumps({**args.model_dump(), "id": ticket_id, "created_by": p.user_id}),
        encoding="utf-8",
    )
    return f"Ticket {ticket_id} created"


def register_builtin_tools(registry: ToolRegistry) -> None:
    registry.register(ToolSpec("calculator", "Evaluate an arithmetic expression", CalcArgs, _calc))
    registry.register(ToolSpec("current_time", "Get current UTC time", EmptyArgs, _now))
    registry.register(
        ToolSpec(
            "create_ticket", "Create a support ticket", CreateTicketArgs, _create_ticket,
            risk=RiskLevel.MEDIUM,
        )
    )  # fmt: skip
    registry.register(
        ToolSpec(
            "send_email", "Send an external email (needs human approval)", SendEmailArgs,
            _send_email, permission=Permission.TOOLS_EXECUTE, risk=RiskLevel.HIGH,
        )
    )  # fmt: skip
