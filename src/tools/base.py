"""Tool abstraction: typed args, permission, risk level, approval gating, normalized results."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from src.core.constants import Permission, RiskLevel, ToolExecutionStatus
from src.core.exceptions import (
    ApprovalRequiredError,
    PermissionDeniedError,
    ResourceNotFoundError,
    ToolExecutionError,
)
from src.core.logging import get_logger, redact
from src.core.policy import Principal, has_permission, requires_approval

log = get_logger(__name__)
ToolHandler = Callable[[BaseModel, Principal], Awaitable[Any]]


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    permission: Permission = Permission.TOOLS_EXECUTE
    risk: RiskLevel = RiskLevel.LOW
    source: str = "local"  # "local" or "mcp:<server>"


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    status: ToolExecutionStatus = ToolExecutionStatus.SUCCEEDED
    duration_ms: int = 0

    def as_text(self, limit: int = 4000) -> str:
        text = str(self.output) if self.ok else f"ERROR: {self.error}"
        return text[:limit]


Recorder = Callable[[str, dict[str, Any], ToolResult, Principal], Awaitable[None]]


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)
    recorder: Recorder | None = None

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def unregister_source(self, source: str) -> None:
        self._tools = {n: t for n, t in self._tools.items() if t.source != source}

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ResourceNotFoundError(f"Unknown tool: {name}")
        return self._tools[name]

    def list(self, principal: Principal | None = None) -> list[ToolSpec]:
        tools = list(self._tools.values())
        if principal is None:
            return tools
        return [t for t in tools if has_permission(principal.role, t.permission)]

    async def execute(
        self, name: str, arguments: dict[str, Any], principal: Principal, *,
        approved: bool = False, allowed_tools: set[str] | None = None,
    ) -> ToolResult:  # fmt: skip
        """Run a tool after: allowlist -> permission -> arg validation -> approval gate."""
        spec = self.get(name)
        start = time.perf_counter()
        try:
            if allowed_tools is not None and name not in allowed_tools:
                raise PermissionDeniedError(f"Tool '{name}' is not allowed for this agent")
            if not has_permission(principal.role, spec.permission):
                raise PermissionDeniedError(f"Missing permission: {spec.permission.value}")
            try:
                args = spec.args_model.model_validate(arguments)
            except ValidationError as exc:
                raise ToolExecutionError(f"Invalid arguments: {exc.errors()[0]['msg']}") from exc
            if requires_approval(spec.risk) and not approved:
                raise ApprovalRequiredError(
                    f"Tool '{name}' is {spec.risk.value} risk and requires human approval",
                    details={"tool": name, "arguments": arguments, "risk": spec.risk.value},
                )
            output = await spec.handler(args, principal)
            result = ToolResult(name, True, output=output)
        except ApprovalRequiredError:
            raise
        except PermissionDeniedError as exc:
            result = ToolResult(name, False, error=exc.message, status=ToolExecutionStatus.DENIED)
        except ToolExecutionError as exc:
            result = ToolResult(name, False, error=exc.message, status=ToolExecutionStatus.FAILED)
        except Exception as exc:  # tool bugs must never crash a workflow
            log.error("tool_crashed", tool=name, error=type(exc).__name__)
            result = ToolResult(name, False, error="Tool failed", status=ToolExecutionStatus.FAILED)
        result.duration_ms = int((time.perf_counter() - start) * 1000)
        if self.recorder:
            await self.recorder(name, redact(arguments), result, principal)
        return result
