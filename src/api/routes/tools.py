from fastapi import APIRouter, Depends, Request

from src.api.deps import require
from src.api.schemas import ToolExecuteIn
from src.core.constants import Permission
from src.core.exceptions import ApprovalRequiredError
from src.core.policy import Principal

router = APIRouter(prefix="/api", tags=["tools"])


@router.get("/tools")
async def list_tools(request: Request, p: Principal = Depends(require(Permission.TOOLS_READ))):
    return [{"name": t.name, "description": t.description, "risk": t.risk.value, "source": t.source,
             "permission": t.permission.value, "requires_approval": t.risk.rank >= 2}
            for t in request.app.state.tools.list(p)]  # fmt: skip


@router.post("/tools/{name}/execute")
async def execute_tool(name: str, body: ToolExecuteIn, request: Request,
                       p: Principal = Depends(require(Permission.TOOLS_EXECUTE))):  # fmt: skip
    """Direct execution is limited to tools that do NOT need human approval; the rest must go through a workflow."""
    try:
        res = await request.app.state.tools.execute(name, body.arguments, p)
    except ApprovalRequiredError as exc:
        raise ApprovalRequiredError(
            exc.message + ". Use a workflow so it can be approved."
        ) from exc
    return {
        "tool": res.tool,
        "ok": res.ok,
        "output": res.output,
        "error": res.error,
        "status": res.status.value,
    }


@router.get("/mcp/servers")
async def mcp_servers(request: Request, _p: Principal = Depends(require(Permission.MCP_READ))):
    mcp = request.app.state.mcp
    health = await mcp.health()
    out = []
    for name, status in health.items():
        tools = list(mcp.discovered(name)) if status == "connected" else []
        out.append({"name": name, "status": status, "tools": tools})
    return out
