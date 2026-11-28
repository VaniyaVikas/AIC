from fastapi import APIRouter, Request
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health")
async def liveness() -> dict:
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness(request: Request) -> dict:
    checks: dict[str, str] = {}
    try:
        async with request.app.state.session_factory() as s:
            await s.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:
        checks["database"] = "error"
    health = await request.app.state.mcp.health()
    checks["mcp"] = ",".join(f"{k}:{v}" for k, v in health.items()) or "none"
    llm = request.app.state.llm
    llm = getattr(llm, "inner", llm)  # unwrap the usage-tracking wrapper
    name = type(llm).__name__
    checks["llm"] = {"UnconfiguredLLM": "unconfigured", "DemoLLM": "demo"}.get(name, "configured")
    return {"status": "ok" if checks["database"] == "ok" else "degraded", "checks": checks}
