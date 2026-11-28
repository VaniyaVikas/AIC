import sqlite3
import sys

import pytest

from src.core.constants import ToolExecutionStatus
from src.core.exceptions import ApprovalRequiredError, ResourceNotFoundError
from src.mcp.client import MCPClientManager, default_server_configs
from src.mcp.servers.database_server import SQLRejectedError, run_query, validate_read_only_sql
from src.mcp.servers.files_server import WorkspaceError, build_server, resolve_in_workspace
from src.tools.base import ToolRegistry
from src.tools.builtin import register_builtin_tools, safe_eval


@pytest.fixture
def registry():
    r = ToolRegistry()
    register_builtin_tools(r)
    return r


def test_safe_eval():
    assert safe_eval("2 + 3 * 4") == 14
    for bad in ["__import__('os').system('x')", "open('f')", "2**9999", "1/0", "a+1"]:
        with pytest.raises(Exception):  # noqa: B017
            safe_eval(bad)


async def test_tool_permission_and_validation(registry, employee, viewer):
    ok = await registry.execute("calculator", {"expression": "6*7"}, employee)
    assert ok.ok and ok.output == "42"
    denied = await registry.execute("calculator", {"expression": "1+1"}, viewer)
    assert denied.status is ToolExecutionStatus.DENIED
    bad = await registry.execute("calculator", {}, employee)
    assert not bad.ok and "Invalid arguments" in bad.error
    with pytest.raises(ResourceNotFoundError):
        await registry.execute("nope", {}, employee)


async def test_agent_allowlist_enforced(registry, employee):
    r = await registry.execute(
        "calculator", {"expression": "1+1"}, employee, allowed_tools={"current_time"}
    )
    assert r.status is ToolExecutionStatus.DENIED


async def test_high_risk_tool_requires_approval(registry, employee, tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    from src.core.config import get_settings

    get_settings.cache_clear()
    args = {"to": "a@example.com", "subject": "Hi", "body": "Hello"}
    with pytest.raises(ApprovalRequiredError):
        await registry.execute("send_email", args, employee)
    res = await registry.execute("send_email", args, employee, approved=True)
    assert res.ok and "outbox" in res.output
    get_settings.cache_clear()


async def test_recorder_called_with_redacted_args(registry, employee):
    seen = []

    async def rec(name, args, result, principal):
        seen.append((name, args, result.ok))

    registry.recorder = rec
    await registry.execute("calculator", {"expression": "1+1"}, employee)
    assert seen == [("calculator", {"expression": "1+1"}, True)]


def test_workspace_path_security(tmp_path):
    (tmp_path / "ok.txt").write_text("hi")
    assert resolve_in_workspace(tmp_path, "ok.txt").name == "ok.txt"
    for bad in ["../etc/passwd", "/etc/passwd", "a/../../x", "", "x\x00y"]:
        with pytest.raises(WorkspaceError):
            resolve_in_workspace(tmp_path, bad)
    (tmp_path / "link").symlink_to("/etc")
    with pytest.raises(WorkspaceError):
        resolve_in_workspace(tmp_path, "link/passwd")


async def test_files_server_tools_in_process(tmp_path):
    server = build_server(tmp_path)
    await server.call_tool("write_file", {"path": "a/b.txt", "content": "hello"})
    res = await server.call_tool("read_file", {"path": "a/b.txt"})
    assert "hello" in str(res)
    with pytest.raises(Exception):  # noqa: B017
        await server.call_tool("read_file", {"path": "../../etc/passwd"})


def test_sql_validation_blocks_writes(tmp_path):
    for bad in [
        "DELETE FROM t",
        "SELECT 1; DROP TABLE t",
        "UPDATE t SET a=1",
        "PRAGMA x",
        "SELECT 1 -- c",
        "ATTACH 'x' AS y",
        "",
        "WITH x AS (SELECT 1) DELETE FROM t",
    ]:
        with pytest.raises(SQLRejectedError):
            validate_read_only_sql(bad)
    db = tmp_path / "t.db"
    c = sqlite3.connect(db)
    c.execute("create table t(a int)")
    c.execute("insert into t values (1),(2)")
    c.commit()
    c.close()
    assert run_query(db, "SELECT a FROM t ORDER BY a") == [{"a": 1}, {"a": 2}]


async def test_mcp_end_to_end_over_stdio(tmp_path, registry, employee):
    db = tmp_path / "x.db"
    c = sqlite3.connect(db)
    c.execute("create table t(a int)")
    c.execute("insert into t values (7)")
    c.commit()
    c.close()
    mgr = MCPClientManager()
    for cfg in default_server_configs(str(tmp_path / "ws"), str(db)):
        mgr.add_config(cfg)
    try:
        await mgr.connect_all()
        health = await mgr.health()
        assert set(health.values()) == {"connected"}, health
        assert set(mgr.discovered("files")) == {"list_files", "read_file", "write_file"}
        mgr.register_into(registry)
        r = await registry.execute("utility.calculate", {"expression": "2+2"}, employee)
        assert r.ok and "4" in r.output
        r = await registry.execute("database.query", {"sql": "SELECT a FROM t"}, employee)
        assert r.ok and "7" in r.output
        r = await registry.execute("database.query", {"sql": "DROP TABLE t"}, employee)
        assert not r.ok
        r = await registry.execute("files.read_file", {"path": "../../etc/passwd"}, employee)
        assert not r.ok
        with pytest.raises(ResourceNotFoundError):
            await mgr.call_tool("files", "delete_everything", {})
    finally:
        await mgr.close()
    assert sys.version_info >= (3, 11)
