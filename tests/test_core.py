import pytest

from src.core.config import Settings
from src.core.constants import (
    AccessLevel,
    Permission,
    RiskLevel,
    TokenType,
    UserRole,
    WorkflowStatus,
)  # fmt: skip
from src.core.exceptions import AuthenticationError, RateLimitExceededError
from src.core.logging import redact
from src.core.policy import (
    Principal,
    can_access_resource,
    has_permission,
    require_permission,
    requires_approval,
)  # fmt: skip
from src.core.rate_limit import RateLimiter
from src.core.security import (
    create_token,
    decode_token,
    hash_password,
    validate_password_strength,
    verify_password,
)  # fmt: skip


def test_password_hash_roundtrip_and_uniqueness():
    h1, h2 = (
        hash_password("Secret12345", iterations=1000),
        hash_password("Secret12345", iterations=1000),
    )
    assert h1 != h2 and verify_password("Secret12345", h1)
    assert not verify_password("wrong", h1) and not verify_password("x", "garbage")
    assert "Secret12345" not in h1


def test_password_strength():
    assert validate_password_strength("Abcdef1234") == []
    assert len(validate_password_strength("short")) >= 3


def test_jwt_types_and_expiry():
    tok, jti, _ = create_token("u1", TokenType.ACCESS)
    assert decode_token(tok, TokenType.ACCESS)["jti"] == jti
    with pytest.raises(AuthenticationError):
        decode_token(tok, TokenType.REFRESH)
    with pytest.raises(AuthenticationError):
        decode_token(tok + "x", TokenType.ACCESS)


def test_production_requires_strong_secret():
    with pytest.raises(ValueError):
        Settings(app_env="production", secret_key="short")
    assert Settings(app_env="production", secret_key="x" * 40).is_production


def test_policy_roles():
    assert has_permission(UserRole.SUPER_ADMIN, Permission.SYSTEM_MANAGE)
    assert not has_permission(UserRole.EMPLOYEE, Permission.APPROVALS_DECIDE)
    assert has_permission(UserRole.DEPARTMENT_MANAGER, Permission.APPROVALS_DECIDE)
    assert not has_permission(UserRole.VIEWER, Permission.WORKFLOWS_EXECUTE)
    with pytest.raises(Exception, match="Missing permission"):
        require_permission(UserRole.VIEWER, Permission.USERS_WRITE)


def test_resource_scope():
    me = Principal("a", UserRole.EMPLOYEE, "d1")
    kw = {"owner_id": "b", "department_id": "d1"}
    assert not can_access_resource(me, access_level=AccessLevel.PRIVATE, **kw)
    assert can_access_resource(me, access_level=AccessLevel.DEPARTMENT, **kw)
    assert not can_access_resource(
        me, access_level=AccessLevel.DEPARTMENT, owner_id="b", department_id="d2"
    )
    assert can_access_resource(
        me, access_level=AccessLevel.ORGANIZATION, owner_id="b", department_id="d2"
    )
    assert can_access_resource(
        Principal("z", UserRole.ADMIN), access_level=AccessLevel.PRIVATE, **kw
    )


def test_risk_and_status():
    assert requires_approval(RiskLevel.HIGH) and not requires_approval(RiskLevel.MEDIUM)
    assert WorkflowStatus.FAILED.is_terminal and not WorkflowStatus.RUNNING.is_terminal


def test_rate_limiter():
    rl = RateLimiter(2, 60)
    rl.check("k")
    rl.check("k")
    with pytest.raises(RateLimitExceededError):
        rl.check("k")
    rl.check("other")


def test_redaction():
    out = redact({"password": "p", "nested": {"api_key": "k", "ok": 1}, "list": [{"token": "t"}]})
    assert out["password"] == "***REDACTED***" and out["nested"]["api_key"] == "***REDACTED***"
    assert out["nested"]["ok"] == 1 and out["list"][0]["token"] == "***REDACTED***"
