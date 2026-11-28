import pytest

from src.core.constants import TokenType
from src.core.exceptions import AuthenticationError, ConflictError, ValidationFailedError
from src.core.security import decode_token
from src.services.auth import AuthService

PW = "Str0ngPassword1"


async def test_register_login_and_token(session, settings):
    svc = AuthService(session, settings)
    user = await svc.register("A@Example.com", PW, "Alice")
    assert user.email == "a@example.com" and PW not in user.password_hash
    pair = await svc.login("a@example.com", PW)
    assert decode_token(pair.access_token, TokenType.ACCESS)["sub"] == user.id
    assert (await svc.authenticate_access(pair.access_token)).id == user.id
    with pytest.raises(AuthenticationError):  # refresh token cannot be used as access token
        await svc.authenticate_access(pair.refresh_token)


async def test_duplicate_and_weak_password(session, settings):
    svc = AuthService(session, settings)
    await svc.register("a@example.com", PW, "A")
    with pytest.raises(ConflictError):
        await svc.register("A@example.com", PW, "A2")
    with pytest.raises(ValidationFailedError):
        await svc.register("b@example.com", "weak", "B")


async def test_lockout_after_failures(session, settings):
    svc = AuthService(session, settings)
    await svc.register("a@example.com", PW, "A")
    for _ in range(settings.max_failed_logins):
        with pytest.raises(AuthenticationError):
            await svc.login("a@example.com", "wrong-password")
    with pytest.raises(AuthenticationError, match="locked"):
        await svc.login("a@example.com", PW)  # correct password still refused while locked


async def test_unknown_user_same_error(session, settings):
    with pytest.raises(AuthenticationError, match="Invalid credentials"):
        await AuthService(session, settings).login("ghost@example.com", PW)


async def test_refresh_rotation_and_logout(session, settings):
    svc = AuthService(session, settings)
    await svc.register("a@example.com", PW, "A")
    pair = await svc.login("a@example.com", PW)
    pair2 = await svc.refresh(pair.refresh_token)
    with pytest.raises(AuthenticationError):  # old refresh token is single-use
        await svc.refresh(pair.refresh_token)
    await svc.logout(pair2.refresh_token)
    with pytest.raises(AuthenticationError):
        await svc.refresh(pair2.refresh_token)
