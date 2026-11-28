"""FastAPI dependencies: DB session, authenticated principal, permission checks."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.constants import Permission, UserRole
from src.core.exceptions import AuthenticationError
from src.core.policy import Principal, require_permission
from src.database.models import User
from src.services.auth import AuthService

bearer = HTTPBearer(auto_error=False)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_current_user(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    session: AsyncSession = Depends(get_session),
) -> User:
    if creds is None:
        raise AuthenticationError("Not authenticated")
    return await AuthService(session, request.app.state.settings).authenticate_access(
        creds.credentials
    )


def principal_of(user: User) -> Principal:
    return Principal(user.id, UserRole(user.role), user.department_id)


async def get_principal(user: User = Depends(get_current_user)) -> Principal:
    return principal_of(user)


def require(permission: Permission) -> Callable[..., Principal]:
    async def dep(p: Principal = Depends(get_principal)) -> Principal:
        require_permission(p.role, permission)
        return p

    return dep


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None
