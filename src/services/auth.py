"""Authentication: registration, login with lockout, refresh rotation, logout."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings
from src.core.constants import TokenType, UserRole
from src.core.exceptions import AuthenticationError, ConflictError, ValidationFailedError
from src.core.security import (
    create_token,
    decode_token,
    hash_password,
    hash_token,
    validate_password_strength,
    verify_password,
)  # fmt: skip
from src.database.models import PasswordResetToken, RefreshToken, User
from src.repositories.repos import RefreshTokenRepository, UserRepository
from src.services.audit import audit

# Pre-computed hash so login timing does not reveal whether an email exists.
_DUMMY_HASH = hash_password("dummy-password-for-timing", iterations=600_000)


@dataclass
class TokenPair:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105


class AuthService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session, self.s = session, settings
        self.users = UserRepository(session)
        self.refresh_tokens = RefreshTokenRepository(session)

    async def register(
        self, email: str, password: str, full_name: str, *, role: UserRole = UserRole.EMPLOYEE,
        department_id: str | None = None, ip: str | None = None,
    ) -> User:  # fmt: skip
        problems = validate_password_strength(password)
        if problems:
            raise ValidationFailedError("Weak password: " + ", ".join(problems))
        if await self.users.by_email(email):
            raise ConflictError("Email already registered")
        user = await self.users.add(
            User(
                email=email.lower(), full_name=full_name.strip(),
                password_hash=hash_password(password), role=role.value,
                department_id=department_id,
            )
        )  # fmt: skip
        await audit(self.session, "user.register", actor_id=user.id, resource_type="user",
                    resource_id=user.id, ip=ip)  # fmt: skip
        return user

    async def _issue(self, user: User) -> TokenPair:
        access, _, _ = create_token(user.id, TokenType.ACCESS, extra={"role": user.role})
        refresh, _, exp = create_token(user.id, TokenType.REFRESH)
        await self.refresh_tokens.add(
            RefreshToken(user_id=user.id, token_hash=hash_token(refresh), expires_at=exp)
        )
        return TokenPair(access, refresh)

    async def login(self, email: str, password: str, *, ip: str | None = None) -> TokenPair:
        user = await self.users.by_email(email)
        now = datetime.now(UTC)
        if user is None:
            verify_password(password, _DUMMY_HASH)
            await audit(
                self.session, "auth.login_failed", details={"reason": "unknown_user"}, ip=ip
            )
            raise AuthenticationError("Invalid credentials")
        if user.locked_until and _aware(user.locked_until) > now:
            await audit(self.session, "auth.login_locked", actor_id=user.id, ip=ip)
            raise AuthenticationError("Account temporarily locked. Try again later.")
        if not verify_password(password, user.password_hash) or not user.is_active:
            user.failed_login_count += 1
            if user.failed_login_count >= self.s.max_failed_logins:
                user.locked_until = now + timedelta(minutes=self.s.lockout_minutes)
                user.failed_login_count = 0
            await audit(self.session, "auth.login_failed", actor_id=user.id, ip=ip)
            await self.session.flush()
            raise AuthenticationError("Invalid credentials")
        user.failed_login_count, user.locked_until = 0, None
        await audit(self.session, "auth.login", actor_id=user.id, ip=ip)
        return await self._issue(user)

    async def refresh(self, refresh_token: str) -> TokenPair:
        payload = decode_token(refresh_token, TokenType.REFRESH)
        stored = await self.refresh_tokens.by_hash(hash_token(refresh_token))
        if stored is None or stored.revoked or _aware(stored.expires_at) < datetime.now(UTC):
            raise AuthenticationError("Refresh token revoked or expired")
        user = await self.users.get(payload["sub"])
        if user is None or not user.is_active:
            raise AuthenticationError("User not available")
        stored.revoked = True  # rotation: each refresh token is single-use
        return await self._issue(user)

    async def logout(self, refresh_token: str) -> None:
        stored = await self.refresh_tokens.by_hash(hash_token(refresh_token))
        if stored:
            stored.revoked = True
            await audit(self.session, "auth.logout", actor_id=stored.user_id)

    async def request_password_reset(self, email: str, *, ip: str | None = None) -> str | None:
        """Create a single-use reset token. Returns the raw token (to be emailed) or None.

        Callers must respond identically whether or not the account exists (no user enumeration).
        """
        user = await self.users.by_email(email)
        if user is None or not user.is_active:
            await audit(self.session, "auth.reset_requested", details={"known": False}, ip=ip)
            return None
        raw = secrets.token_urlsafe(32)
        self.session.add(
            PasswordResetToken(
                user_id=user.id, token_hash=hash_token(raw),
                expires_at=datetime.now(UTC) + timedelta(minutes=self.s.password_reset_minutes),
            )
        )  # fmt: skip
        await audit(self.session, "auth.reset_requested", actor_id=user.id, ip=ip)
        await self.session.flush()
        return raw

    async def confirm_password_reset(
        self, token: str, new_password: str, *, ip: str | None = None
    ) -> None:
        problems = validate_password_strength(new_password)
        if problems:
            raise ValidationFailedError("Weak password: " + ", ".join(problems))
        row = (
            await self.session.execute(
                select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_token(token))
            )
        ).scalar_one_or_none()
        if row is None or row.used or _aware(row.expires_at) < datetime.now(UTC):
            raise AuthenticationError("Reset link is invalid or has expired")
        user = await self.users.get(row.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Reset link is invalid or has expired")
        user.password_hash = hash_password(new_password)
        user.failed_login_count, user.locked_until = 0, None
        await self.session.execute(  # single use + invalidate any other outstanding reset links
            update(PasswordResetToken)
            .where(PasswordResetToken.user_id == user.id)
            .values(used=True)
        )
        await self.session.execute(  # force re-login everywhere
            update(RefreshToken).where(RefreshToken.user_id == user.id).values(revoked=True)
        )
        await audit(self.session, "auth.password_reset", actor_id=user.id, ip=ip)

    async def authenticate_access(self, access_token: str) -> User:
        payload = decode_token(access_token, TokenType.ACCESS)
        user = await self.users.get(payload["sub"])
        if user is None or not user.is_active:
            raise AuthenticationError("User not available")
        return user


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
