from fastapi import APIRouter, BackgroundTasks, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import client_ip, get_current_user, get_session
from src.api.schemas import (
    LoginIn,
    PasswordResetConfirmIn,
    PasswordResetRequestIn,
    RefreshIn,
    RegisterIn,
    TokenOut,
    UserOut,
)  # fmt: skip
from src.database.models import User
from src.services.auth import AuthService

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _svc(request: Request, session: AsyncSession) -> AuthService:
    return AuthService(session, request.app.state.settings)


@router.post("/register", response_model=UserOut, status_code=201)
async def register(
    body: RegisterIn, request: Request, session: AsyncSession = Depends(get_session)
):
    # Self-registration always yields the least-privileged working role; admins promote users.
    return await _svc(request, session).register(
        body.email,
        body.password,
        body.full_name,
        department_id=body.department_id,
        ip=client_ip(request),
    )


@router.post("/login", response_model=TokenOut)
async def login(body: LoginIn, request: Request, session: AsyncSession = Depends(get_session)):
    try:
        pair = await _svc(request, session).login(body.email, body.password, ip=client_ip(request))
    except Exception:
        await session.commit()  # persist failed-login counters and audit records
        raise
    return TokenOut(access_token=pair.access_token, refresh_token=pair.refresh_token)


@router.post("/refresh", response_model=TokenOut)
async def refresh(body: RefreshIn, request: Request, session: AsyncSession = Depends(get_session)):
    pair = await _svc(request, session).refresh(body.refresh_token)
    return TokenOut(access_token=pair.access_token, refresh_token=pair.refresh_token)


@router.post("/logout", status_code=204)
async def logout(body: RefreshIn, request: Request, session: AsyncSession = Depends(get_session)):
    await _svc(request, session).logout(body.refresh_token)


@router.get("/me", response_model=UserOut)
async def me(user: User = Depends(get_current_user)):
    return user


@router.post("/password-reset/request", status_code=202)
async def password_reset_request(
    body: PasswordResetRequestIn, request: Request, tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):  # fmt: skip
    """Always answers 202 with the same body, whether or not the email is registered."""
    settings = request.app.state.settings
    raw = await _svc(request, session).request_password_reset(body.email, ip=client_ip(request))
    if raw:
        link = f"{settings.web_url.rstrip('/')}/reset-password?token={raw}"
        text = (
            f"A password reset was requested for your AIC Enterprise account.\n\n"
            f"Open this link within {settings.password_reset_minutes} minutes:\n{link}\n\n"
            "If you did not request this, ignore this email."
        )
        tasks.add_task(_send_reset_mail, settings, body.email, text)
    return {"message": "If that email is registered, a reset link has been sent."}


async def _send_reset_mail(settings, to: str, text: str) -> None:  # type: ignore[no-untyped-def]
    from src.core.exceptions import AICException
    from src.services.mailer import send_email

    try:
        await send_email(settings, to, "Reset your AIC Enterprise password", text)
    except AICException:
        pass  # logged by the mailer; the caller must not learn whether delivery worked


@router.post("/password-reset/confirm", status_code=204)
async def password_reset_confirm(
    body: PasswordResetConfirmIn, request: Request, session: AsyncSession = Depends(get_session)
):  # fmt: skip
    await _svc(request, session).confirm_password_reset(
        body.token, body.new_password, ip=client_ip(request)
    )
