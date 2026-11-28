"""HTTP client for the AIC backend API. Tokens live in the Flask session; one transparent refresh on 401."""

from __future__ import annotations

from typing import Any

import httpx
from flask import session

from webui.store import MemoryStore, TokenStore


class BackendError(Exception):
    def __init__(self, status: int, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


class Backend:
    def __init__(
        self, base_url: str, timeout: float = 30.0, store: TokenStore | None = None
    ) -> None:
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.store: TokenStore = store or MemoryStore()

    # ---- token handling (tokens live server-side; the cookie only holds the session id) ----
    def _tokens(self) -> dict[str, str] | None:
        return self.store.get(session.get("sid"))

    def _refresh(self) -> bool:
        tokens = self._tokens()
        if not tokens:
            return False
        r = self.http.post("/api/auth/refresh", json={"refresh_token": tokens["r"]})
        if r.status_code != 200:
            self.store.delete(session.get("sid"))
            session.pop("sid", None)
            return False
        d = r.json()
        self.store.put(session["sid"], {"a": d["access_token"], "r": d["refresh_token"]})
        return True

    def request(
        self, method: str, path: str, *, json: Any = None, data: dict | None = None,
        files: dict | None = None, params: dict | None = None, _retry: bool = True,
    ) -> Any:  # fmt: skip
        headers = {}
        if t := self._tokens():
            headers["Authorization"] = f"Bearer {t['a']}"
        try:
            r = self.http.request(
                method, path, json=json, data=data, files=files, params=params, headers=headers
            )
        except httpx.HTTPError as exc:
            raise BackendError(
                503, "The AIC backend is not reachable. Please try again shortly.", "unreachable"
            ) from exc
        if (
            r.status_code == 401
            and _retry
            and not path.startswith("/api/auth/")
            and self._refresh()
        ):
            return self.request(
                method, path, json=json, data=data, files=files, params=params, _retry=False
            )
        if r.status_code == 204:
            return None
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code >= 400:
            err = body.get("error", {}) if isinstance(body, dict) else {}
            msg = err.get("message") or r.reason_phrase
            if err.get("details"):
                d0 = err["details"][0]
                msg += f": {d0.get('field', '')} {d0.get('message', '')}".rstrip()
            raise BackendError(r.status_code, msg, err.get("code", "error"))
        return body

    def get(self, path: str, **kw: Any) -> Any:
        return self.request("GET", path, **kw)

    def post(self, path: str, **kw: Any) -> Any:
        return self.request("POST", path, **kw)

    def patch(self, path: str, **kw: Any) -> Any:
        return self.request("PATCH", path, **kw)

    def delete(self, path: str, **kw: Any) -> Any:
        return self.request("DELETE", path, **kw)
