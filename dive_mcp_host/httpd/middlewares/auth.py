"""Bearer token authentication for the HTTP API."""

import hmac
import json

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

# (method, path) pairs reachable without a token.
# The OAuth callback is opened by the system browser, which cannot attach
# headers; it is protected by the OAuth `state` parameter instead.
AUTH_EXEMPT_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/tools/login/oauth/callback"),
    }
)

_UNAUTHORIZED_BODY = json.dumps({"success": False, "message": "Unauthorized"}).encode()


class BearerAuthMiddleware:
    """Reject requests whose `Authorization: Bearer` token does not match.

    Must be added before `CORSMiddleware` so that CORS wraps this middleware:
    preflight requests are answered by CORS, and 401 responses still carry
    CORS headers for the frontend to read.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        """Initialize the middleware."""
        if not token:
            raise ValueError("auth token must not be empty")
        self.app = app
        self._token = token.encode()

    def _authorized(self, scope: Scope) -> bool:
        header = Headers(scope=scope).get("authorization")
        if not header:
            return False
        scheme, _, credential = header.partition(" ")
        if scheme.lower() != "bearer":
            return False
        return hmac.compare_digest(credential.strip().encode(), self._token)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """ASGI entry point."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        if scope["type"] == "http" and (
            method == "OPTIONS" or (method, scope["path"]) in AUTH_EXEMPT_ROUTES
        ):
            await self.app(scope, receive, send)
            return

        if self._authorized(scope):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return

        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_UNAUTHORIZED_BODY)).encode()),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": _UNAUTHORIZED_BODY})
