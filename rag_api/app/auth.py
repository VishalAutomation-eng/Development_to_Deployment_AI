"""Authentication + workspace authorization.

Do tarah ke callers, dono `Authorization: Bearer <token>` se:

1. API key (Task 2)  `Bearer rag_xxx`
   Key ek workspace se bandhi hai: DB mein key ka hash -> workspace_id. Server-to-server ke liye.

2. JWT (Task 3, "GenPedien Q12" ka fix)  `Bearer eyJ...` + header `X-Workspace-ID: hr`
   Asli users: ek user kai workspaces ka member ho sakta hai, isliye client batata hai ki is
   request mein kaunsa workspace chahiye. Server TEEN cheezein check karta hai:
     a) Token asli hai: HS256 signature, exp/iat/iss/aud. `alg` hum fix karte hain (HS256 only):
        "alg: none" ya kisi aur algorithm wala token reject.
     b) User abhi bhi active hai (DB).
     c) MEMBERSHIP: user us workspace ka member hai (DB, har request pe).
   Q12 ki galti yahi thi: token valid hai to jo workspace maango wo mil jaata tha (authentication
   tha, authorization nahi). Ab valid token + member nahi = 403.

   Membership token ke andar kyun nahi?  Token 30 min valid hai. Agar workspaces token mein hote to
   kisi ko workspace se hatane ke baad bhi 30 min tak access rehta. DB check = turant revoke.

Workspace HAMESHA server decide/verify karta hai: request body ka workspace_id kabhi use nahi hota.
FastAPI dependency (`Depends(current_workspace)`) har protected endpoint pe lagti hai.
"""
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import get_settings
from .db import get_db
from .schemas import WORKSPACE_PATTERN

# auto_error=False: missing header pe hum khud 401 + WWW-Authenticate dete hain
bearer = HTTPBearer(auto_error=False, description="API key (`rag_...`) or JWT from POST /auth/token")
_WS_RE = re.compile(WORKSPACE_PATTERN)
_ALGORITHM = "HS256"
MIN_SECRET_LEN = 32


@dataclass(frozen=True)
class Principal:
    workspace_id: str
    auth: str                    # "api_key" | "jwt"
    user_id: str | None = None   # sirf JWT


def _unauthorized(msg: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, msg, headers={"WWW-Authenticate": "Bearer"})


def _jwt_secret() -> str:
    secret = get_settings().jwt_secret
    if not secret:
        raise _unauthorized("JWT auth is disabled (RAG_JWT_SECRET not set); use an API key")
    if len(secret) < MIN_SECRET_LEN:
        # Chhota HMAC secret brute-force ho sakta hai: chalne hi mat do
        raise RuntimeError(f"RAG_JWT_SECRET must be at least {MIN_SECRET_LEN} characters")
    return secret


# ------------------------------------------------------------------ tokens
def issue_token(user_id: str) -> tuple[str, int]:
    s = get_settings()
    now = datetime.now(timezone.utc)
    ttl = s.jwt_ttl_minutes * 60
    claims = {
        "sub": user_id,
        "iat": now,
        "exp": now + timedelta(seconds=ttl),
        "iss": s.jwt_issuer,
        "aud": s.jwt_audience,
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(claims, _jwt_secret(), algorithm=_ALGORITHM), ttl


def decode_token(token: str) -> str:
    """Returns user_id (sub). Kuch bhi galat ho -> 401 (reason client ko detail mein nahi)."""
    s = get_settings()
    try:
        claims = jwt.decode(
            token, _jwt_secret(),
            algorithms=[_ALGORITHM],                       # alg-confusion / "none" attack band
            audience=s.jwt_audience, issuer=s.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Token expired") from None
    except jwt.InvalidTokenError:
        raise _unauthorized("Invalid token") from None
    return claims["sub"]


# ------------------------------------------------------------------ dependencies
def current_principal(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    x_workspace_id: str | None = Header(default=None, alias="X-Workspace-ID",
                                        description="JWT ke saath zaroori: kis workspace par kaam karna hai"),
) -> Principal:
    if creds is None:
        raise _unauthorized("Missing credentials (Authorization: Bearer <API key or JWT>)")
    token = creds.credentials
    db = get_db()

    if token.startswith("rag_"):                                      # ---- API key
        ws = db.workspace_for_key(token)
        if ws is None:
            # "galat" aur "revoked" key ka same message: attacker ko hint nahi milta
            raise _unauthorized("Invalid or revoked API key")
        if x_workspace_id is not None and x_workspace_id != ws:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "This API key is bound to a different workspace")
        return Principal(workspace_id=ws, auth="api_key")

    user_id = decode_token(token)                                     # ---- JWT
    if not db.user_active(user_id):
        raise _unauthorized("Invalid token")
    if not x_workspace_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "X-Workspace-ID header is required with a JWT")
    # Same 403 chahe workspace exist kare ya na kare: dusre workspaces ke naam leak nahi hote
    if not _WS_RE.fullmatch(x_workspace_id) or not db.is_member(user_id, x_workspace_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not a member of this workspace")
    return Principal(workspace_id=x_workspace_id, auth="jwt", user_id=user_id)


def current_workspace(p: Principal = Depends(current_principal)) -> str:
    return p.workspace_id


def require_admin(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
    token = get_settings().admin_token
    if not token:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin API disabled (RAG_ADMIN_TOKEN not set)")
    # compare_digest: constant-time compare, timing attack se bachav
    if creds is None or not secrets.compare_digest(creds.credentials, token):
        raise _unauthorized("Invalid admin token")
