"""Task 2 — Authentication: workspace ab token se aata hai, request body se nahi.

Task 1 ki problem: client `workspace_id` khud bhejta tha -> koi bhi "hr" likh ke HR ke
documents padh sakta tha. Isolation sirf naam ka tha.

Ab:  Authorization: Bearer rag_xxx   ->  DB mein key ka hash dhoondo  ->  workspace_id
Client workspace CHOOSE nahi kar sakta; server key se DERIVE karta hai.

FastAPI dependency (`Depends(current_workspace)`) har protected endpoint pe lagti hai,
isliye kisi endpoint pe auth "bhoolna" mushkil hai.

API key vs JWT:
  * API key (yahan): simple, DB lookup, turant revoke ho sakta hai. Server-to-server ke liye standard.
  * JWT: DB lookup nahi (signature verify), par revoke mushkil; user login (SSO) ho tab behtar.
"""
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import get_settings
from .db import get_db

# auto_error=False: missing header pe hum khud 401 + WWW-Authenticate dete hain
bearer = HTTPBearer(auto_error=False, description="Workspace API key: `Bearer rag_...`")


def _unauthorized(msg: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, msg, headers={"WWW-Authenticate": "Bearer"})


def current_workspace(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if creds is None:
        raise _unauthorized("Missing API key (Authorization: Bearer <key>)")
    ws = get_db().workspace_for_key(creds.credentials)
    if ws is None:
        # "galat" aur "revoked" key ka same message — attacker ko hint nahi milta
        raise _unauthorized("Invalid or revoked API key")
    return ws


def require_admin(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
    token = get_settings().admin_token
    if not token:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin API disabled (RAG_ADMIN_TOKEN not set)")
    # compare_digest: constant-time compare, timing attack se bachav
    if creds is None or not secrets.compare_digest(creds.credentials, token):
        raise _unauthorized("Invalid admin token")
