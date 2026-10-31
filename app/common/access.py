"""Authenticate service calls and narrowly scoped browser media tickets."""
import base64
import hashlib
import hmac
import json
import time
from fastapi import HTTPException
from app.common.config import settings


def secret() -> bytes:
    key = settings.INTERNAL_API_KEY
    if not key or len(key) < 32 or key == "internal-secret-key":
        raise HTTPException(503, "AI authentication is not configured")
    return key.encode("utf-8")


def internal_access(headers) -> bool:
    supplied = headers.get("x-internal-api-key", "")
    return bool(supplied) and hmac.compare_digest(supplied.encode(), secret())


def verify_ticket(token: str, purposes=("preview", "interview")) -> dict:
    try:
        body, signature = token.split(".", 1)
        expected = base64.urlsafe_b64encode(hmac.new(secret(), body.encode("ascii"), hashlib.sha256).digest()).decode().rstrip("=")
        if not hmac.compare_digest(signature, expected):
            raise ValueError("signature")
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if claims["exp"] <= time.time() or claims["purpose"] not in purposes or not claims.get("session_id") or not claims.get("owner_id"):
            raise ValueError("claims")
        return claims
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise HTTPException(401, "Invalid or expired AI access ticket")


def bearer_token(headers, query) -> str:
    auth = headers.get("authorization", "")
    return auth[7:] if auth.startswith("Bearer ") else query.get("token", "")
