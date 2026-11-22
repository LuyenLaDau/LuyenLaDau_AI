"""Shared Redis connection for bounded quotas and proctor session state."""

from functools import lru_cache
from app.common.config import settings


@lru_cache(maxsize=1)
def get_redis():
    if not settings.REDIS_HOST:
        return None
    from redis import Redis
    return Redis(host=settings.REDIS_HOST, password=settings.REDIS_PASSWORD or None,
                 db=1, socket_connect_timeout=2, socket_timeout=2, decode_responses=True)
