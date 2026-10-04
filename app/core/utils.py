"""
Backward-compatibility proxy for app.domains.interview.context.
"""
from app.domains.interview.context import RequestContext, resolve_request_context

__all__ = ["RequestContext", "resolve_request_context"]