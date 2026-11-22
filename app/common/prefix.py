"""Accept the /ai prefix forwarded unchanged by Cloudflare Tunnel."""


class AiPrefixMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            path = scope.get("path", "")
            if path == "/ai" or path.startswith("/ai/"):
                scope = dict(scope)
                scope["path"] = path[3:] or "/"
                raw_path = scope.get("raw_path")
                if isinstance(raw_path, bytes) and (raw_path == b"/ai" or raw_path.startswith(b"/ai/")):
                    scope["raw_path"] = raw_path[3:] or b"/"
        await self.app(scope, receive, send)
