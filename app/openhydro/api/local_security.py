"""Loopback-only browser boundary; not an Internet authentication system."""
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

LOCAL_HOSTS = frozenset({'127.0.0.1', 'localhost', '::1', 'testserver'})


def local_authority(value: str) -> bool:
    try:
        parsed = urlsplit('//' + value)
        return (parsed.hostname in LOCAL_HOSTS and parsed.username is None
                and parsed.password is None and not parsed.path and parsed.port != 0)
    except ValueError:
        return False


def local_origin(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return (parsed.scheme in ('http', 'https') and local_authority(parsed.netloc)
                and not parsed.path and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


class LocalBrowserBoundary:
    """Reject DNS rebinding/foreign browser origins for HTTP and WebSocket.

    No-Origin local CLI/API requests remain supported. Binding/proxy/firewall
    configuration is still the operator's responsibility; do not expose publicly.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] not in ('http', 'websocket'):
            return await self.app(scope, receive, send)
        headers = {}
        for key, value in scope.get('headers', []):
            headers.setdefault(key.lower(), []).append(value.decode('latin-1'))
        hosts, origins = headers.get(b'host', []), headers.get(b'origin', [])
        allowed = (len(hosts) == 1 and local_authority(hosts[0])
                   and (not origins or len(origins) == 1 and local_origin(origins[0])))
        if not allowed:
            if scope['type'] == 'websocket':
                await send({'type': 'websocket.close', 'code': 1008})
            else:
                await JSONResponse({'detail': 'Only local Host/Origin is allowed.'}, status_code=403)(scope, receive, send)
            return

        async def secured_send(message):
            if message['type'] == 'http.response.start':
                message = {**message, 'headers': [*message.get('headers', []),
                    (b'x-content-type-options', b'nosniff'),
                    (b'x-frame-options', b'DENY'),
                    (b'referrer-policy', b'no-referrer')]}
            await send(message)
        await self.app(scope, receive, secured_send)
