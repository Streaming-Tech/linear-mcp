import asyncio
import json

import pytest

from src.http_boundary import SanitisedHTTP
from src.security import Redactor


async def test_event_stream_forwards_headers_and_redacts_chunks_without_buffering():
    redactor = Redactor("secret-key")
    sent = []
    release_close = asyncio.Event()

    async def sse_app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream; charset=utf-8")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"data: leaked secret-key and lin_api_abc123\n\n",
                "more_body": True,
            }
        )
        await release_close.wait()
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    middleware = SanitisedHTTP(sse_app, redactor)
    headers_seen = asyncio.Event()
    chunk_seen = asyncio.Event()

    async def capture(message):
        sent.append(message)
        if message["type"] == "http.response.start":
            headers_seen.set()
        elif message["type"] == "http.response.body" and message.get("body"):
            chunk_seen.set()

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    task = asyncio.create_task(middleware({"type": "http"}, receive, capture))
    try:
        async with asyncio.timeout(2):
            await headers_seen.wait()
            await chunk_seen.wait()
        assert sent[0]["status"] == 200
        assert b"secret-key" not in sent[1]["body"]
        assert b"lin_api_abc123" not in sent[1]["body"]
        assert b"[REDACTED]" in sent[1]["body"]
        assert sent[1]["more_body"] is True
    finally:
        release_close.set()
        await asyncio.wait_for(task, timeout=2)

    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


async def test_buffered_json_and_text_responses_redact_and_update_content_length():
    redactor = Redactor("secret-key")

    async def json_app(scope, receive, send):
        raw = json.dumps({"authorization": "raw-token", "note": "secret-key"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(raw)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": raw, "more_body": False})

    sent = []

    async def capture(message):
        sent.append(message)

    await SanitisedHTTP(json_app, redactor)({"type": "http"}, None, capture)
    headers = {k.lower(): v for k, v in sent[0]["headers"]}
    payload = json.loads(sent[1]["body"])
    assert payload == {"authorization": "[REDACTED]", "note": "[REDACTED]"}
    assert headers[b"content-length"] == str(len(sent[1]["body"])).encode()

    async def text_error_app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [(b"content-type", b"text/plain")],
            }
        )
        await send({"type": "http.response.body", "body": b"bad secret-key", "more_body": False})

    sent.clear()
    await SanitisedHTTP(text_error_app, redactor)({"type": "http"}, None, capture)
    assert sent[1]["body"] == b"bad [REDACTED]"


async def test_buffered_response_enforces_max_bytes():
    async def large_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"x" * 20, "more_body": False})

    async def noop(message):
        pass

    with pytest.raises(ValueError, match="byte budget"):
        await SanitisedHTTP(large_app, Redactor(""), max_bytes=10)({"type": "http"}, None, noop)


async def test_optional_structured_tool_error_injection():
    async def error_app(scope, receive, send):
        raw = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"isError": True}}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": raw, "more_body": False})

    sent = []

    async def capture(message):
        sent.append(message)

    await SanitisedHTTP(error_app, Redactor(""), add_structured_tool_error=False)(
        {"type": "http"}, None, capture
    )
    assert "structuredContent" not in json.loads(sent[1]["body"])["result"]

    sent.clear()
    await SanitisedHTTP(error_app, Redactor(""), add_structured_tool_error=True)(
        {"type": "http"}, None, capture
    )
    structured = json.loads(sent[1]["body"])["result"]["structuredContent"]
    assert structured["error"]["code"] == "INVALID_ARGUMENT"


def test_parse_allowed_hosts_accepts_extra_hosts_and_deduplicates():
    from server import parse_allowed_hosts

    hosts, origins = parse_allowed_hosts(8000, "linear, gateway-linear:9000, localhost:*, ")
    assert "linear:8000" in hosts
    assert "gateway-linear:9000" in hosts
    assert hosts.count("localhost:*") == 1
    assert "http://linear:8000" in origins
    assert "http://gateway-linear:9000" in origins


async def test_allowed_hosts_controls_dns_rebinding_host_header():
    import httpx

    from server import create_app
    from src.linear import Linear, Settings

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": {}}))
    )
    app = create_app(
        Linear(Settings("", ""), client), port=8000, allowed_hosts_raw="gateway-linear"
    )
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    async with (
        app.app.router.lifespan_context(app.app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http,
    ):
        allowed = await http.post(
            "/mcp",
            headers=headers | {"Host": "gateway-linear:8000"},
            json=init_body,
        )
        assert allowed.status_code == 200
        rejected = await http.post(
            "/mcp",
            headers=headers | {"Host": "evil.invalid:8000"},
            json=init_body,
        )
        assert rejected.status_code == 421
