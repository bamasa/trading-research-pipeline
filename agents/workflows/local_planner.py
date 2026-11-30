"""One schema-constrained turn against a local chat-completions server."""

from __future__ import annotations

import http.client
import json
import os
from collections.abc import Callable
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

SYSTEM = (
    "Choose the next registered synthetic market experiment from available or stop. "
    "Use the measured evidence in history, including null and net after costs. "
    "Prefer a useful falsification or a direct attribution over an unexplained score chase. "
    "There is no held-out market data and no claim of profitability. "
    "Return a short reason and the exact recipe name. Never repeat a tried recipe."
)


def from_env() -> Callable[[dict[str, Any]], object]:
    raw = os.environ.get("TRP_RESEARCH_ENDPOINT")
    model = os.environ.get("TRP_RESEARCH_MODEL")
    if not raw or not model:
        raise ValueError("set TRP_RESEARCH_ENDPOINT and TRP_RESEARCH_MODEL")
    endpoint = urlsplit(raw)
    host = endpoint.hostname
    if not host or endpoint.scheme != "http" or endpoint.username or endpoint.query:
        raise ValueError("the planner endpoint must be a local HTTP URL")
    try:
        local = host == "localhost" or ip_address(host).is_loopback
    except ValueError:
        local = False
    if not local or endpoint.fragment:
        raise ValueError("the planner endpoint must be a loopback address")
    path = endpoint.path if endpoint.path not in ("", "/") else "/v1/chat/completions"

    def choose(context: dict[str, Any]) -> object:
        allowed = [r["name"] for r in context["available"]] + ["stop"]
        schema = {
            "type": "object",
            "properties": {
                "next": {"type": "string", "enum": allowed},
                "reason": {"type": "string", "minLength": 1, "maxLength": 400},
            },
            "required": ["next", "reason"],
            "additionalProperties": False,
        }
        request = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(context, allow_nan=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "research_choice", "strict": True, "schema": schema},
            },
            "max_tokens": 220,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        connection = http.client.HTTPConnection(host, endpoint.port, timeout=90)
        try:
            connection.request(
                "POST", path, json.dumps(request).encode(), {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"local planner returned HTTP {response.status}")
            data = json.loads(response.read(256 * 1024))
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
        finally:
            connection.close()

    return choose
