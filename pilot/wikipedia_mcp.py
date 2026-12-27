"""Small read-only Wikipedia MCP server. Run with Python over stdio."""

import json
import sys

from pilot_sources import LANGUAGES, wikipedia_article, wikipedia_search

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
TOOLS = [
    {
        "name": "search_wikipedia",
        "description": "Find Romanian or English Wikipedia article titles and page IDs for a book or author.",
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "properties": {"language": {"type": "string", "enum": list(LANGUAGES)},
                           "query": {"type": "string", "minLength": 1, "maxLength": 160}},
            "required": ["language", "query"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "read_wikipedia_article",
        "description": "Return a short article extract, not book text, with its Wikipedia revision and URL.",
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "properties": {"language": {"type": "string", "enum": list(LANGUAGES)},
                           "page_id": {"type": "integer", "minimum": 1}},
            "required": ["language", "page_id"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
]
HANDLERS = {"search_wikipedia": wikipedia_search, "read_wikipedia_article": wikipedia_article}


def handle(request):
    if "id" not in request:
        return None
    response = {"jsonrpc": "2.0", "id": request["id"]}
    method = request.get("method")
    params = request.get("params") or {}
    if method == "initialize":
        wanted = params.get("protocolVersion")
        result = {
            "protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "book-catalog-wikipedia", "version": "0.1.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        tool = HANDLERS.get(params.get("name"))
        args = params.get("arguments") or {}
        try:
            if tool is None:
                raise ValueError("Unknown Wikipedia tool")
            value = tool(**args)
            result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]}
        except (ValueError, KeyError, TypeError) as error:
            result = {"isError": True, "content": [{"type": "text", "text": str(error)}]}
    else:
        return {**response, "error": {"code": -32601, "message": "Method not found"}}
    return {**response, "result": result}


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        try:
            reply = handle(json.loads(line))
        except (ValueError, TypeError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON-RPC"}}
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
