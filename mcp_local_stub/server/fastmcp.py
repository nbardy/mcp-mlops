"""Testing stub for FastMCP used by the server implementation."""

from __future__ import annotations

from typing import Any, Callable, Dict


class FastMCP:
    """Very small stand-in that records registered tools."""

    def __init__(self, name: str):
        self.name = name
        self.tools: Dict[str, Callable[..., Any]] = {}

    def tool(self, description: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[func.__name__] = func
            return func

        return decorator

    def run(self, transport: str = "stdio") -> None:  # pragma: no cover - not used in tests
        # Production FastMCP would enter an event loop here; the shim simply ensures API compatibility.
        raise RuntimeError("FastMCP stub cannot run; install modelcontextprotocol for full functionality.")
