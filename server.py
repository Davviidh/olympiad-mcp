"""The MCP server: offers every function of tools.py as an MCP tool.
Run it with `python3 server.py` (stdio), e.g. from Claude Desktop or Claude Code."""
import asyncio

from mcp.server.mcpserver import MCPServer

import tools

mcp = MCPServer("physics-olympiad")
for function in tools.ALL_TOOLS:
    mcp.tool()(function)          # the name, type hints and docstring become the tool the model sees


def tool_schemas(names=None) -> list[dict]:
    """The same tools in the format of the chat API (used by agent.py), so there is one source."""
    listed = asyncio.run(mcp.list_tools())
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in listed if names is None or t.name in names]


if __name__ == "__main__":
    mcp.run()
