"""Agent-visible catalog of commerce tools."""

from collections.abc import Collection, Iterable

from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.tools import ToolResult, ToolRiskLevel
from shoppilot.tools.base import ToolContext, ToolDefinition
from shoppilot.tools.read_tools import READ_TOOLS
from shoppilot.tools.write_tools import WRITE_TOOLS


class ToolCatalog:
    def __init__(self, definitions: Iterable[ToolDefinition]) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for definition in definitions:
            if definition.name in self._tools:
                raise ValueError(f"Duplicate tool name: {definition.name}")
            self._tools[definition.name] = definition

    def list_tools(self, *, risk_level: ToolRiskLevel | None = None) -> tuple[ToolDefinition, ...]:
        return tuple(
            tool
            for tool in self._tools.values()
            if risk_level is None or tool.risk_level == risk_level
        )

    def select_tools(self, *, allowed_names: Collection[str]) -> tuple[ToolDefinition, ...]:
        if isinstance(allowed_names, str):
            raise TypeError("Expected a collection of complete tool names.")
        return tuple(tool for name, tool in self._tools.items() if name in allowed_names)

    def invoke_tool(self, context: ToolContext, tool_name: object, raw_args: object) -> ToolResult:
        name = tool_name if isinstance(tool_name, str) and tool_name.strip() else "unknown"
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                tool_name=name,
                risk_level="write",
                error_code=ErrorCode.NOT_FOUND,
                policy_notice="工具不在可用目录中。",
            )
        return tool.handler(context, raw_args)


catalog = ToolCatalog((*READ_TOOLS, *WRITE_TOOLS))
list_tools = catalog.list_tools
select_tools = catalog.select_tools
invoke_tool = catalog.invoke_tool
