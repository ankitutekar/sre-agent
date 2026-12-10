"""The agent harness: a small tool-use loop (plan step 1.3, ADR 0008).

It knows models only through the ModelClient protocol; the OpenRouter backends live in
sre_agent.models.

Import from here; the submodules are implementation detail.
"""

from sre_agent.harness.loop import (
    FINAL_ANSWER_TOOL,
    AnswerModel,
    Limits,
    RunResult,
    StopReason,
    offered_tools,
    run_agent,
)
from sre_agent.harness.mcp_client import McpToolClient, ToolServerError
from sre_agent.harness.messages import (
    ApiFormat,
    HeaderSource,
    Message,
    ModelTurn,
    SystemMessage,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
    UserMessage,
)
from sre_agent.harness.model_client import (
    MissingAPIKeyError,
    ModelClient,
    ModelError,
    ModelHTTPError,
    ModelResponseError,
    PinViolationError,
)
from sre_agent.harness.tools import LocalToolClient, Tool, ToolArgs, ToolClient, ToolError
from sre_agent.harness.trace import (
    ModelCallEvent,
    NoOpTrace,
    RecordingTrace,
    ToolCallEvent,
    TraceHook,
)

__all__ = [
    "FINAL_ANSWER_TOOL",
    "AnswerModel",
    "ApiFormat",
    "HeaderSource",
    "Limits",
    "LocalToolClient",
    "McpToolClient",
    "Message",
    "MissingAPIKeyError",
    "ModelCallEvent",
    "ModelClient",
    "ModelError",
    "ModelHTTPError",
    "ModelResponseError",
    "ModelTurn",
    "NoOpTrace",
    "PinViolationError",
    "RecordingTrace",
    "RunResult",
    "StopReason",
    "SystemMessage",
    "Tool",
    "ToolArgs",
    "ToolCall",
    "ToolCallEvent",
    "ToolClient",
    "ToolError",
    "ToolResult",
    "ToolServerError",
    "ToolSpec",
    "TraceHook",
    "Usage",
    "UserMessage",
    "offered_tools",
    "run_agent",
]
