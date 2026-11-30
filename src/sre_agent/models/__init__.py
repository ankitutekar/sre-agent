"""Model backends: how the harness reaches a model (plan step 1.3, ADR 0008).

Two OpenRouter backends share one base (key, HTTP call, provider pin): Chat Completions
(in use) and Anthropic's Messages API format (a tested fallback). Both implement the
harness's ModelClient protocol, so the loop does not know which one it talks to.
"""

from sre_agent.models.openrouter import (
    API_KEY_ENV,
    ROUTE_ANTHROPIC,
    ROUTE_BEDROCK_ZDR,
    SONNET_5_5,
    OpenRouterBackend,
    OpenRouterClient,
    Route,
)
from sre_agent.models.openrouter_messages import OpenRouterMessagesClient

__all__ = [
    "API_KEY_ENV",
    "ROUTE_ANTHROPIC",
    "ROUTE_BEDROCK_ZDR",
    "SONNET_5_5",
    "OpenRouterBackend",
    "OpenRouterClient",
    "OpenRouterMessagesClient",
    "Route",
]
