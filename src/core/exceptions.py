"""Domain exceptions. API layer maps these to safe HTTP responses."""

from __future__ import annotations


class AICException(Exception):
    """Base exception. `message` is safe to show to clients."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str = "Internal error", *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(AICException):
    code = "configuration_error"


class AuthenticationError(AICException):
    status_code = 401
    code = "authentication_failed"


class PermissionDeniedError(AICException):
    status_code = 403
    code = "permission_denied"


class ResourceNotFoundError(AICException):
    status_code = 404
    code = "not_found"


class ConflictError(AICException):
    status_code = 409
    code = "conflict"


class ValidationFailedError(AICException):
    status_code = 422
    code = "validation_failed"


class RateLimitExceededError(AICException):
    status_code = 429
    code = "rate_limited"


class LLMProviderError(AICException):
    status_code = 502
    code = "llm_provider_error"


class AgentExecutionError(AICException):
    code = "agent_execution_error"


class ToolExecutionError(AICException):
    status_code = 400
    code = "tool_execution_error"


class WorkflowExecutionError(AICException):
    code = "workflow_execution_error"


class ApprovalRequiredError(AICException):
    status_code = 409
    code = "approval_required"
