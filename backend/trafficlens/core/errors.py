"""Domain errors carry the Vietnamese message shown in the frontend toast."""

from __future__ import annotations


class DomainError(Exception):
    """A rule violation caused by the request; rendered as HTTP 4xx ``{"detail": message}``."""

    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(DomainError):
    status_code = 404


class ConflictError(DomainError):
    status_code = 409


class ServiceUnavailableError(Exception):
    """A dependency (AI service, Qdrant, Kafka...) is unreachable; rendered as HTTP 503."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
