from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AppError(Exception):
    code: int
    message: str

    def __str__(self) -> str:
        return self.message


class UnauthorizedError(AppError):
    def __init__(self, message: str = "unauthorized") -> None:
        super().__init__(401, message)


class ValidationAppError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(400, message)


class UnsupportedMediaTypeError(AppError):
    def __init__(self, message: str = "unsupported media type") -> None:
        super().__init__(415, message)


class ServiceUnavailableError(AppError):
    def __init__(self, message: str = "service unavailable") -> None:
        super().__init__(503, message)