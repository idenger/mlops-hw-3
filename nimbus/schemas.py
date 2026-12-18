"""Контракт HTTP API NimbusDesk: общие модели для сервиса domain и для агента.

domain отдаёт эти модели, агент проверяет по ним ответы, а TicketCreate служит
ещё и схемой аргументов инструмента create_ticket.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"   # service_id, ticket_id: безопасны для пути URL


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: str


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class ServiceStatus(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class Ticket(BaseModel):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str | None
    subject: str
    description: str
    priority: str
    status: str


class TicketCreate(BaseModel):
    """Поля нового обращения (документ support_priority). Лишние поля запрещены."""
    model_config = ConfigDict(extra="forbid")

    service_id: str | None = Field(
        None, pattern=ID_PATTERN,
        description="Сервис NimbusDesk, к которому относится проблема, например upload, auth, search",
    )
    subject: str = Field(min_length=1, max_length=200, description="Краткая тема обращения")
    description: str = Field(min_length=1, max_length=4000, description="Описание проблемы")
    priority: Literal["P1", "P2", "P3"] = Field(
        "P3",
        description="P1 - подтверждённая API полная недоступность сервиса, "
                    "P2 - ошибка или деградация при частичной работе, P3 - консультация",
    )
