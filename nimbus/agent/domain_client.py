"""Клиент агента к HTTP API NimbusDesk (сервис domain).

Служебный токен уходит в заголовке X-Service-Token, пользователь - в X-User-Id.
Пользователь берётся из проверенного Bearer-токена, а не из аргументов модели.
Идентификаторы в пути проверяются по ID_PATTERN: произвольный URL собрать нельзя.
"""
import re

import httpx

from nimbus.schemas import ID_PATTERN, Account, Identity, ServiceStatus, Ticket, TicketCreate


class DomainError(Exception):
    """Ошибка domain. status - HTTP-код или None, если ответа нет (таймаут, обрыв, потерянный ответ)."""

    def __init__(self, status: int | None, detail: str):
        super().__init__(f"domain {status}: {detail}")
        self.status = status
        self.detail = detail


def safe_id(value: str) -> str:
    if not re.fullmatch(ID_PATTERN, value):
        raise ValueError(f"недопустимый идентификатор: {value!r}")
    return value


class DomainClient:
    def __init__(self, base_url: str, service_secret: str, timeout_s: float,
                 transport: httpx.AsyncBaseTransport | None = None):  # transport - для тестов
        self.http = httpx.AsyncClient(
            base_url=base_url, timeout=timeout_s, transport=transport,
            headers={"X-Service-Token": service_secret},
        )

    async def close(self) -> None:
        await self.http.aclose()

    async def _request(self, method: str, path: str, user_id: str,
                       json: dict | None = None, headers: dict[str, str] | None = None) -> dict:
        try:
            r = await self.http.request(method, path, json=json, headers={"X-User-Id": user_id, **(headers or {})})
            data = r.json()
        except httpx.HTTPError as e:  # таймаут, нет соединения, оборванный ответ
            raise DomainError(None, type(e).__name__) from e
        except ValueError as e:       # тело не JSON
            raise DomainError(None, "invalid response") from e
        if r.is_error:
            detail = data.get("detail") if isinstance(data, dict) else None
            raise DomainError(r.status_code, detail if isinstance(detail, str) else r.reason_phrase)
        return data

    async def me(self, user_id: str) -> Identity:
        return Identity.model_validate(await self._request("GET", "/me", user_id))

    async def get_account(self, user_id: str) -> Account:
        return Account.model_validate(await self._request("GET", "/account", user_id))

    async def get_service_status(self, user_id: str, service_id: str) -> ServiceStatus:
        path = f"/services/{safe_id(service_id)}/status"
        return ServiceStatus.model_validate(await self._request("GET", path, user_id))

    async def get_ticket(self, user_id: str, ticket_id: str) -> Ticket:
        return Ticket.model_validate(await self._request("GET", f"/tickets/{safe_id(ticket_id)}", user_id))

    async def create_ticket(self, user_id: str, body: TicketCreate, idempotency_key: str) -> Ticket:
        """Повтор с тем же ключом возвращает то же обращение (контракт domain)."""
        data = await self._request("POST", "/tickets", user_id, json=body.model_dump(),
                                   headers={"Idempotency-Key": idempotency_key})
        return Ticket.model_validate(data)
