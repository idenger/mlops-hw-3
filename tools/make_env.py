"""Создаёт или дополняет .env по .env.example. Только стандартная библиотека.

В .env.example секреты пустые. Пустые значения ключей-секретов (*_PASSWORD, *_SECRET, TOKEN_*)
заменяются случайными; другие пустые ключи (например HF_TOKEN) остаются пустыми.

Новый .env: копия примера.
Существующий .env: дописываются только недостающие ключи, старые значения не трогаем (пароль Postgres уже записан в томе pg_data, менять его нельзя).
"""
import secrets
from pathlib import Path

EXAMPLE = Path(".env.example")
TARGET = Path(".env")


def parse(line: str) -> tuple[str, str] | None:
    """KEY=value -> (KEY, value); комментарии и пустые строки -> None."""
    if "=" not in line or line.lstrip().startswith("#"):
        return None
    key, value = line.split("=", 1)
    return key.strip(), value


def is_secret(key: str) -> bool:
    """Секрет по имени: пароли, служебные секреты и токены пользователей."""
    return key.endswith(("_PASSWORD", "_SECRET")) or key.startswith("TOKEN_")


def fill(key: str, value: str) -> str:
    """Пустой секрет -> случайное значение, остальное как в примере."""
    return secrets.token_hex(16) if is_secret(key) and not value.strip() else value


def main() -> None:
    example = EXAMPLE.read_text().splitlines()

    if not TARGET.exists():
        lines = []
        for line in example:
            kv = parse(line)
            lines.append(f"{kv[0]}={fill(*kv)}" if kv else line)
        TARGET.write_text("\n".join(lines) + "\n")
        print(">> создан .env, секреты сгенерированы")
        return

    existing = {kv[0] for line in TARGET.read_text().splitlines() if (kv := parse(line))}
    missing = [kv for line in example if (kv := parse(line)) and kv[0] not in existing]
    if missing:
        with TARGET.open("a") as f:
            f.write("\n# добавлено make env\n")
            for key, value in missing:
                f.write(f"{key}={fill(key, value)}\n")
        print(">> в .env добавлены:", ", ".join(key for key, _ in missing))
    else:
        print(">> .env актуален")
    TARGET.touch()  # для make: .env новее .env.example


if __name__ == "__main__":
    main()
