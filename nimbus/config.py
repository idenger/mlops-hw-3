"""Загрузка конфигурации Hydra и её версия для трасс и результатов.

Пресет (baseline/candidate) берётся из аргумента или переменной NIMBUS_PRESET.
Проверка: python -m nimbus.config
"""
import hashlib
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parent.parent  # корень проекта (/app в контейнере)
CONF_DIR = ROOT / "conf"

# Разделы, которые влияют на поведение агента и входят в версию.
# infra (адреса, ключи) не входит: зависит от окружения и содержит секреты.
VERSIONED = ("app", "model", "retrieval", "agent")


def load_config(preset: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    """Собирает конфиг через Compose API (без @hydra.main, чтобы работать внутри FastAPI)."""
    preset = preset or os.environ.get("NIMBUS_PRESET", "baseline")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=[f"preset={preset}", *(overrides or [])])


def config_version(cfg: DictConfig) -> str:
    """Короткий хэш: настройки + тексты промптов + корпус. Меняется при любом их изменении."""
    h = hashlib.sha256()
    for key in VERSIONED:
        h.update(OmegaConf.to_yaml(cfg[key], resolve=True).encode())
    prompts = sorted(p for p in (ROOT / cfg.paths.prompts).glob("*") if p.is_file())
    for path in prompts:
        h.update(path.name.encode() + path.read_bytes())
    h.update((ROOT / cfg.paths.knowledge).read_bytes())
    return h.hexdigest()[:12]


if __name__ == "__main__":
    cfg = load_config()
    print(OmegaConf.to_yaml({key: cfg[key] for key in VERSIONED}, resolve=True))
    print("config_version:", config_version(cfg))