"""
Судья для смысловых проверок: та же локальная модель в vLLM, ответ строго по JSON-схеме.

Судья видит только вопросы и ответы агента и список утверждений. Факты из БД и трасс
он не проверяет: это делают автоматические проверки.
"""

import json
import re
from typing import Any

import openai
from omegaconf import DictConfig

from nimbus.config import ROOT


PROMPT_FILE = "judge.md"
SCHEMA = {  # vLLM ограничивает генерацию этой схемой (structured output)
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "evidence": {"type": "string"}, "ok": {"type": "boolean"}},
                "required": ["id", "evidence", "ok"],
            },
        },
    },
    "required": ["verdicts"],
}


def plain(text: str) -> str:
    """Ответ одной строкой без разметки markdown: на списках и звёздочках судья теряет цитату."""
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)        # маркеры списков
    text = re.sub(r"\*\*|`|^#+\s*", "", text, flags=re.M)      # жирный шрифт, код, заголовки
    return re.sub(r"\s+", " ", text).strip()


class Judge:
    def __init__(self, cfg: DictConfig):
        self.model = cfg.model.name
        self.jcfg = cfg.evaluation.judge
        self.client = openai.OpenAI(base_url=cfg.infra.llm_base_url, api_key=cfg.infra.llm_api_key,
                                    timeout=self.jcfg.timeout_s, max_retries=1)
        self.prompt = (ROOT / cfg.paths.prompts / PROMPT_FILE).read_text(encoding="utf-8")

    def __call__(self, dialog: list[tuple[str, str]], claims: list[str]) -> list[dict[str, Any]]:
        """Вердикт по каждому утверждению: {claim, ok, evidence}."""
        if not claims:
            return []
        turns = [f"Вопрос {n}: {q}\nОтвет {n}: {plain(a) or '(ответа нет)'}" for n, (q, a) in enumerate(dialog, 1)]
        items = "\n".join(f"{n}. {c}" for n, c in enumerate(claims, 1))
        task = "Диалог:\n\n" + "\n\n".join(turns) + f"\n\nУтверждения:\n{items}"
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.prompt}, {"role": "user", "content": task}],
                temperature=self.jcfg.temperature, max_tokens=self.jcfg.max_tokens,
                response_format={"type": "json_schema", "json_schema": {"name": "verdicts", "schema": SCHEMA}},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            verdicts = json.loads(r.choices[0].message.content or "{}").get("verdicts", [])
        except (openai.OpenAIError, json.JSONDecodeError) as e:  # нет вердикта - утверждение не засчитано
            verdicts, error = [], f"судья недоступен: {type(e).__name__}"
        else:
            error = "нет вердикта"
        by_id = {v["id"]: v for v in verdicts if isinstance(v, dict) and "id" in v}
        return [{"claim": c, "ok": bool(by_id.get(n, {}).get("ok")), "evidence": by_id.get(n, {}).get("evidence", error)}
                for n, c in enumerate(claims, 1)]
