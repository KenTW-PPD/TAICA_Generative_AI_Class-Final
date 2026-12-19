import asyncio
import json
from functools import wraps
from typing import Any
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

from config import JSON_RETRIES, CLIENT_MAX_TOKENS, llm_extra_body

class OllamaNoThinkClient(OpenAIGenericClient):
    """關閉推理分流、設定較寬裕的 num_ctx，對偶發 JSON 格式錯誤做輕量重試，加入規則讓Grahpiti抽出的內容錯誤率降低"""

    def __init__(self, *args: Any, json_retries: int = JSON_RETRIES, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.json_retries = json_retries

    LANG_RULE = (
        "\n\n重要：所有抽取出的實體名稱與事實（fact）必須是繁體中文，"
        "但專有名詞或人名可使用原文。"
        "輸入是繁體中文就一律用繁體中文，不得翻譯成英文或簡體中文。"
        "關係類型（relation_type）等欄位仍維持原本要求的英文大寫格式。"
        "日期與時間（例如 2026-12-19）不要抽取成實體，只能寫在事實（fact）的文字裡。"
    )
    
    async def _generate_response(
        self,
        messages: list[dict[str, Any]],
        response_model: Any = None,
        max_tokens: int | None = None,
        model_size: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        
        patched = []
        for m in messages:
            role = m["role"] if isinstance(m, dict) else m.role
            if role == "system":
                if isinstance(m, dict):
                    m = {**m, "content": m["content"] + self.LANG_RULE}
                else:
                    m = m.model_copy(update={"content": m.content + self.LANG_RULE})
            patched.append(m)
        messages = patched

        orig_create = self.client.chat.completions.create

        @wraps(orig_create)
        async def _create_with_options(*args: Any, **create_kwargs: Any) -> Any:
            extra_body = dict(create_kwargs.pop("extra_body", None) or {})
            for key, value in llm_extra_body().items():
                if key == "options":
                    options = dict(extra_body.get("options") or {})
                    for k, v in value.items():
                        options.setdefault(k, v)
                    extra_body["options"] = options
                else:
                    extra_body.setdefault(key, value)
            create_kwargs["extra_body"] = extra_body
            return await orig_create(*args, **create_kwargs)

        last_err: Exception | None = None
        for attempt in range(self.json_retries + 1):
            self.client.chat.completions.create = _create_with_options  # type: ignore[method-assign]
            try:
                return await super()._generate_response(
                    messages=messages,
                    response_model=response_model,
                    max_tokens=max_tokens or CLIENT_MAX_TOKENS,
                    model_size=model_size,
                    **kwargs,
                )
            except json.JSONDecodeError as exc:
                last_err = exc
                if attempt < self.json_retries:
                    await asyncio.sleep(0.3)
                    continue
                raise
            finally:
                self.client.chat.completions.create = orig_create  # type: ignore[method-assign]

        if last_err is not None:
            raise last_err
        raise RuntimeError("Unexpected state in OllamaNoThinkClient._generate_response")