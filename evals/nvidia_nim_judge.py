import json
import os
from typing import Any, Type, TypeVar

from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel
from app.core.config import get_settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)
settings = get_settings()

NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


class NvidiaNimJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str = DEFAULT_NIM_MODEL,
        api_key=settings.NVIDIA_API_KEY,
        base_url: str = NVIDIA_NIM_BASE_URL,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model
        resolved_key = api_key
        if not resolved_key:
            raise ValueError("NVIDIA_API_KEY is not set.")
        self._client = OpenAI(api_key=resolved_key, base_url=base_url)
        self._async_client = AsyncOpenAI(api_key=resolved_key, base_url=base_url)
        self.temperature = temperature
        super().__init__(model_name=model)

    def load_model(self) -> OpenAI:
        return self._client

    def get_model_name(self) -> str:
        return self.model_name

    @staticmethod
    def _parse_schema(raw_text: str, schema: Type[SchemaT]) -> SchemaT:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.startswith("```")]
            cleaned = "\n".join(lines).strip()
        return schema.model_validate(json.loads(cleaned))

    def _schema_messages(self, prompt: str, schema: Type[SchemaT]) -> list[dict]:
        schema_hint = json.dumps(schema.model_json_schema())
        return [
            {
                "role": "user",
                "content": (
                    f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                    f"{schema_hint}"
                ),
            }
        ]

    def generate(self, prompt: str, schema: Type[SchemaT] | None = None) -> Any:
        if schema is not None:
            try:
                parsed = self._client.beta.chat.completions.parse(
                    model=self.model_name,
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=schema,
                )
                msg = parsed.choices[0].message
                if msg.parsed is not None:
                    return msg.parsed
                return self._parse_schema(msg.content or "{}", schema)
            except Exception:
                resp = self._client.chat.completions.create(
                    model=self.model_name,
                    temperature=self.temperature,
                    messages=self._schema_messages(prompt, schema),
                )
                return self._parse_schema(
                    resp.choices[0].message.content or "{}", schema
                )

        resp = self._client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""

    async def a_generate(self, prompt: str, schema: Type[SchemaT] | None = None) -> Any:
        if schema is not None:
            try:
                parsed = await self._async_client.beta.chat.completions.parse(
                    model=self.model_name,
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=schema,
                )
                msg = parsed.choices[0].message
                if msg.parsed is not None:
                    return msg.parsed
                return self._parse_schema(msg.content or "{}", schema)
            except Exception:
                resp = await self._async_client.chat.completions.create(
                    model=self.model_name,
                    temperature=self.temperature,
                    messages=self._schema_messages(prompt, schema),
                )
                return self._parse_schema(
                    resp.choices[0].message.content or "{}", schema
                )

        resp = await self._async_client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
