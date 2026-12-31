import os
import json

from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from app.core.config import get_settings

settings = get_settings()


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.llm = ChatGroq(
            model=settings.GROQ_MODEL_EVALS,
            temperature=settings.TEMPERATURE,
            api_key=(settings.GROQ_API_KEY)rintrint(context, "\n")rint(context, "\n"),
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    def load_model(self):
        return self.llm

    def generate(self, prompt: str, schema=None):

        response = self.load_model().invoke(prompt)
        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )

        if schema:
            data = json.loads(content)

            # Validate and return the expected Pydantic object
            return schema.model_validate(data)

        return content

    async def a_generate(self, prompt: str, schema=None):

        response = await self.load_model().ainvoke(prompt)
        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )

        if schema:
            data = json.loads(content)
            return schema.model_validate(data)

        return content

    def get_model_name(self):
        return settings.GROQ_MODEL_EVALS
