import logging
from typing import Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = 'openai'

from .base import BaseClient


logger = logging.getLogger(__name__)

class LocalClient(BaseClient):

    ClientClass = OpenAI

    def __init__(
        self,
        model: str,
        temperature: float = 1.0,
        max_parallel_requests: int = 6,
        reasoning_effort: str = 'medium',
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        super().__init__(model, temperature, max_parallel_requests=max_parallel_requests)
        self.reasoning_effort = reasoning_effort

        if isinstance(self.ClientClass, str):
            logger.fatal(f"Package `{self.ClientClass}` is required")
            exit(-1)
        assert base_url, "Please set base_url in cfg/llm_client/gpt_oss.yaml"
        logger.info(f"Reasoning effort set to: {self.reasoning_effort}")
        self.client = self.ClientClass(api_key=api_key, base_url=base_url)

    def _chat_completion_api(self, messages: list[dict], temperature: float, n: int = 1):
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, reasoning_effort=self.reasoning_effort, n=n, stream=False,
        )
        return response.choices
