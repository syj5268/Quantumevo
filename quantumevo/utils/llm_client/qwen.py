from __future__ import annotations

import logging
import concurrent
import os
import time
from typing import Optional
from random import random

try:
    from openai import OpenAI
except ImportError:
    OpenAI = 'openai'

logger = logging.getLogger(__name__)

class QwenClient(object):

    ClientClass = OpenAI

    def __init__(
        self,
        model: str = "qwen",
        temperature: float = 1.0,
        max_parallel_requests: int = 1,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        max_api_retries: int = 8,
        retry_initial_delay: float = 2.0,
        retry_max_delay: float = 30.0,
        request_timeout: float = 120.0,
        client_max_retries: int = 0,
        enable_thinking: Optional[bool] = None,
        thinking_budget: Optional[int] = None,
    ) -> None:
        if api_key is None:
            api_key = os.getenv("QWEN_API_KEY", None)
            assert api_key, "Please set QWEN_API_KEY environment variable"
        assert base_url, "Please set base_url in cfg/llm_client/qwen.yaml"

        if isinstance(self.ClientClass, str):
            logger.fatal(f"Package `{self.ClientClass}` is required")
            exit(-1)

        self.model = model
        self.temperature = temperature
        self.max_parallel_requests = max(1, int(max_parallel_requests))
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.max_api_retries = max(1, int(max_api_retries))
        self.retry_initial_delay = max(0.0, float(retry_initial_delay))
        self.retry_max_delay = max(self.retry_initial_delay, float(retry_max_delay))
        self.client = self.ClientClass(
            api_key=api_key,
            base_url=base_url,
            timeout=request_timeout,
            max_retries=client_max_retries,
        )

    def chat_completion(self, n: int, messages: list[dict], temperature: Optional[float] = None) -> list[dict]:
        temperature = temperature or self.temperature
        time.sleep(random())
        response_cur = None
        for attempt in range(self.max_api_retries):
            try:
                response_cur = self._chat_completion_api(messages, temperature, n)
            except Exception as e:
                logger.exception(e)
                logger.info(f"Qwen attempt {attempt+1} failed with error: {e}")
                delay = min(self.retry_max_delay, self.retry_initial_delay * (2 ** min(attempt, 6)))
                time.sleep(delay + random())
            else:
                break
        if response_cur is None:
            logger.info("Qwen request terminated due to too many failed attempts!")
            exit()
        return response_cur

    def multi_chat_completion(self, messages_list: list[list[dict]], n: int = 1, temperature: Optional[float] = None):
        assert isinstance(messages_list, list), "messages_list should be a list."
        if not isinstance(messages_list[0], list):
            messages_list = [messages_list]

        if len(messages_list) > 1:
            assert n == 1, "Currently, only n=1 is supported for multi-chat completion."

        if "gpt" not in self.model:
            messages_list *= n
            n = 1
        elif len(messages_list) == 1 and n > self.max_parallel_requests:
            contents: list[str] = []
            remaining = n
            while remaining > 0:
                chunk_n = min(self.max_parallel_requests, remaining)
                choice = self.chat_completion(
                    n=chunk_n,
                    messages=messages_list[0],
                    temperature=temperature,
                )
                for c in choice:
                    contents.append(c.message.content)
                remaining -= chunk_n
            return contents

        contents: list[str] = []
        for start in range(0, len(messages_list), self.max_parallel_requests):
            batch = messages_list[start:start + self.max_parallel_requests]
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self.max_parallel_requests, len(batch))
            ) as executor:
                args = [dict(n=n, messages=messages, temperature=temperature) for messages in batch]
                choices = executor.map(lambda p: self.chat_completion(**p), args)

                for choice in choices:
                    for c in choice:
                        contents.append(c.message.content)
        return contents

    def _chat_completion_api(self, messages: list[dict], temperature: float, n: int = 1):
        extra_body = {}
        if self.enable_thinking is not None:
            extra_body["enable_thinking"] = self.enable_thinking
        if self.thinking_budget is not None:
            extra_body["thinking_budget"] = self.thinking_budget

        request_kwargs = {}
        if extra_body:
            request_kwargs["extra_body"] = extra_body

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            n=n,
            stream=False,
            max_tokens=self.max_tokens,
            **request_kwargs,
        )
        return response.choices
