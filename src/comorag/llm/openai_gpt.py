import functools
import hashlib
import json
import logging
import os
import sqlite3
import time
from copy import deepcopy
from datetime import datetime
from typing import List, Tuple

import httpx
from filelock import FileLock
from packaging import version
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from ..utils.config_utils import BaseConfig
from ..utils.llm_utils import (
    TextChatMessage
)

from .base import BaseLLM, LLMConfig

logger = logging.getLogger(__name__)


def cache_response(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        # get messages from args or kwargs
        if args:
            messages = args[0]
        else:
            messages = kwargs.get("messages")
        if messages is None:
            raise ValueError("Missing required 'messages' parameter for caching.")

        # get model, seed and temperature from kwargs or self.llm_config.generate_params
        gen_params = getattr(self, "llm_config", {}).generate_params if hasattr(self, "llm_config") else {}
        model = kwargs.get("model", gen_params.get("model"))
        seed = kwargs.get("seed", gen_params.get("seed"))
        temperature = kwargs.get("temperature", gen_params.get("temperature"))

        # build key data, convert to JSON string and hash to generate key_hash
        key_data = {
            "messages": messages,  # messages requires JSON serializable
            "model": model,
            "seed": seed,
            "temperature": temperature,
        }
        key_str = json.dumps(key_data, sort_keys=True, default=str)
        key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()

        # the file name of lock, ensure mutual exclusion when accessing concurrently
        lock_file = self.cache_file_name + ".lock"

        # Try to read from SQLite cache
        with FileLock(lock_file):
            conn = sqlite3.connect(self.cache_file_name)
            c = conn.cursor()
            # if the table does not exist, create it
            c.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    message TEXT,
                    metadata TEXT
                )
            """)
            conn.commit()  # commit to save the table creation
            c.execute("SELECT message, metadata FROM cache WHERE key = ?", (key_hash,))
            row = c.fetchone()
            conn.close()
            if row is not None:
                message, metadata_str = row
                metadata = json.loads(metadata_str)
                # return cached result and mark as hit
                return message, metadata, True

        # if cache miss, call the original function to get the result
        result = func(self, *args, **kwargs)
        message, metadata = result

        # insert new result into cache
        with FileLock(lock_file):
            conn = sqlite3.connect(self.cache_file_name)
            c = conn.cursor()
            # make sure the table exists again (if it doesn't exist, it would be created)
            c.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    message TEXT,
                    metadata TEXT
                )
            """)
            metadata_str = json.dumps(metadata)
            c.execute("INSERT OR REPLACE INTO cache (key, message, metadata) VALUES (?, ?, ?)",
                      (key_hash, message, metadata_str))
            conn.commit()
            conn.close()

        return message, metadata, False

    return wrapper


def dynamic_retry_decorator(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        max_retries = getattr(self, "max_retries", 5)
        dynamic_retry = retry(
            retry=retry_if_exception(_is_retryable_llm_error),
            stop=stop_after_attempt(max_retries),
            wait=wait_random_exponential(min=2, max=20),
            reraise=True,
        )
        decorated_func = dynamic_retry(func)
        return decorated_func(self, *args, **kwargs)
    return wrapper


def _is_retryable_llm_error(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return isinstance(exc, httpx.RequestError)


def chat_completions_url(base_url: str) -> str:
    normalized = (base_url or "").rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


class CacheOpenAI(BaseLLM):
    """Qwen LLM implementation adapted from OpenAI style."""

    @classmethod
    def from_experiment_config(cls, global_config: BaseConfig) -> "CacheOpenAI":
        config_dict = global_config.__dict__
        config_dict['max_retries'] = global_config.max_retry_attempts
        cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        return cls(cache_dir=cache_dir, global_config=global_config)

    def __init__(self, cache_dir, global_config, cache_filename: str = None,
                 high_throughput: bool = True,
                 **kwargs) -> None:

        super().__init__()
        self.cache_dir = cache_dir
        self.global_config = global_config

        self.llm_name = global_config.llm_name
        self.llm_base_url = global_config.llm_base_url

        os.makedirs(self.cache_dir, exist_ok=True)
        if cache_filename is None:
            cache_filename = f"{self.llm_name.replace('/', '_')}_cache.sqlite"
        self.cache_file_name = os.path.join(self.cache_dir, cache_filename)

        self._init_llm_config()
        self.high_throughput = high_throughput
        if high_throughput:
            self.http_client = self._new_http_client()
        else:
            self.http_client = self._new_http_client()

        self.max_retries = kwargs.get("max_retries", global_config.max_retry_attempts)

    def _new_http_client(self):
        timeout = httpx.Timeout(5*60, read=5*60)
        if self.high_throughput:
            limits = httpx.Limits(max_connections=32, max_keepalive_connections=0)
            return httpx.Client(base_url=self.llm_base_url, limits=limits, timeout=timeout, trust_env=False)
        return httpx.Client(base_url=self.llm_base_url, timeout=timeout, trust_env=False)

    def _message_summary(self, messages):
        summary = []
        for index, message in enumerate(messages):
            content = message.get("content", "") if isinstance(message, dict) else str(message)
            content_text = str(content)
            summary.append({
                "index": index,
                "role": message.get("role") if isinstance(message, dict) else None,
                "chars": len(content_text),
                "sha256_12": hashlib.sha256(content_text.encode("utf-8")).hexdigest()[:12],
                "head": content_text[:300],
                "tail": content_text[-300:] if len(content_text) > 300 else "",
            })
        return summary

    def _write_debug_record(self, payload, headers, response=None, exc=None, elapsed_seconds=None):
        debug_dir = os.path.join(self.cache_dir, "debug_llm_requests")
        os.makedirs(debug_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        status = response.status_code if response is not None else "request_error"
        debug_path = os.path.join(debug_dir, f"chat_completion_{timestamp}_{status}.json")
        payload_path = os.path.join(debug_dir, f"chat_completion_{timestamp}_{status}_payload.json")
        curl_path = os.path.join(debug_dir, f"chat_completion_{timestamp}_{status}_curl.txt")

        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            safe_headers["Authorization"] = "Bearer <redacted>"

        response_data = None
        if response is not None:
            response_data = {
                "status_code": response.status_code,
                "reason_phrase": response.reason_phrase,
                "headers": dict(response.headers),
                "text": response.text,
            }

        record = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "url": chat_completions_url(self.llm_base_url),
            "base_url": self.llm_base_url,
            "elapsed_seconds": elapsed_seconds,
            "exception_type": type(exc).__name__ if exc is not None else None,
            "exception": str(exc) if exc is not None else None,
            "request": {
                "headers": safe_headers,
                "payload": payload,
                "payload_chars": len(json.dumps(payload, ensure_ascii=False, default=str)),
                "messages_chars": len(json.dumps(payload.get("messages", []), ensure_ascii=False, default=str)),
                "messages_summary": self._message_summary(payload.get("messages", [])),
            },
            "response": response_data,
            "replay_payload_path": payload_path,
            "replay_curl_path": curl_path,
        }

        with open(debug_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2, default=str)
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

        curl_command = (
            f'curl.exe -i -X POST "{chat_completions_url(self.llm_base_url)}" '
            f'-H "Content-Type: application/json" '
            f'-H "Authorization: Bearer {self.global_config.llm_api_key}" '
            f'--data-binary "@{payload_path}"'
        )
        with open(curl_path, "w", encoding="utf-8") as f:
            f.write(curl_command + "\n")

        return debug_path, payload_path, curl_path

    def _init_llm_config(self) -> None:
        config_dict = self.global_config.__dict__

        config_dict['llm_name'] = self.global_config.llm_name
        config_dict['llm_base_url'] = self.global_config.llm_base_url
        config_dict['generate_params'] = {
            "model": self.global_config.llm_name,
            "max_completion_tokens": config_dict.get("max_new_tokens", 400),
            "n": config_dict.get("num_gen_choices", 1),
            "seed": config_dict.get("seed", 0),
            "temperature": config_dict.get("temperature", 0.0),
        }

        self.llm_config = LLMConfig.from_dict(config_dict=config_dict)

    @cache_response
    @dynamic_retry_decorator
    def infer(
        self,
        messages: List[TextChatMessage],
        **kwargs
    ) -> Tuple[List[TextChatMessage], dict]:
        params = deepcopy(self.llm_config.generate_params)
        if kwargs:
            params.update(kwargs)

        # 构造Qwen接口请求体，假设格式类似OpenAI
        # payload = {
        #     "model": self.llm_name,
        #     "messages": [m.to_dict() if hasattr(m, "to_dict") else m for m in messages],
        #     # 根据Qwen接口文档可添加其他必要参数
        # }
        payload = {
            "model": self.llm_name,
            "messages": [m.to_dict() if hasattr(m, "to_dict") else m for m in messages],
            "temperature": params.get("temperature", 0.7),
            "max_tokens": params.get("max_tokens", params.get("max_completion_tokens", 512)),
        }
        if "qwen" in self.llm_name.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {
            "Authorization": f"Bearer {self.global_config.llm_api_key}",
            "Content-Type": "application/json",
            "Accept": "*/*",
            "Connection": "close",
            "User-Agent": "curl/8.0.0",
        }

        logger.info(
            "LLM request start: model=%s max_tokens=%s temperature=%s message_summary=%s",
            payload.get("model"),
            payload.get("max_tokens"),
            payload.get("temperature"),
            [
                {
                    "role": item["role"],
                    "chars": item["chars"],
                    "sha256_12": item["sha256_12"],
                }
                for item in self._message_summary(payload["messages"])
            ],
        )

        started = time.perf_counter()
        try:
            response = httpx.post(
                chat_completions_url(self.llm_base_url),
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(5*60, read=5*60),
                trust_env=False,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            elapsed = time.perf_counter() - started
            self._reset_http_client()
            messages_text = json.dumps(payload["messages"], ensure_ascii=False, default=str)
            dump_path = os.path.join(self.cache_dir, "last_failed_llm_payload.json")
            try:
                with open(dump_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
            except OSError:
                dump_path = "<failed to write>"
            debug_path, payload_path, curl_path = self._write_debug_record(
                payload=payload,
                headers=headers,
                response=exc.response,
                exc=exc,
                elapsed_seconds=elapsed,
            )
            logger.error(
                "LLM request failed: status=%s model=%s prompt_chars=%s max_tokens=%s elapsed=%.2fs payload=%s debug=%s replay_payload=%s replay_curl=%s response_headers=%s response=%s",
                exc.response.status_code,
                self.llm_name,
                len(messages_text),
                payload.get("max_tokens"),
                elapsed,
                dump_path,
                debug_path,
                payload_path,
                curl_path,
                dict(exc.response.headers),
                exc.response.text[:2000],
            )
            raise
        except httpx.RequestError as exc:
            elapsed = time.perf_counter() - started
            self._reset_http_client()
            debug_path, payload_path, curl_path = self._write_debug_record(
                payload=payload,
                headers=headers,
                response=None,
                exc=exc,
                elapsed_seconds=elapsed,
            )
            logger.error(
                "LLM request error: type=%s model=%s max_tokens=%s elapsed=%.2fs debug=%s replay_payload=%s replay_curl=%s error=%s",
                type(exc).__name__,
                self.llm_name,
                payload.get("max_tokens"),
                elapsed,
                debug_path,
                payload_path,
                curl_path,
                exc,
            )
            raise
        finally:
            cooldown = getattr(self.global_config, "llm_request_cooldown_seconds", 0)
            if cooldown:
                time.sleep(cooldown)
        data = response.json()

        response_message = data["choices"][0]["message"]["content"]
        metadata = {
            "prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0),
            "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
            "finish_reason": data["choices"][0].get("finish_reason", None),
        }

        return response_message, metadata

    def _reset_http_client(self):
        try:
            self.http_client.close()
        except Exception:
            pass
        self.http_client = self._new_http_client()
