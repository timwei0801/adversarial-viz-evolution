"""vLLM LLM 客戶端

透過 OpenAI 相容 API 連接 vLLM server，支援：
- 結構化 JSON 輸出（guided_json）
- LoRA adapter 動態切換（透過 server 重啟 + --lora-modules）
- 多 adapter 管理（red-agent / blue-agent）

Issue #49: 從 Ollama 遷移至 vLLM，消除 GGUF 量化導致的 JSON 崩壞問題。
"""

import asyncio
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional, Union
from urllib.parse import urlparse

import httpx
from loguru import logger
from PIL import Image
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .base import LLMInterface, LLMResponse
from .config import get_llm_settings


class VLLMClient(LLMInterface):
    """vLLM OpenAI-compatible API 客戶端

    透過 vLLM 內建的 OpenAI 相容 API 進行推理。
    支援 guided_json 結構化輸出和 LoRA adapter 動態切換。

    LoRA adapter registry is class-level (`_shared_adapters`) so that
    multiple VLLMClient instances (typically one for Red and one for Blue
    sharing the same vLLM server on a single port) see the same registered
    adapters. Without this, a Red-triggered restart would rebuild
    --lora-modules from Red's local list and silently drop Blue's adapter
    (and vice versa). See tests/llm/test_vllm_client_shared_state.py.
    """

    # Class-level shared adapter registry. All instances see and mutate the
    # same dict. Each VLLMClient instance exposes it via `self._adapters`
    # (a property below) so existing code that mutates `self._adapters`
    # transparently writes to the class dict.
    _shared_adapters: Dict[str, str] = {}

    # Adapter name pattern: <series>-v<N> where N is one or more digits.
    # Examples: red-agent-evolved-v3, blue-agent-v12.
    _ADAPTER_VERSION_RE = re.compile(r"^(.+-v)(\d+)$")

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        super().__init__()

        settings = get_llm_settings()

        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.model = model or settings.vllm_model
        self.timeout = timeout or settings.vllm_timeout
        self._settings = settings

        logger.debug(
            f"Initialized VLLMClient: base_url={self.base_url}, " f"model={self.model}"
        )

    @property
    def _adapters(self) -> Dict[str, str]:
        """Instance-level alias for the class-shared adapter registry.

        Existing code mutates `self._adapters[name] = path` and iterates
        `self._adapters`. Routing it through the class dict means all
        VLLMClient instances see each other's adapters automatically.
        """
        return type(self)._shared_adapters

    def get_registered_adapters(self) -> Dict[str, str]:
        """Return a snapshot copy of the shared adapter registry."""
        return dict(self._shared_adapters)

    @property
    def provider_name(self) -> str:
        return "vllm"

    @property
    def default_model(self) -> str:
        return self.model

    @property
    def supports_vision(self) -> bool:
        return True

    async def register_adapter(self, name: str, adapter_path: str) -> None:
        """註冊 LoRA adapter 並重啟 vLLM server 以載入。

        由於當前 vLLM 版本不支援動態 LoRA 載入 API，
        透過重啟 server 並加上 --lora-modules 參數來載入 adapter。

        Args:
            name: Adapter 識別名稱（如 "blue-agent-evolved-v1"）
            adapter_path: Adapter 權重目錄路徑
        """
        adapter_path = str(Path(adapter_path).resolve())

        self._shared_adapters[name] = adapter_path
        logger.info(f"Registered adapter: {name} -> {adapter_path}")

        # exp6sysopt fix: clear older versions of the same -vN series.
        # vLLM CLI flags grow unbounded across many LoRA finetune rounds;
        # old versions waste GPU memory and confuse downstream tools.
        # The regex-based pruner is robust against substring false matches
        # (e.g. "red-version-v1" no longer collides with "red-v1").
        self._prune_old_adapters()

        # Restart vLLM server with all registered adapters
        await self._restart_vllm_with_adapters()

    @classmethod
    def _prune_old_adapters(cls) -> None:
        """Drop all but the highest -vN per series in the shared registry.

        A "series" is the part before -v<N>. Entries that do not match
        the <series>-v<digits> pattern are left untouched.
        """
        latest_per_series: Dict[str, int] = {}
        for name in cls._shared_adapters:
            m = cls._ADAPTER_VERSION_RE.match(name)
            if not m:
                continue
            series = m.group(1)  # e.g. "red-agent-evolved-v"
            n = int(m.group(2))
            if series not in latest_per_series or n > latest_per_series[series]:
                latest_per_series[series] = n

        to_delete = []
        for name in cls._shared_adapters:
            m = cls._ADAPTER_VERSION_RE.match(name)
            if not m:
                continue
            series = m.group(1)
            n = int(m.group(2))
            if n < latest_per_series.get(series, n):
                to_delete.append(name)

        for name in to_delete:
            logger.info(f"Pruning stale adapter from shared registry: {name}")
            del cls._shared_adapters[name]

    @classmethod
    def _prune_missing_paths(cls) -> None:
        """Drop adapter entries whose path is no longer present on disk."""
        to_delete = [
            name
            for name, path in cls._shared_adapters.items()
            if not Path(path).exists()
        ]
        for name in to_delete:
            logger.info(f"Pruning missing-path adapter: {name}")
            del cls._shared_adapters[name]

    async def _restart_vllm_with_adapters(self) -> None:
        """重啟 vLLM server，載入所有已註冊的 LoRA adapter。

        Steps:
        1. 找到並終止現有的 vLLM server 進程
        2. 用 --lora-modules 參數重啟 server
        3. 等待 health check 通過
        """
        parsed = urlparse(self.base_url)
        port = str(parsed.port or 8001)

        # Step 1: Find and kill existing vLLM server (including all child processes)
        logger.info(
            f"Restarting vLLM server on port {port} with {len(self._adapters)} adapter(s)..."
        )
        try:
            # Find vLLM server PID by port
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.stdout.strip():
                pids = result.stdout.strip().split("\n")
                for pid in pids:
                    pid = pid.strip()
                    if pid:
                        logger.info(f"Killing vLLM server process group PID={pid}")
                        try:
                            # Kill the entire process group to catch all subprocesses
                            # (vLLM spawns EngineCore_DP0 worker which holds GPU memory)
                            pgid = os.getpgid(int(pid))
                            os.killpg(pgid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                # Wait for graceful shutdown
                time.sleep(5)
                # Force kill any survivors
                for pid in pids:
                    pid = pid.strip()
                    if pid:
                        try:
                            pgid = os.getpgid(int(pid))
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                time.sleep(3)
        except Exception as e:
            logger.warning(f"Error stopping vLLM server: {e}")

        # Step 1.5: Also kill any orphan vLLM processes (defensive)
        # These can survive if a previous restart didn't clean up properly
        try:
            ps_result = subprocess.run(
                ["pgrep", "-f", "vllm.entrypoints.openai.api_server"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if ps_result.stdout.strip():
                orphan_pids = ps_result.stdout.strip().split("\n")
                for pid in orphan_pids:
                    pid = pid.strip()
                    if pid:
                        try:
                            logger.info(f"Killing orphan vLLM process PID={pid}")
                            os.kill(int(pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                time.sleep(2)
        except Exception as e:
            logger.warning(f"Error checking orphan processes: {e}")

        # Step 1.7: Wait for GPU memory to be actually released before starting new server
        # vLLM EngineCore can hold GPU memory for several seconds after process death
        settings = get_llm_settings()
        gpu_id = settings.vllm_gpu_id
        min_free = settings.vllm_min_gpu_free_mb

        gpu_wait_start = time.time()
        gpu_wait_max = 60  # 1 minute max
        while time.time() - gpu_wait_start < gpu_wait_max:
            try:
                gpu_result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                        "-i",
                        gpu_id,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                free_mb = int(gpu_result.stdout.strip())
                if free_mb >= min_free:
                    logger.info(
                        f"GPU {gpu_id} has {free_mb} MiB free, starting new vLLM server"
                    )
                    break
                logger.info(
                    f"GPU {gpu_id} only has {free_mb} MiB free, waiting for memory release..."
                )
                time.sleep(3)
            except Exception as e:
                logger.warning(f"Error checking GPU memory: {e}")
                time.sleep(3)
        else:
            logger.warning(
                f"GPU memory did not fully release after {gpu_wait_max}s, "
                "proceeding anyway (may OOM)"
            )

        # Step 2: Build startup command with --lora-modules
        # Find the Python that has vllm installed (may differ from sys.executable)
        python_exe = self._find_vllm_python()
        base_model = settings.vllm_model

        cmd = [
            python_exe,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            base_model,
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            str(settings.vllm_gpu_memory_utilization),
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--max-loras",
            "2",  # was 4; we only ever serve Red + Blue concurrently. Halving the slot reservation frees ~2 GiB for KV cache, mitigating fragmentation crash seen in v8d full ep2 (2026-05-08).
            "--port",
            port,
            "--dtype",
            "bfloat16",
        ]

        if settings.vllm_max_model_len is not None:
            cmd.extend(["--max-model-len", str(settings.vllm_max_model_len)])

        if settings.vllm_enable_tower_connector_lora:
            cmd.append("--enable-tower-connector-lora")

        if settings.vllm_mm_limit_per_prompt:
            cmd.extend(["--limit-mm-per-prompt", settings.vllm_mm_limit_per_prompt])

        # Add all registered adapters as --lora-modules
        if self._adapters:
            lora_modules = []
            for adapter_name, adapter_path in self._adapters.items():
                lora_modules.append(f"{adapter_name}={adapter_path}")
            cmd.extend(["--lora-modules", *lora_modules])

        # Step 3: Start new server
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = settings.vllm_gpu_id

        # Inject sitecustomize patch for transformers 5.x compat (if configured)
        if settings.vllm_compat_patch_dir:
            patch_dir = str(Path(settings.vllm_compat_patch_dir).resolve())
            existing_pypath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{patch_dir}:{existing_pypath}" if existing_pypath else patch_dir
            )

        logger.info(f"Starting vLLM server: {' '.join(cmd)}")
        log_path = Path("logs/vllm_server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "a")

        subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Step 4: Wait for server to come back up
        logger.info("Waiting for vLLM server to start...")
        max_wait = 300  # 5 minutes max
        start_time = time.time()
        while time.time() - start_time < max_wait:
            if await self.health_check():
                elapsed = time.time() - start_time
                logger.info(f"vLLM server restarted successfully in {elapsed:.1f}s")
                # Verify adapters are loaded
                models = await self.list_models()
                logger.info(f"Available models after restart: {models}")
                return
            await asyncio.sleep(3)

        raise RuntimeError(
            f"vLLM server failed to restart within {max_wait}s. "
            f"Check logs at {log_path}"
        )

    @staticmethod
    def _find_vllm_python() -> str:
        """找到安裝了 vllm 的 Python 執行檔。

        依序嘗試：
        1. sys.executable（當前進程的 Python）
        2. 已知的 conda env 路徑
        3. PATH 中的 python3
        """
        import shutil
        import sys

        candidates = [
            sys.executable,
            # Known conda env paths for this project
            "/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python",
            shutil.which("python3") or "",
            shutil.which("python") or "",
        ]

        for python_path in candidates:
            if not python_path or not Path(python_path).exists():
                continue
            try:
                result = subprocess.run(
                    [python_path, "-c", "import vllm; print('ok')"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    logger.debug(f"Found vllm Python: {python_path}")
                    return python_path
            except Exception:
                continue

        raise RuntimeError(
            "Cannot find Python with vllm installed. "
            "Tried: " + ", ".join(c for c in candidates if c)
        )

    def get_registered_adapters(self) -> dict[str, str]:
        """取得所有已註冊的 adapter。"""
        return self._adapters.copy()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"vLLM request failed, retrying... (attempt {retry_state.attempt_number})"
        ),
    )
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        guided_json: Optional[dict] = None,
        logprobs: bool = False,
        top_logprobs: int = 20,
        **kwargs,
    ) -> LLMResponse:
        """文字生成（透過 OpenAI Chat Completions API）

        Args:
            prompt: 使用者提示
            system_prompt: 系統提示（可選）
            temperature: 生成溫度（可選）
            max_tokens: 最大回應 tokens（可選）
            model: 使用的模型或 adapter 名稱（可選）
            guided_json: JSON Schema 用於結構化輸出（可選）
            logprobs: Q3 — set True to populate response.first_token_logprobs
                with {token_str: logprob} for the top-K candidates at the
                first generated position.
            top_logprobs: K for the above (default 20).
        """
        model = model or self.model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立 messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # 建立請求 payload
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        # vLLM 結構化輸出：使用 OpenAI response_format.json_schema
        if guided_json:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": guided_json,
                },
            }

        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_logprobs)

        # 發送請求
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # 解析回應
        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage", {})

        # Q3: extract first-token top-K logprobs when requested.
        first_token_lp = None
        if logprobs:
            lp_obj = choice.get("logprobs") or {}
            tokens = lp_obj.get("content") or []
            if tokens:
                top_at_0 = tokens[0].get("top_logprobs") or []
                first_token_lp = {
                    entry.get("token"): float(entry.get("logprob", 0.0))
                    for entry in top_at_0
                    if entry.get("token") is not None
                }

        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
            raw_response=data,
            first_token_logprobs=first_token_lp,
        )

        # 記錄使用量
        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            success=True,
        )

        logger.debug(
            f"vLLM generate completed: model={model}, " f"tokens={result.total_tokens}"
        )

        return result

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            f"vLLM vision request failed, retrying... (attempt {retry_state.attempt_number})"
        ),
    )
    async def generate_with_vision(
        self,
        prompt: str,
        images: list[Union[str, Path, Image.Image, bytes]],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        guided_json: Optional[dict] = None,
        logprobs: bool = False,
        top_logprobs: int = 20,
        **kwargs,
    ) -> LLMResponse:
        """視覺 + 文字生成（透過 OpenAI Chat Completions API with image_url）

        Q3 (2026-05-24): when ``logprobs=True`` the response's
        ``first_token_logprobs`` is populated with ``{token_str: logprob}``
        for the top-``top_logprobs`` candidates at the FIRST generated
        token. Used by calibrated_prob extractor to compute true Yes/No
        marginal probability instead of trusting the generated confidence
        token.
        """
        model = model or self.model
        temperature = (
            temperature
            if temperature is not None
            else self._settings.default_temperature
        )

        # 建立包含圖片的 user message content
        user_content: list[dict] = []
        for img in images:
            b64 = self.image_to_base64(img)
            media_type = self.get_image_media_type(img)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{b64}",
                    },
                }
            )
        user_content.append({"type": "text", "text": prompt})

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        if guided_json:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": guided_json,
                },
            }

        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_logprobs)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage", {})

        # Q3: extract first-token top-K logprobs when requested.
        first_token_lp = None
        if logprobs:
            lp_obj = choice.get("logprobs") or {}
            tokens = lp_obj.get("content") or []
            if tokens:
                top_at_0 = tokens[0].get("top_logprobs") or []
                first_token_lp = {
                    entry.get("token"): float(entry.get("logprob", 0.0))
                    for entry in top_at_0
                    if entry.get("token") is not None
                }

        result = LLMResponse(
            content=content,
            model=model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
            raw_response=data,
            first_token_logprobs=first_token_lp,
        )

        self.usage_stats.record_request(
            model=model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            images=len(images),
            success=True,
        )

        logger.debug(
            f"vLLM vision completed: model={model}, "
            f"images={len(images)}, tokens={result.total_tokens}"
        )

        return result

    async def generate_json(
        self,
        prompt: str,
        *,
        schema: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """生成 JSON 結構化輸出（利用 vLLM guided_json 保證格式正確）"""
        json_system = self._build_json_system_prompt(schema, system_prompt)

        response = await self.generate(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature or 0.3,
            max_tokens=max_tokens,
            model=model,
            guided_json=schema,  # vLLM server-side constraint
            **kwargs,
        )

        return self._parse_json_response(response.content)

    async def health_check(self) -> bool:
        """檢查 vLLM server 是否可用"""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/v1/models")
                return response.status_code == 200
        except Exception as e:
            logger.warning(f"vLLM health check failed: {e}")
            return False

    async def list_models(self) -> list[str]:
        """列出 vLLM server 上可用的模型（含 LoRA adapter）"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/v1/models")
                response.raise_for_status()
                data = response.json()
                return [m["id"] for m in data.get("data", [])]
        except Exception as e:
            logger.error(f"Failed to list vLLM models: {e}")
            return []


# 同步包裝器（方便非 async 環境使用）
class VLLMClientSync:
    """同步版本的 vLLM 客戶端"""

    def __init__(self, *args, **kwargs):
        self._async_client = VLLMClient(*args, **kwargs)

    @property
    def model(self) -> str:
        return self._async_client.model

    @model.setter
    def model(self, value: str) -> None:
        self._async_client.model = value

    def register_adapter(self, name: str, adapter_path: str) -> None:
        asyncio.run(self._async_client.register_adapter(name, adapter_path))

    def get_registered_adapters(self) -> dict[str, str]:
        return self._async_client.get_registered_adapters()

    def generate(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate(*args, **kwargs))

    def generate_with_vision(self, *args, **kwargs) -> LLMResponse:
        return asyncio.run(self._async_client.generate_with_vision(*args, **kwargs))

    def generate_json(self, *args, **kwargs) -> dict:
        return asyncio.run(self._async_client.generate_json(*args, **kwargs))

    def health_check(self) -> bool:
        return asyncio.run(self._async_client.health_check())

    def list_models(self) -> list[str]:
        return asyncio.run(self._async_client.list_models())

    def get_usage_stats(self) -> dict:
        return self._async_client.get_usage_stats()
