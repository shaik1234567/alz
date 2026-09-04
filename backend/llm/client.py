"""
Ollama HTTP client — talks to the local Ollama server at http://localhost:11434.

Model choice: llama3.2:3b (switched from mistral:7b-instruct-q4_K_M 2026-08-27)
  - ~2.0 GB on disk, ~2.5 GB RAM during inference
  - No GPU required

Why llama3.2:3b over mistral:7b-instruct-q4_K_M (the prior default):
  - The original comment here claimed "Llama-3.2-3B: too small for nuanced
    clinical prose" -- that claim was never actually benchmarked. It was
    tested empirically (see llm_eval/, 60+40 generations across 3 fixed
    scenarios with known ground truth, scored for a 5-item accuracy
    checklist, hallucination, and semantic consistency):
      - Both models: 100% accuracy, 0% hallucination once the caretaker-
        recommendation guardrail (clinical_narrator.py) was added.
      - llama3.2:3b got the caretaker fact right unassisted on 60/60 test
        runs (0 guardrail activations); mistral needed the guardrail on
        3/20 in the same test.
      - llama3.2:3b averaged ~14-15s/generation on this CPU-only machine
        vs. mistral's ~24-28s -- roughly 40-50% faster, with no observed
        quality cost on either the simplest or the most complex scenario.
  - Mistral 7B remains pulled locally and is a one-line change back
    (DEFAULT_MODEL below, or OLLAMA_MODEL in .env) if a future prompt or
    use case needs its extra capacity.
"""

import json
import urllib.request
import urllib.error
from typing import Iterator, Optional


OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL   = "llama3.2:3b"


class OllamaClient:
    """
    Lightweight Ollama client that uses only the standard library (no httpx/requests).
    This avoids any async dependency conflicts with FastAPI.
    """

    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = DEFAULT_MODEL):
        self.base_url = base_url.rstrip("/")
        self.model    = model

    # ── Health check ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Returns True if Ollama server is running and reachable."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status == 200
        except Exception:
            return False

    def model_is_pulled(self) -> bool:
        """Returns True if the target model has already been pulled."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            # Match on prefix — "mistral:7b-instruct-q4_K_M" or just "mistral"
            return any(self.model.split(":")[0] in m for m in models)
        except Exception:
            return False

    def pull_model(self) -> None:
        """
        Pull the model from Ollama registry if not already downloaded.
        Streams progress to stdout.
        """
        print(f"Pulling model {self.model} from Ollama registry ...")
        print("(This downloads ~4.1 GB — only needed once)\n")

        payload = json.dumps({"name": self.model}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/pull",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for line in resp:
                    obj = json.loads(line.decode())
                    status = obj.get("status", "")
                    if "digest" in obj:
                        print(f"\r  {status} {obj.get('completed',0)}/{obj.get('total',0)} bytes", end="")
                    else:
                        print(f"  {status}")
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not pull model from Ollama. "
                f"Make sure Ollama is running: {e}"
            )
        print("\nModel ready.")

    # ── Inference ─────────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> str:
        """
        Send a prompt to the model and return the full response string.

        temperature: 0.1–0.3 for clinical text (low hallucination)
        max_tokens:  keep short for summaries; longer for QA answers
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps({
            "model":   self.model,
            "messages": messages,
            "stream":  stream,
            "options": {
                "temperature":   temperature,
                "num_predict":   max_tokens,
                "top_p":         0.9,
                "repeat_penalty": 1.1,
            },
        }).encode()

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if stream:
                    return self._collect_stream(resp)
                else:
                    data = json.loads(resp.read())
                    return data["message"]["content"].strip()
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama request failed. Is Ollama running on {self.base_url}? Error: {e}"
            )

    def generate_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        """
        Generator that yields text tokens as they stream from the model.
        Use this for the SSE endpoint so the frontend sees text appear in real-time.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps({
            "model":    self.model,
            "messages": messages,
            "stream":   True,
            "options":  {
                "temperature":   temperature,
                "num_predict":   max_tokens,
                "top_p":         0.9,
                "repeat_penalty": 1.1,
            },
        }).encode()

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        token = obj.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if obj.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except urllib.error.URLError as e:
            yield f"\n[LLM unavailable: {e}]"

    def _collect_stream(self, resp) -> str:
        """Collect all tokens from a streaming response into a single string."""
        parts = []
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                token = obj.get("message", {}).get("content", "")
                if token:
                    parts.append(token)
                if obj.get("done"):
                    break
            except json.JSONDecodeError:
                continue
        return "".join(parts).strip()
