"""Optional, cached OpenAI-compatible structured interpretation and vision client."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field


class InterpretedFact(BaseModel):
    """A prose-derived business constraint that must cite an exact request quote."""

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(description="minimum_outcomes, full_block, max_placements, or unit_value")
    evidence_quote: str
    value: Optional[str] = None
    ad_id: Optional[str] = None


class InterpretationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facts: List[InterpretedFact]


class VisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: List[str]


class LLMClient:
    """Use a remote model only when enabled and credentials/model are configured."""

    def __init__(self) -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except ImportError:
            pass
        self.provider = os.getenv("LLM_PROVIDER", "openai").strip() or "openai"
        self.api_key = os.getenv("LLM_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "").strip()
        self.vision_model = os.getenv("VISION_MODEL", "").strip() or self.model
        self.base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        self.enable_llm = os.getenv("ENABLE_LLM", "false").strip().lower() == "true"
        self.enable_vision = os.getenv("ENABLE_VISION", "false").strip().lower() == "true"
        self._client = None
        self._interpret_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._vision_cache: Dict[str, List[str]] = {}
        self._model_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._status = "disabled by configuration"
        if not (self.enable_llm or self.enable_vision):
            return
        if not self.api_key:
            self._status = "not executed: LLM_API_KEY is not configured"
            return
        if not self.model and not self.vision_model:
            self._status = "not executed: no LLM_MODEL or VISION_MODEL configured"
            return
        if self.provider != "openai":
            self._status = f"not executed: unsupported provider {self.provider!r}"
            return
        try:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=30.0,
                max_retries=2,
            )
            self._status = "configured; no calls yet"
        except ImportError:
            self._status = "not executed: OpenAI SDK is not installed"

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @property
    def vision_enabled(self) -> bool:
        return self.enabled and self.enable_vision and bool(self.vision_model)

    @property
    def usage_report(self) -> Dict[str, Any]:
        """Return observed API usage only; pricing is not guessed."""
        return {
            "provider": self.provider if self._model_calls else None,
            "model": self.model or self.vision_model if self._model_calls else None,
            "model_calls": self._model_calls,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "estimated_cost_usd": None,
            "status": self._status,
        }

    def interpret_constraints(
        self, question: str, known_ad_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Ask for only prose constraints, then validate structure and request quotes."""
        if not self.enabled or not self.enable_llm or not self.model:
            return []
        key = hashlib.sha256(
            (question + "\0" + "\0".join(sorted(known_ad_ids))).encode("utf-8")
        ).hexdigest()
        if key in self._interpret_cache:
            return list(self._interpret_cache[key])
        prompt = (
            "Extract only explicit purchase constraints and per-ad unit contribution "
            "amounts from the request. Do not infer metrics, outcomes, test results, or "
            "eligibility. Return JSON with facts: each fact has kind, evidence_quote, "
            "optional value, optional ad_id. Use kinds minimum_outcomes, full_block, "
            "max_placements, unit_value. Every fact must quote an exact substring. "
            f"Known ad IDs: {json.dumps(sorted(known_ad_ids))}. Request: {question}"
        )
        response = self._request_json(self.model, prompt)
        try:
            parsed = InterpretationResponse.model_validate(response)
        except Exception:
            return []
        accepted: List[Dict[str, Any]] = []
        allowed = set(known_ad_ids)
        for fact in parsed.facts:
            if not fact.evidence_quote or fact.evidence_quote not in question:
                continue
            if fact.ad_id is not None and fact.ad_id not in allowed:
                continue
            if fact.kind not in {
                "minimum_outcomes", "full_block", "max_placements", "unit_value"
            }:
                continue
            accepted.append(fact.model_dump())
        self._interpret_cache[key] = accepted
        return list(accepted)

    def analyze_images(self, image_paths: List[Path], context: str) -> List[str]:
        """Analyze supplied local image/frame files without using fabricated facts."""
        if not self.vision_enabled or not image_paths:
            return []
        content_key = hashlib.sha256(context.encode("utf-8"))
        content: List[Dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Describe only directly visible advertising characteristics: product, "
                "layout, text, CTA, imagery, and visual hierarchy. Separate unreadable "
                "text from readable text. Do not infer performance. Context: " + context
            ),
        }]
        for path in image_paths:
            data = path.read_bytes()
            content_key.update(hashlib.sha256(data).digest())
            encoded = base64.b64encode(data).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + encoded},
            })
        key = content_key.hexdigest()
        if key in self._vision_cache:
            return list(self._vision_cache[key])
        result = self._request_json(
            self.vision_model,
            "Return JSON with one key observations containing an array of concise "
            "visual observations. " + json.dumps(content[0]["text"]),
            multimodal_content=content,
        )
        try:
            parsed = VisionResponse.model_validate(result)
        except Exception:
            return []
        observations = [item.strip() for item in parsed.observations if item.strip()]
        self._vision_cache[key] = observations
        return list(observations)

    def _request_json(
        self,
        model: str,
        prompt: str,
        multimodal_content: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if self._client is None:
            return {}
        if multimodal_content is None:
            content: Any = prompt
        else:
            content = multimodal_content
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return only a JSON object matching the requested fields.",
                    },
                    {"role": "user", "content": content},
                ],
                response_format={"type": "json_object"},
            )
            self._model_calls += 1
            usage = getattr(response, "usage", None)
            if usage is not None:
                self._input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                self._output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            message = response.choices[0].message.content
            if not isinstance(message, str):
                return {}
            self._status = "executed"
            value = json.loads(message)
            return value if isinstance(value, dict) else {}
        except Exception:
            self._status = "request failed; local fallback remains active"
            return {}
