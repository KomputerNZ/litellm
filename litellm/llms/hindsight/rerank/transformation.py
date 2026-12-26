from collections.abc import Mapping, Sequence
from typing import Final

import httpx

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import RerankResponse


class HindsightRerankConfig(BaseRerankConfig):
    def get_complete_url(
        self, api_base: str | None, model: str, optional_params: Mapping[str, object] | None = None
    ) -> str:
        base: Final = api_base or get_secret_str("HINDSIGHT_API_BASE") or "https://inference.hindsight.ai/v1"
        return ensure_api_route(base.rstrip("/").removesuffix("/v1"), "v1/rerank")

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        key: Final = api_key or get_secret_str("HINDSIGHT_API_KEY")
        if not key:
            raise ValueError("Set HINDSIGHT_API_KEY or pass api_key to rerank")
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **headers}

    def get_supported_cohere_rerank_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: BaseRerankConfig requires a list
        return ["query", "documents", "top_n", "return_documents", "context", "prune"]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object],
        model: str,
        drop_params: bool,
        query: str,
        documents: Sequence[str | Mapping[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: Sequence[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        return {
            name: non_default_params[name]
            for name in self.get_supported_cohere_rerank_params(model)
            if non_default_params.get(name) is not None
        }

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        return {"model": model, **optional_rerank_params}

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: Logging,
        api_key: str | None = None,
        request_data: Mapping[str, object] | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> RerankResponse:
        return RerankResponse.model_validate_json(raw_response.content)
