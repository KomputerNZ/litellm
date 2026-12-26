from collections.abc import Mapping

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig


class HindsightDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("HINDSIGHT_API_KEY",)
    api_base_env = ("HINDSIGHT_API_BASE",)

    def get_default_api_base(self) -> str:
        return "https://inference.hindsight.ai/v1"

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True
