import json
from typing import Final

import pytest
import respx

import litellm


def test_hindsight_rerank_keeps_image_documents_and_token_usage(respx_mock: respx.MockRouter) -> None:
    image: Final = {"type": "image", "b64": "aW1hZ2U="}
    result: Final = {"index": 1, "relevance_score": 0.9, "document": image}
    units: Final = {"input_tokens": 250, "search_units": 1}
    route: Final = respx_mock.post("https://inference.hindsight.ai/v1/rerank").respond(
        json={"results": [result], "meta": {"billed_units": units}}
    )
    response: Final = litellm.rerank(
        model="hindsight/hs-decide-1-flash-mm",
        api_key="<API_KEY>",
        query="red",
        documents=["blue", image],
        top_n=1,
        return_documents=True,
        context="colors",
        prune=False,
    )
    assert json.loads(route.calls.last.request.content) == {
        "model": "hs-decide-1-flash-mm",
        "query": "red",
        "documents": ["blue", image],
        "top_n": 1,
        "return_documents": True,
        "context": "colors",
        "prune": False,
    }
    assert response.results == [result]
    assert response.meta == {"billed_units": units}


def test_rerank_uses_the_hindsight_deployment_and_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    base: Final = "https://inference.example.test/deployment/v1"
    key: Final = "<API_KEY>"
    monkeypatch.setenv("HINDSIGHT_API_BASE", base)
    monkeypatch.setenv("HINDSIGHT_API_KEY", key)
    route: Final = respx_mock.post(f"{base}/rerank").respond(json={"results": [{"index": 0, "relevance_score": 1.0}]})

    _ = litellm.rerank(model="hindsight/hs-rerank-1", query="red", documents=["red"])

    assert route.calls.last.request.headers["authorization"] == f"Bearer {key}"
