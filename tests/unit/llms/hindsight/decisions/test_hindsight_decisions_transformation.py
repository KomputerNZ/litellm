import json
from typing import Final

import respx

import litellm


def test_hindsight_systemone_preserves_named_assets_and_answers(respx_mock: respx.MockRouter) -> None:
    model: Final = "hs-decide-1-flash-mm"
    assets: Final = {"slide": {"type": "image", "format": "png", "data_base64": "aW1hZ2U="}}
    questions: Final = {"red": {"type": "noul", "instructions": "Is the slide red?"}}
    route: Final = respx_mock.post("https://inference.hindsight.ai/v1/systemone").respond(
        json={
            "model": model,
            "answers": {"red": {"type": "noul", "noul": 0.95}},
            "usage": {"input_tokens": 250, "output_tokens": 0},
        }
    )
    response: Final = litellm.systemone(
        model=f"hindsight/{model}", state="See slide", assets=assets, questions=questions, api_key="<API_KEY>"
    )
    assert json.loads(route.calls.last.request.content) == {
        "model": model,
        "state": "See slide",
        "assets": assets,
        "questions": questions,
    }
    assert response.model_dump()["answers"]["red"]["noul"] == 0.95
    assert response.usage.input_tokens == 250
