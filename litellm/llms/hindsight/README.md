# Hindsight Inference

Set `HINDSIGHT_API_KEY` in the environment. LiteLLM uses `https://inference.hindsight.ai/v1` by default. To use another deployment, set `HINDSIGHT_API_BASE` to its versioned base URL.

```python
import litellm

vectors = litellm.embedding(
    model="hindsight/hs-embed-1",
    input=["The meeting is on Friday.", "The office is closed."],
    dimensions=128,
)

ranked = litellm.rerank(
    model="hindsight/hs-decide-1-flash",
    query="When is the meeting?",
    documents=["The meeting is on Friday.", "The office is closed."],
    top_n=1,
    return_documents=True,
)

decision = litellm.systemone(
    model="hindsight/hs-decide-1-flash",
    state="The meeting is on Friday.",
    questions={"scheduled": {"type": "noul", "instructions": "Is the meeting scheduled?"}},
)
```

## Proxy

```yaml
model_list:
  - model_name: meeting-embeddings
    litellm_params:
      model: hindsight/hs-embed-1
      api_key: os.environ/HINDSIGHT_API_KEY
  - model_name: meeting-decisions
    litellm_params:
      model: hindsight/hs-decide-1-flash
      api_key: os.environ/HINDSIGHT_API_KEY
```

Use `meeting-embeddings` on `/v1/embeddings` and `meeting-decisions` on both `/v1/rerank` and `/v1/systemone`. Reranking supports `context` and `prune` on decision models. LiteLLM prices reranking from `meta.billed_units.input_tokens`.

For images, use `hindsight/hs-decide-1-flash-mm`. Send [image documents](https://docs.hindsight.ai/inference/reranking/) for reranking. For [System One](https://docs.hindsight.ai/inference/decision/), put each image in `assets` and refer to its name in the state or question.
