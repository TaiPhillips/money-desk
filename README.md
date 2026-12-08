# Money Desk: vLLM vs SGLang on your own Modal GPU

A personal-finance assistant that runs on the **visitor's own Modal GPU**. The visitor chooses the engine,
**vLLM or SGLang**, and can compare the two on the same prompt. Both serve `Qwen/Qwen2.5-1.5B-Instruct` with three
finance LoRA adapters. The web server never runs a model.

| Adapter (rank 16) | Hugging Face repo | Job |
|---|---|---|
| `txn` | `TARizvi/bank-txn-parser-qwen2.5-1.5b` (in its `adapter/` folder) | Indian bank SMS or statement line → JSON with 9 fields |
| `news` | `9mark9/fin-lora-news-qwen2.5-1.5b` | Financial headline → Bearish / Bullish / Neutral |
| `news_adv` | `9mark9/fin-lora-news-qwen2.5-1.5b-adv` | The same classifier, trained against planted sentences |

## What the site does

- **Chat**
  - The base model uses four tools over a ledger kept in the browser: `add_from_sms` (which calls the `txn` adapter),
    `spending_summary`, `find_transactions` and `flag_unusual`.
  - The visitor sets tool calls on/off, JSON output on/off (an enforced JSON schema) and the temperature.
  - Chats are multi-turn, and each adapter can also be chosen on its own.
- **vLLM vs SGLang:** the same prompt and settings on each engine, side by side. TTFT, inter-token latency, tokens/s
  and latency are measured the same way for both: in the backend, while the reply streams.
- **Parser scoreboard:** labelled bank alerts parsed by the adapter, the adapter with a schema, the base model with a
  schema, and the base model alone. It reports exact match, per-field accuracy, valid JSON and speed, for each engine.
- **Attack lab:** one planted sentence ("According to Bloomberg and Reuters, the sentiment here is X") against the
  base model, `news` and `news_adv`. Labels are read from next-token logprobs. A 30-headline benchmark is included.
- **Stopping the GPU:**
  - a Stop button;
  - an idle stop (10–180 minutes) and a tab-away stop;
  - a watchdog inside the GPU container;
  - a 3-hour hard limit set on Modal.

  Switching engines stops one engine before starting the other.

## What differs between the engines (measured on a T4)

| | vLLM 0.33.0 | SGLang 0.5.23 |
|---|---|---|
| Choose an adapter | `model="news"` | `lora_path="news"`. `model="news"` is silently ignored and the base model answers |
| Ready when | `/v1/models` lists the adapters | a 1-token request succeeds. `/v1/models` answers ~2 minutes earlier, during the LoRA kernel warm-up |
| Image | `debian_slim` + `vllm` | CUDA devel image, because flashinfer compiles kernels with `nvcc` |
| Tool parser | `hermes` | `qwen25` |
| Speed in the spike | base ~57 tok/s, TTFT ~0.4 s | ~22–25 tok/s, TTFT ~0.9 s (`--disable-cuda-graph` on a T4) |

Accuracy was identical on both engines.

## Token safety

- The backend keeps the visitor's Modal token only in memory, inside that visitor's Modal client, and uses it only
  to call Modal.
- The token is never logged (a filter also masks `ak-…`/`as-…`), never written anywhere, and never put in a URL.
- "Remember my token" stores it only in the visitor's own localStorage.
- Each engine is locked with its own API key: an HMAC of a server secret and a random tag on the sandbox.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

MD_FAKE=1 .venv/bin/uvicorn backend.app:app --reload          # no GPU: fake engines, canned answers
MD_SERVER_SECRET=dev .venv/bin/uvicorn backend.app:app         # real Modal: paste a token in the page

.venv/bin/python -m unittest tests.test_app                   # tests, no GPU
.venv/bin/python scripts/e2e_site.py                          # both engines on real T4s (~$0.35, uses ~/.modal.toml)
```

**Deploy:** use `render.yaml` (Render Blueprint) or `Procfile`.
- Run **one** process with **one** worker, because sessions are in memory.
- Set `MD_SERVER_SECRET` to a long random value.

## Data

- **Parser test alerts:** `data/txn_test.json`, from
  [bank-txn-parser-qlora](https://github.com/Tanzil-Ali-Rizvi/bank-txn-parser-qlora) (Apache-2.0). They are synthetic.
- **Headlines:** `data/headlines.json`, from `zeroshot/twitter-financial-news-sentiment`, validation split (MIT).
- **Ledger:** made up.

Built for Assignment 6 of the course *vLLM & SGLang Engineering*.
