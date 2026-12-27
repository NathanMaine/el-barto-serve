# El Barto Serve

<div align="center">

https://github.com/user-attachments/assets/23b79c9c-0553-4edf-af00-711f260fe01a

</div>

> *"I didn't write it. Nobody saw me write it. You can't prove anything."*
>
> Bart Simpson, on how diffusion models generate code

**[Watch with captions on the landing page](https://nathanmaine.github.io/el-barto-serve)**

El Barto Serve is an OpenAI-compatible API server for [Stable-DiffCoder](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct), ByteDance's mask-diffusion code model that writes code through iterative denoising instead of left-to-right token generation. Built for the **NVIDIA DGX Spark** (Grace Blackwell GB10, 128GB unified memory). The code falls back to CPU without CUDA, very slowly.

**What a successful run gives you:** a `POST /v1/chat/completions` request goes in, and a standard `chat.completion` object (or SSE stream) with generated code and token usage comes out, so editor plugins and scripts that speak the OpenAI format can use a diffusion model.

<!-- current-status:start -->
## Current status

Last update applied: 2026-12-27.

**Changed in this update**

- Updated `.gitignore`.

**Checked**

- On macOS: 29 tests pass.

**Not checked**

- Real inference needs an NVIDIA GPU; tests use a stub model. That part was not tested.
<!-- current-status:end -->

## Live API Demo

![Platform End-to-End Demo](docs/demo/gifs/01-hero-walkthrough.gif)

**[Full-resolution video (MP4, 1280x720)](docs/demo/videos/01-hero-walkthrough.mp4)**

> **This demo runs a stub model.** No Stable-DiffCoder weights are loaded and the generated text is canned. The HTTP server, authentication, request validation, parameter normalization, streaming format and logs are the real code in [server.py](server.py). It shows how the server behaves, not how good the model is or how fast it runs.

## What's New

| Change | Effect | Commit |
|--------|--------|--------|
| Setup script crash fix | `setup-spark.sh` no longer fails on `total_mem` during GPU verification | `6536b38` |
| CUDA capability warning suppressed | The harmless PyTorch warning about GB10 (SM 12.1) is filtered at startup | `6536b38` |
| [DGX Spark setup guide](docs/dgx-spark-setup-guide.md) | SSH, NAS mounts, LM Studio and Continue.dev, step by step | `69a574e` |
| Continue.dev example moved to YAML | [examples/continue-config.yaml](examples/continue-config.yaml) matches the current Continue format | `69a574e` |
| **`.env` is now loaded** | An API key written only in `.env` used to leave authentication off. It now turns it on | Unreleased |
| `ELBARTO_THRESHOLD` works | The server default now applies, an empty value no longer crashes startup, and thresholded output is always fully filled | Unreleased |
| Numeric limits | Out-of-range values get a 422, and prompts that overflow the model context get a 400 | Unreleased |
| Tests and real-model smoke test | [tests/](tests/) runs without a GPU; [scripts/spark/smoke_test.py](scripts/spark/smoke_test.py) checks a loaded server | Unreleased |
| Reproducible API demo | [scripts/demo/](scripts/demo/) records the media on this page and checks 24 server behaviours | Unreleased |

> **Upgrading:**
> - If your `.env` contains an API key, clients must now send it.
> - Requests with `max_tokens` above 2048 or below 1 (including `-1`), or `block_length` above 64, are now rejected.
> - Startup now stops if `ELBARTO_STEPS` or `ELBARTO_GEN_LENGTH` is above 2048. Raise `ELBARTO_MAX_GEN_LENGTH` for longer output.
> - 422 replies no longer repeat the rejected value.

## Why This Exists

Stable-DiffCoder ships its diffusion sampling loop as custom model code (`trust_remote_code=True`), which is not the usual autoregressive decoding path. El Barto calls that loop directly and wraps it in a standard **`/v1/chat/completions`** endpoint for:

- **[Continue.dev](https://continue.dev)** in VS Code
- **[Open WebUI](https://github.com/open-webui/open-webui)**
- **curl**, Python scripts, or any OpenAI-compatible client

On the [model card's](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct) roughly-8B comparison, Stable-DiffCoder leads on MBPP, MHPP and BigCodeBench. It does not lead everywhere: see [Benchmarks](#benchmarks).

## Architecture and Request Lifecycle

```mermaid
flowchart TD
    client["Client: Continue.dev, Open WebUI, curl"]
    weights[("Model and tokenizer<br/>HuggingFace hub or local directory")]

    subgraph host["el-barto-serve process"]
        patch["Patch blocks flash_attn<br/>(on import)"]
        load["lifespan: load_model()"]
        cors["CORS middleware"]
        auth{"API key check<br/>(only if ELBARTO_API_KEY is set)"}
        schema{"Pydantic schema<br/>types and ranges"}
        norm["Parameter defaults and normalization"]
        context{"Fits model context?"}
        gen["model.generate()<br/>diffusion loop"]
        out{"stream?"}
    end

    patch --> load
    weights -->|once, at startup| load
    load -->|then the port opens| cors
    client -->|POST /v1/chat/completions| cors
    cors --> auth
    auth -->|bad or missing key| e401["401"]
    auth -->|ok| schema
    schema -->|invalid| e422["422"]
    schema -->|valid| norm
    norm --> context
    context -->|no| e400["400"]
    context -->|yes| gen
    gen -->|exception| e500["500 with error text"]
    gen --> out
    out -->|false| json["chat.completion JSON with usage"]
    out -->|true| sse["SSE: content chunk, stop chunk, [DONE]"]
```

| Stage | What happens | Code |
|-------|--------------|------|
| Startup | `.env` is read and settings are checked; a bad value stops startup with its name. The log says whether authentication is on. `flash_attn` imports are blocked before `transformers` loads a model. The model is loaded in bfloat16 and moved to CUDA, or CPU with a warning. The port opens only after loading finishes, so clients get "connection refused" until then. | [patches/sdpa_patch.py](patches/sdpa_patch.py), `load_model` |
| Authentication | If `ELBARTO_API_KEY` is set, chat requests need `Authorization: Bearer <key>`. `/health` and `/v1/models` are always open. | `verify_api_key` |
| Validation | Types, required fields and [ranges](#request-limits) are enforced. Malformed JSON gets a 422 even without a key. | `ChatCompletionRequest` |
| Normalization | `max_tokens` takes priority over `gen_length`. The length is rounded down to a multiple of `block_length`, and `steps` to a multiple of the block count. With a threshold, `steps` is raised to at least the length. Output never exceeds the requested length. A requested length that does not fit the model context is refused; the default length shrinks to fit. | `generate_response` |
| Generation | The chat template builds the prompt, the model runs its diffusion loop, and only the new tokens are decoded. | `generate_response` |
| Response | One JSON object, or SSE. The full text is generated first, so streaming sends it as a single content chunk. | `chat_completions`, `stream_chunks` |

## Visual Feature Walkthrough

All frames use the stub model described above, with synthetic data.

### 1. Startup, health and models

![Startup, health check and model listing](docs/demo/screenshots/01-startup-health.png)

**In:** server start, `GET /health`, `GET /v1/models`. **Out:** load status, configured model path, device, and the model ID clients should request (`stable-diffcoder`).

### 2. Chat completion

![Chat completion request and response](docs/demo/screenshots/02-chat-completion.png)

**In:** system and user messages with a bearer key. **Out:** a `chat.completion` object with `choices` and `usage`. Token counts here come from the stub tokenizer.

### 3. Streaming

![Streaming response as Server-Sent Events](docs/demo/screenshots/03-streaming.png)

**In:** `"stream": true`. **Out:** exactly three events: the content chunk, a stop chunk, and `[DONE]`. Expect no token-by-token typing effect in clients.

### 4. Diffusion controls

![Parameter normalization clip](docs/demo/gifs/02-diffusion-controls.gif)

**In:** `steps: 100`, `max_tokens: 130`, `block_length: 4`. **Run:** `steps=96`, `gen_length=128`, as written in the server log. [Screenshot](docs/demo/screenshots/04-diffusion-controls.png).

### 5. Authentication and validation

![Authentication and validation errors](docs/demo/gifs/03-guardrails.gif)

**In:** no key, a wrong key, a message without `content`, a non-numeric `threshold`. **Out:** 401, 401, 422, 422. None of them reaches generation. [Screenshot](docs/demo/screenshots/05-guardrails.png).

### 6. Numeric limits

![Out-of-range values rejected](docs/demo/screenshots/06-limits.png)

**In:** `gen_length: 2000000`, `max_tokens: -5`, `block_length: -4`. **Out:** 422 naming the field and the bound. The model is never called.

### 7. Operational checks

![SDPA patch state, routes and check results](docs/demo/screenshots/07-verification-summary.png)

Shows the server's own report that the `flash_attn` import is blocked, the published routes, and the result of every check made during the recording. FastAPI also serves interactive API docs at `/docs` (they load assets from a public CDN, so they need internet access in the browser):

![Interactive OpenAPI documentation](docs/demo/screenshots/08-openapi-docs.png)

## Quick Start

### Option A: Native Install (DGX Spark)

```bash
git clone https://github.com/NathanMaine/el-barto-serve.git
cd el-barto-serve

# Automated setup (creates venv, installs CUDA 13.0 PyTorch, deps)
./setup-spark.sh

# Activate and run
source .venv/bin/activate
python server.py
```

### Option B: Docker (NGC Container)

```bash
docker build -t el-barto-serve .
docker run -it --gpus all \
  -p 8000:8000 \
  -e ELBARTO_MODEL_PATH=/models/Stable-DiffCoder-8B-Instruct \
  -v /path/to/your/model:/models/Stable-DiffCoder-8B-Instruct \
  el-barto-serve
```

### Option C: Other CUDA GPUs

```bash
git clone https://github.com/NathanMaine/el-barto-serve.git
cd el-barto-serve
python -m venv .venv && source .venv/bin/activate
pip install torch  # Standard PyTorch for your GPU
pip install -r requirements.txt
python server.py
```

> **Version note:** this repo pins `transformers==4.46.2`, while the upstream model card lists `transformers~=5.3.0`. In a test with the current model code and tokenizer and tiny random weights, revision `10cdaf9b486f1cf0273ad968459dbe2d21a1482a` ran on 4.46.2. Pin it with `ELBARTO_MODEL_REVISION`. Avoid older revisions such as `d0808fa`, which leave tokens unfilled. Real weights have not been tested against these fixes yet.

## Usage

### Test with curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "stable-diffcoder",
    "messages": [{"role": "user", "content": "Write a binary search in Python"}],
    "temperature": 0.0
  }'
```

If you set an API key, add `-H "Authorization: Bearer $ELBARTO_API_KEY"`.

### Connect from VS Code (Continue.dev)

1. Install the [Continue extension](https://marketplace.visualstudio.com/items?itemName=Continue.continue)
2. Edit `~/.continue/config.yaml`
3. Add El Barto as a model:

```yaml
models:
  - name: El Barto (Stable-DiffCoder)
    provider: openai
    model: stable-diffcoder
    apiBase: http://YOUR_SPARK_IP:8000/v1
    apiKey: not-needed
    requestOptions:
      extraBodyProperties:
        max_tokens: 384
```

Replace `not-needed` with your key if `ELBARTO_API_KEY` is set.

> **Tip:** Cap `max_tokens` at about 384. Diffusion models fill their entire token budget, so without a cap you get noise after the actual code ends.

See [examples/continue-config.yaml](examples/continue-config.yaml) for the full config.

## Configuration

Settings come from environment variables. At startup the server also reads `.env` from the folder that holds `server.py`; variables already set in the environment win.

```bash
cp .env.example .env      # then edit .env
python server.py
```

The startup log prints `Authentication: ON` or `OFF`. Check it. An empty `ELBARTO_` variable does not override the file. If the file has a line that sets `ELBARTO_API_KEY` and no key loads (a typo, say), the server refuses to start. Set `ELBARTO_ENV_FILE` to read a different file, or to an empty string to read none. Docker images do not include `.env`; pass `--env-file` or `-e` to `docker run`.

| Variable | Default | Description |
|----------|---------|-------------|
| `ELBARTO_MODEL_PATH` | `ByteDance-Seed/Stable-DiffCoder-8B-Instruct` | Local path or HuggingFace model ID |
| `ELBARTO_MODEL_REVISION` | unset | Pin a model revision (commit hash). Recommended, because the model's code runs on your machine |
| `ELBARTO_HOST` | `0.0.0.0` | Bind address |
| `ELBARTO_PORT` | `8000` | Server port |
| `ELBARTO_API_KEY` | *(empty)* | API key; clients send `Authorization: Bearer <key>` |
| `ELBARTO_STEPS` | `256` | Diffusion denoising steps (more is higher quality and slower) |
| `ELBARTO_GEN_LENGTH` | `512` | Output length when the request sets no `max_tokens` or `gen_length` |
| `ELBARTO_MAX_GEN_LENGTH` | `2048` | Largest output a request may ask for (1 to 8192) |
| `ELBARTO_BLOCK_LENGTH` | `4` | Block diffusion granularity |
| `ELBARTO_THRESHOLD` | unset | Confidence threshold (0 to 1) for requests that omit `threshold`. A request can send `null` to turn it off |
| `ELBARTO_REMASKING` | `low_confidence` | Remasking strategy (`low_confidence` or `random`) |

### Tuning for Speed vs Quality

`steps` and `threshold` can be set server-wide or per request. These profiles are starting points that **have not been timed on real weights**.

| Profile | `steps` | `threshold` |
|---------|---------|-------------|
| Maximum quality | 512 | unset |
| Balanced (default) | 256 | unset |
| Fewer steps | 128 | unset |
| Threshold | any | 0.3 to 0.5 |

- Without a threshold, the server raises `steps` to at least the number of blocks (`gen_length / block_length`). At length 512 and block length 4, anything below 128 runs as 128. A smaller `max_tokens` allows fewer steps.
- With a threshold, the server raises `steps` to at least `gen_length`, so no token is left unfilled. It is an upper bound: each block stops as soon as it is full. Whether that is faster than 256 steps depends on how confident the model is.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Write a slugify helper"}],
       "threshold": 0.5, "max_tokens": 384}'
```

## Verification and Local Demo

```bash
python -m unittest discover -s tests -v   # server behaviour, stub model
./scripts/demo/run_demo_capture.sh        # 24 checks, then regenerate docs/demo/
python scripts/demo/scan_leaks.py         # leak scan only (standard library)
```

None of these needs a GPU or model weights. The tests run in any environment with `requirements.txt` and PyTorch installed. The demo runner needs [uv](https://docs.astral.sh/uv/), `ffmpeg` and `curl` on `PATH`; its first run downloads Python packages (including PyTorch, which is much larger on Linux) and headless Chromium into an environment cached under `~/.cache`. Servers started by either bind to `127.0.0.1` and use temporary directories.

With real weights, follow the [DGX Spark test session](docs/spark-test-session.md): a [smoke test](scripts/spark/smoke_test.py) against a running server, and `run_demo_capture.sh --model DIR`, which records into `docs/demo-real/`.

The stub-based checks do **not** cover real model loading, CUDA, generation quality or performance.

## Running in Production

### Operational Notes

- **Authentication is off by default** and the server binds to `0.0.0.0`. Set and export `ELBARTO_API_KEY`, or bind to `127.0.0.1`.
- **No rate limiting or request queue limit.** The [limits](#request-limits) bound one request, not how many arrive. Do not expose the server to untrusted clients.
- **Errors are verbose.** A generation failure returns the exception text in the 500 response.
- **CORS allows any origin.**

### Background Mode

```bash
nohup python server.py > /tmp/elbarto.log 2>&1 &
tail -f /tmp/elbarto.log  # Watch logs
```

### Download Model Locally

The default `ELBARTO_MODEL_PATH` downloads from HuggingFace on first run. To pre-download or use a local copy:

```bash
# Option A: Pre-download from HuggingFace
pip install "huggingface-hub<1.0"   # 1.x does not work with the pinned transformers
huggingface-cli download ByteDance-Seed/Stable-DiffCoder-8B-Instruct \
  --revision 10cdaf9b486f1cf0273ad968459dbe2d21a1482a \
  --local-dir ~/models/Stable-DiffCoder-8B-Instruct

# Option B: Copy from network/NAS storage
rsync -ah --progress /path/to/Stable-DiffCoder-8B-Instruct/ \
  ~/models/Stable-DiffCoder-8B-Instruct/
```

Then point the server at it:

```bash
export ELBARTO_MODEL_PATH=/home/YOUR_USER/models/Stable-DiffCoder-8B-Instruct
```

**Tip:** On DGX Spark, copy models to local NVMe. NFS is much slower for the random access patterns during loading and inference.

## DGX Spark Notes

> For a full step-by-step setup guide (SSH, NAS mounts, LM Studio, Continue.dev), see [docs/dgx-spark-setup-guide.md](docs/dgx-spark-setup-guide.md).

Things we learned so the Spark doesn't have a cow:

- **Flash Attention is broken on SM 12.1.** El Barto blocks `flash_attn` imports so PyTorch's native SDPA can be used instead. No action needed.
- **PyTorch CUDA capability warning.** PyTorch may warn that the GB10 (SM 12.1) exceeds its officially supported range (8.0 to 12.0). This is harmless with the CUDA 13.0 wheels, and the server suppresses it.
- **CUDA 13.0 required.** The setup script handles this. Don't use standard PyTorch pip wheels.
- **Python 3.12.x recommended.** 3.13.x has known issues on Spark.
- **Unified memory is your friend.** The model takes about 16.5 GB of the 128GB. No CPU-to-GPU transfer overhead.
- **Fixed-size tensors.** Unlike autoregressive models with growing KV caches, memory use is set by the requested length, which `ELBARTO_MAX_GEN_LENGTH` caps.
- **Performance bug workaround.** If throughput suddenly drops 50% with the GPU stuck at about 14W, do a full AC power cycle (unplug from the wall for 60 seconds). This is a known firmware issue.

## How Diffusion Code Generation Works

Traditional LLMs generate code left to right, one token at a time. Stable-DiffCoder works differently:

1. **Mask:** start with the full output length filled with `[MASK]` tokens
2. **Denoise:** iteratively predict and unmask the most confident tokens
3. **Refine:** each step reveals more of the code, like graffiti appearing on a wall

This any-order generation lets the model consider the whole structure at once.

Illustrative only, not captured model output:

```
Step 0:   [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] ...
Step 32:  def    [MASK] sort   [MASK] [MASK] :      ...
Step 64:  def    quick  sort   (      arr    :      ...
Step 128: def    quick  sort   (      arr    :    list) -> list: ...
```

## API Reference

### POST `/v1/chat/completions`

OpenAI chat completions format, streaming and non-streaming. Message `content` must be a string. Fields: `model`, `messages`, `temperature`, `max_tokens`, `stream`, plus diffusion controls:

```json
{
  "steps": 256,
  "gen_length": 512,
  "block_length": 4,
  "threshold": null,
  "remasking": "low_confidence"
}
```

#### Request limits

| Field | Accepted | Outside the range |
|-------|----------|-------------------|
| `max_tokens`, `gen_length` | 1 to `ELBARTO_MAX_GEN_LENGTH` (2048) | 422 |
| `block_length` | 1 to 64 | 422 |
| `messages` | at least one | 422 |
| `steps` | 1 to 2048 | 422 |
| `temperature` | 0 to 2 | 422 |
| `threshold` | 0 to 1, or `null` | 422 |
| `remasking` | `low_confidence`, `random`, or `null` | 422 |
| Prompt plus output | up to the model context (8192 tokens) | 400 |

Every completion carries an `X-Unfilled-Tokens` header. Anything but `0` means positions were never filled, and they are missing from the text.

### GET `/v1/models`

Lists the model ID. No authentication.

### GET `/health`

Returns status, configured model path and device. No authentication.

## Benchmarks

Published by the model authors on the [Stable-DiffCoder model card](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct) (read 2026-12-23). Not measured by this project.

| Model | HumanEval | MBPP | MHPP | BigCodeBench |
|-------|-----------|------|------|--------------|
| Qwen2.5-Coder-7B-Instruct | **88.4** | 83.5 | 26.7 | 48.8 |
| Seed-Coder-8B-Instruct | 84.8 | 85.2 | 36.2 | 53.3 |
| **Stable-DiffCoder-8B-Instruct** | 86.6 | **85.7** | **42.4** | **54.8** |

## License

[MIT](LICENSE)

---

*El Barto was here.*
