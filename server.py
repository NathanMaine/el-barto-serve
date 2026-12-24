"""
El Barto Serve - OpenAI-compatible API for Stable-DiffCoder diffusion code models.

Wraps ByteDance's Stable-DiffCoder mask-diffusion inference in a standard
/v1/chat/completions endpoint so any OpenAI-compatible client (Continue.dev,
Open WebUI, curl, etc.) can use it.

Designed for NVIDIA DGX Spark (Grace Blackwell GB10, 128GB unified memory).
"""

import json
import os
import re
import sys
import time
import uuid
import logging
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Optional

from dotenv import load_dotenv

# Suppress harmless PyTorch warning about GB10 (SM 12.1) exceeding the officially
# supported CUDA capability range. Everything works correctly with CUDA 13.0 wheels.
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")


def _load_env_file() -> tuple[Optional[str], str]:
    """Load .env from the folder holding this file. Real environment variables win.

    ELBARTO_ENV_FILE picks another file; set it to an empty string to load none.
    Returns the path read and its text.
    """
    override = os.environ.get("ELBARTO_ENV_FILE")
    if override == "":
        return None, ""
    path = Path(override) if override else Path(__file__).resolve().parent / ".env"
    # A virtualenv named .env is not a settings file.
    missing = not (path.exists() or path.is_symlink()) or (path / "pyvenv.cfg").is_file()
    if missing and not override:
        return None, ""
    if not path.is_file():
        raise SystemExit(f"Settings file is not a readable file: {path}")
    try:
        # utf-8-sig: a byte order mark must not hide the first setting.
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Cannot read settings file {path}: {error}")
    # An empty variable (say, `-e ELBARTO_API_KEY=$UNSET`) must not hide the file's value.
    for name in [n for n, v in os.environ.items() if n.startswith("ELBARTO_") and not v]:
        del os.environ[name]
    load_dotenv(path, override=False, interpolate=False, encoding="utf-8-sig")
    return str(path), text


def _require_key_if_file_names_one(text: str) -> None:
    """Refuse to start open when the settings file looks like it sets an API key.

    Covers a mistyped line, the wrong letter case, an unclosed quote or a later
    empty duplicate, all of which would otherwise leave authentication off.
    """
    wanted = re.search(
        r"""^[ \t]*(?:export[ \t]+)?ELBARTO_API_KEY[ \t]*[=:][ \t]*(?!(?:""|'')?[ \t]*(?:#|$))""",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if wanted and not os.getenv("ELBARTO_API_KEY"):
        raise SystemExit(
            "The settings file sets ELBARTO_API_KEY but no key was loaded. "
            "Write it as ELBARTO_API_KEY=value on one line, or remove the line."
        )


# Must run before torch and transformers are imported, since they read the environment too.
ENV_FILE, _env_text = _load_env_file()
_require_key_if_file_names_one(_env_text)

# Patch flash-attn -> SDPA before any transformers imports (required for DGX Spark SM 12.1)
import patches.sdpa_patch  # noqa: F401

import torch
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import AfterValidator, BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger("el-barto")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Configuration (env vars with sane defaults)
# ---------------------------------------------------------------------------
MAX_STEPS = 2048
# Each step scores block_length x vocabulary entries, so large blocks are very slow.
MAX_BLOCK_LENGTH = 64
# Placeholder the diffusion loop fills in. Passed to generate so the count below agrees.
MASK_TOKEN_ID = 5
REMASKING_CHOICES = ("low_confidence", "random")


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a setting. Unset and empty both mean the default."""
    return os.getenv(name, "").strip() or default


def _env_number(name, default, cast, low, high):
    """Read a numeric setting, or stop startup with a message naming the problem."""
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise SystemExit(f"Invalid {name}={raw!r}: expected a number from {low} to {high}")
    return value


MODEL_PATH = _env("ELBARTO_MODEL_PATH", "ByteDance-Seed/Stable-DiffCoder-8B-Instruct")
MODEL_REVISION = _env("ELBARTO_MODEL_REVISION")
HOST = _env("ELBARTO_HOST", "0.0.0.0")
PORT = _env_number("ELBARTO_PORT", 8000, int, 0, 65535)
API_KEY = os.getenv("ELBARTO_API_KEY", "")
# Ceiling on output length per request. Memory use grows with the square of the length.
MAX_GEN_LENGTH = _env_number("ELBARTO_MAX_GEN_LENGTH", 2048, int, 1, 8192)
DEFAULT_STEPS = _env_number("ELBARTO_STEPS", 256, int, 1, MAX_STEPS)
DEFAULT_GEN_LENGTH = _env_number(
    "ELBARTO_GEN_LENGTH", min(512, MAX_GEN_LENGTH), int, 1, MAX_GEN_LENGTH
)
DEFAULT_BLOCK_LENGTH = _env_number("ELBARTO_BLOCK_LENGTH", 4, int, 1, MAX_BLOCK_LENGTH)
# None means no threshold: every step runs.
DEFAULT_THRESHOLD = _env_number("ELBARTO_THRESHOLD", None, float, 0.0, 1.0)
DEFAULT_REMASKING = _env("ELBARTO_REMASKING", "low_confidence")
if DEFAULT_REMASKING not in REMASKING_CHOICES:
    raise SystemExit(
        f"Invalid ELBARTO_REMASKING={DEFAULT_REMASKING!r}: expected one of {REMASKING_CHOICES}"
    )

# ---------------------------------------------------------------------------
# Global model state
# ---------------------------------------------------------------------------
model = None
tokenizer = None


def load_model():
    """Load model and tokenizer onto the best available device."""
    global model, tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning("CUDA not available — running on CPU (this will be very slow)")

    load_kwargs = {"trust_remote_code": True}
    if MODEL_REVISION:
        load_kwargs["revision"] = MODEL_REVISION
        logger.info("Pinned to revision: %s", MODEL_REVISION)

    logger.info("Loading tokenizer from %s ...", MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, **load_kwargs)

    logger.info("Loading model from %s (bf16) ...", MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        **load_kwargs,
    ).to(device).eval()

    param_count = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(
        "Model loaded: %.1fB params on %s | Memory: %.1f GB",
        param_count,
        device,
        torch.cuda.memory_allocated() / 1e9 if device == "cuda" else 0,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if ENV_FILE:
        logger.info("Loaded settings from %s", ENV_FILE)
    if API_KEY:
        logger.info("Authentication: ON")
    else:
        logger.warning("Authentication: OFF. Set ELBARTO_API_KEY to require a key.")
    logger.info("Limits: output <= %d tokens, steps <= %d", MAX_GEN_LENGTH, MAX_STEPS)
    blocked = "flash_attn" in sys.modules and sys.modules["flash_attn"] is None
    logger.info("flash_attn imports blocked: %s", blocked)
    load_model()
    yield
    logger.info("Shutting down El Barto.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="El Barto Serve",
    description="OpenAI-compatible API for Stable-DiffCoder diffusion code models",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Never echo the rejected value: NaN, lone surrogates, raw bytes and deep
    # nesting all turn the default 422 reply into a 500.
    detail = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(detail)})


# ---------------------------------------------------------------------------
# Authentication (optional — set ELBARTO_API_KEY to enable)
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(name="Authorization", auto_error=False)


async def verify_api_key(key: Optional[str] = Security(api_key_header)):
    if API_KEY and (not key or key.replace("Bearer ", "") != API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Request / Response schemas (OpenAI chat completions format)
# ---------------------------------------------------------------------------
def _valid_text(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("must be valid Unicode text")
    return value


Text = Annotated[str, AfterValidator(_valid_text)]


class ChatMessage(BaseModel):
    role: Text
    content: Text


class DiffusionParams(BaseModel):
    """Extra diffusion-specific params, passed via the 'extra_body' field."""
    steps: Optional[int] = None
    gen_length: Optional[int] = None
    block_length: Optional[int] = None
    threshold: Optional[float] = None
    remasking: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: Text = "stable-diffcoder"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1, le=MAX_GEN_LENGTH)
    stream: bool = False
    # Diffusion-specific overrides (clients can pass via extra_body)
    steps: Optional[int] = Field(None, ge=1, le=MAX_STEPS)
    gen_length: Optional[int] = Field(None, ge=1, le=MAX_GEN_LENGTH)
    block_length: Optional[int] = Field(None, ge=1, le=MAX_BLOCK_LENGTH)
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    remasking: Optional[Literal["low_confidence", "random"]] = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
_UNSET = object()


def generate_response(
    messages: list[ChatMessage],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    steps: Optional[int] = None,
    gen_length: Optional[int] = None,
    block_length: Optional[int] = None,
    threshold: object = _UNSET,
    remasking: Optional[str] = None,
) -> tuple[str, int, int, int]:
    """Run diffusion generation.

    Returns (text, prompt_tokens, completion_tokens, unfilled_tokens).
    """
    # Build chat prompt using the model's chat template
    chat_messages = [{"role": m.role, "content": m.content} for m in messages]
    prompt_text = tokenizer.apply_chat_template(
        chat_messages, add_generation_prompt=True, tokenize=False
    )
    input_ids = tokenizer(prompt_text)["input_ids"]
    prompt_tokens = len(input_ids)

    # Resolve generation parameters
    _steps = steps or DEFAULT_STEPS
    requested_length = max_tokens or gen_length
    _gen_length = requested_length or DEFAULT_GEN_LENGTH
    _block_length = block_length or DEFAULT_BLOCK_LENGTH
    _remasking = remasking or DEFAULT_REMASKING
    _threshold = DEFAULT_THRESHOLD if threshold is _UNSET else threshold

    context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if context_limit and requested_length is None:
        # The default length shrinks to fit. Only an explicit request is refused.
        _gen_length = max(1, min(_gen_length, context_limit - prompt_tokens))

    # A block never exceeds the length, so output never exceeds what was asked for.
    _block_length = min(_block_length, _gen_length)
    _gen_length = (_gen_length // _block_length) * _block_length

    # Ensure steps is divisible by the number of blocks
    num_blocks = _gen_length // _block_length
    _steps = max(num_blocks, (_steps // num_blocks) * num_blocks)

    # With a threshold, a step may fill only the single most confident token. Allow one
    # step per token, or low-confidence positions are returned still masked. A block
    # stops as soon as it is full, so confident output does not pay for the extra steps.
    if _threshold is not None:
        _steps = max(_steps, _gen_length)

    if context_limit and prompt_tokens + _gen_length > context_limit:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt ({prompt_tokens} tokens) plus output ({_gen_length} tokens) "
            f"exceeds the model context of {context_limit} tokens",
        )
    input_ids = torch.tensor(input_ids).to(model.device).unsqueeze(0)

    logger.info(
        "Generating: steps=%d gen_length=%d block_length=%d threshold=%s remasking=%s temp=%.2f",
        _steps, _gen_length, _block_length, _threshold, _remasking, temperature,
    )

    start = time.perf_counter()

    output_ids = model.generate(
        input_ids,
        steps=_steps,
        gen_length=_gen_length,
        block_length=_block_length,
        temperature=temperature,
        remasking=_remasking,
        tokenizer=tokenizer,
        shift=False,
        threshold=_threshold,
        eos_id=tokenizer.eos_token_id,
        mask_id=MASK_TOKEN_ID,
    )

    elapsed = time.perf_counter() - start

    # Decode only the generated portion
    generated_ids = output_ids[0][input_ids.shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    completion_tokens = len(generated_ids)
    # Decoding drops the mask token silently, so a hole is invisible in the text.
    unfilled = sum(1 for token in generated_ids.tolist() if token == MASK_TOKEN_ID)
    if unfilled:
        logger.warning("%d of %d tokens were left unfilled", unfilled, completion_tokens)

    logger.info(
        "Done: %d tokens in %.2fs (%.1f tok/s effective)",
        completion_tokens, elapsed,
        completion_tokens / elapsed if elapsed > 0 else 0,
    )

    return text, prompt_tokens, completion_tokens, unfilled


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------
def stream_chunks(text: str, request_id: str, model_name: str):
    """Yield SSE chunks in OpenAI streaming format."""
    # Send the full text as a single chunk (diffusion generates all at once)
    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": text},
            "finish_reason": None,
        }],
    }
    yield f"data: {json.dumps(chunk)}\n\n"

    # Send the stop chunk
    stop_chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
        }],
    }
    yield f"data: {json.dumps(stop_chunk)}\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
def chat_completions(request: ChatCompletionRequest, response: Response):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    try:
        text, prompt_tokens, completion_tokens, unfilled = generate_response(
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            steps=request.steps,
            gen_length=request.gen_length,
            block_length=request.block_length,
            # Omitted: use the server default. An explicit null turns the threshold off.
            threshold=request.threshold if "threshold" in request.model_fields_set else _UNSET,
            remasking=request.remasking,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(e))

    headers = {"X-Unfilled-Tokens": str(unfilled)}
    if request.stream:
        return StreamingResponse(
            stream_chunks(text, request_id, request.model),
            media_type="text/event-stream",
            headers=headers,
        )

    response.headers.update(headers)

    return ChatCompletionResponse(
        id=request_id,
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=ChatMessage(role="assistant", content=text),
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "stable-diffcoder",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "el-barto",
            }
        ],
    }


@app.get("/health")
async def health():
    return {
        "status": "ok" if model is not None else "loading",
        "model": MODEL_PATH,
        "device": str(model.device) if model else None,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("server:app", host=HOST, port=PORT, log_level="info")
