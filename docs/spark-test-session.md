# DGX Spark Test Session: Real Weights

Everything so far was verified with a stub model, or with the real model code and tokenizer carrying tiny random weights. This session is the first run against the real weights.

## What is already known

| Question | Result on a laptop CPU with tiny random weights |
|----------|--------------------------------------------------|
| Does `transformers==4.46.2` load the current model code? | Yes, revision `10cdaf9` |
| Same code on 5.3.0 | Runs. One low-step threshold case crashed before the server's step floor was added |
| Older revision `d0808fa` | Do not use: leaves 2 to 3 tokens unfilled on default settings (4.46.2), fails every request (5.3.0) |

Not known: real output quality, speed, memory use, CUDA behaviour on GB10, the Docker build, `setup-spark.sh`.

## 0. Before the session

The fixes must reach the Spark. Either push them, or copy the working tree:

```bash
rsync -a --exclude .git --exclude .venv --exclude .env ./ YOUR_USER@SPARK_IP:el-barto-serve/
```

## 1. Set up

```bash
cd el-barto-serve
./setup-spark.sh
source .venv/bin/activate
```

The recorder in step 5 also needs `uv`, `ffmpeg` and `curl`. Headless Chromium may need system libraries, installed once from a terminal on the Spark:

```bash
uvx playwright@1.66.1 install-deps chromium   # asks for sudo
```

## 2. Download the model (about 16.5 GB of weights)

```bash
huggingface-cli download ByteDance-Seed/Stable-DiffCoder-8B-Instruct \
  --revision 10cdaf9b486f1cf0273ad968459dbe2d21a1482a \
  --local-dir ~/models/Stable-DiffCoder-8B-Instruct
```

The revision is pinned because the model ships code that runs on your machine.

## 3. Behaviour tests (stub model, no GPU use)

```bash
python -m unittest discover -s tests -v
```

## 4. Real-model smoke test

Stop any other El Barto server first. In one terminal:

```bash
export ELBARTO_API_KEY=choose-a-key
export ELBARTO_MODEL_PATH="$HOME/models/Stable-DiffCoder-8B-Instruct"
python server.py
```

The startup log must say `Authentication: ON`. In a second terminal, with the same key exported:

```bash
python scripts/spark/smoke_test.py | tee spark-smoke.txt
nvidia-smi --query-gpu=memory.used,power.draw --format=csv
```

`PASS`/`FAIL` lines cover server behaviour. `MEASURE` lines are latency and whether the returned code parses; read the code itself before trusting a profile.

## 5. Record the real demo

Stop the server from step 4, then:

```bash
./scripts/demo/run_demo_capture.sh --model ~/models/Stable-DiffCoder-8B-Instruct
```

Media goes to `docs/demo-real/`; the stub media in `docs/demo/` is left alone. Watch it before publishing: real output can contain anything.

## 6. Decide afterwards

- [ ] Replace the stub media in the README with the real recording, and rewrite the stub disclosure.
- [ ] Set the speed and quality table from the `MEASURE` lines.
- [ ] Check the 2048-token ceiling (`ELBARTO_MAX_GEN_LENGTH`) against measured memory and time.
- [ ] Check that no client you use asks for more than the ceiling. Such requests now get a 422.
- [ ] Run `docker build` and one request against the container.
