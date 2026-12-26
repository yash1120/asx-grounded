# syntax=docker/dockerfile:1

# Serving image for the API. It does not run ingestion, so tesseract is not installed.

# --- Turn uv.lock into a pip requirements list -------------------------------
# On Linux the default torch wheel pulls in several GB of CUDA packages. The Fly
# machine has no GPU, so torch and everything only torch needs are pruned here and
# the same torch version is installed from PyTorch's CPU index below.
FROM python:3.11-slim AS requirements
WORKDIR /req
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-emit-project --no-hashes --extra observability -o all.txt \
 && uv export --frozen --no-emit-project --no-hashes --extra observability --prune torch -o app.txt \
 && grep -oE '^torch==[0-9][0-9.]*' all.txt | sort -u > torch.txt \
 && test "$(wc -l < torch.txt)" -eq 1

# --- Runtime -----------------------------------------------------------------
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface
WORKDIR /app

COPY --from=requirements /req/torch.txt /req/app.txt /tmp/
RUN pip install -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-deps -r /tmp/app.txt

# Bake in the model weights so a cold start does not download about 4 GB. Changing
# EMBEDDING_MODEL or RERANKER_MODEL means changing it here too: the runtime below is offline.
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('BAAI/bge-large-en-v1.5'); \
CrossEncoder('BAAI/bge-reranker-base', max_length=512)"
ENV HF_HUB_OFFLINE=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# data/ is gitignored, so a clean clone has nothing to COPY and `COPY data` would
# fail. This copies the corpus and scoreboard if they are in the build context
# (.dockerignore lets only those two through) and still builds without them; /healthz
# then reports "ready": false. To publish data: run ingest, embed and eval locally,
# then `fly deploy` from that checkout. Corpus, scoreboard and code ship as one image.
# The directory is writable because the query cache lives in it.
RUN useradd --system --no-create-home app && install -d -o app -g app data/processed
RUN --mount=type=bind,target=/context \
    for f in bm25_corpus.jsonl scoreboard.json; do \
      if [ -f "/context/data/processed/$f" ]; then \
        install -p -m 0644 "/context/data/processed/$f" data/processed/; \
      else \
        echo "WARNING: data/processed/$f is not in the build context"; \
      fi; \
    done

USER app
EXPOSE 8000
CMD ["uvicorn", "asx_grounded.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
