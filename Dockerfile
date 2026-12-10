# The web app (reader page + /api/ask + the MCP server at /mcp), with the library's text baked in.
#
#   docker build -t companion .
#   docker run -p 8000:8000 --env-file .env companion   page: http://localhost:8000  MCP: /mcp
#
# Baked in: config/ (the manifest and the verified split of every book), data/chunks/ (each
# book's chunks, from `python -m companion.library build`), and Monte Cristo's original
# one-book stores (data/qdrant/1184, data/extraction/1184), and data/vectors/ (each book's
# vectors as one small numpy file: exact search in memory, no vector server). A Qdrant
# Cloud collection is optional (QDRANT_URL, QDRANT_API_KEY at run time).
# Keys come from the environment at run time, never the image. Without GEMINI_API_KEY the
# page, search and /mcp still work; only /api/ask is switched off.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 PORT=8000
WORKDIR /app
RUN useradd --create-home app

# Dependencies first, so code changes don't reinstall them (Docker caches this layer).
COPY pyproject.toml ./
RUN mkdir -p src/companion && touch src/companion/__init__.py \
    && pip install -e ".[store,serve,web,monitor]" \
    && chown -R app /app

# Everything from here runs as a normal user, not root.
USER app

# Download the embedding model at build time: the container then starts with no network.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='data/models')"

COPY --chown=app config ./config
COPY --chown=app src ./src
COPY --chown=app data/chunks ./data/chunks
COPY --chown=app data/vectors ./data/vectors
COPY --chown=app data/qdrant/1184 ./data/qdrant/1184
COPY --chown=app data/extraction ./data/extraction

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=3)"

CMD ["python", "-m", "companion.web.app"]
