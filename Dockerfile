# The spoiler-safe MCP server over HTTP, with the book's stores baked in.
#
#   docker build -t companion .
#   docker run -p 8000:8000 companion                 MCP endpoint: http://localhost:8000/mcp
#
# Needs data/chunks/<book>.json, data/qdrant/<book>/ and data/extraction/<book>/ from
# `python -m companion.store.cli build` and the extraction run. The API key is NOT in the
# image: the MCP server needs none (it only searches); the agent gets it at run time.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 PORT=8000
WORKDIR /app
RUN useradd --create-home app

# Dependencies first, so code changes don't reinstall them (Docker caches this layer).
COPY pyproject.toml ./
RUN mkdir -p src/companion && touch src/companion/__init__.py \
    && pip install -e ".[store,serve]" \
    && chown -R app /app

# Everything from here runs as a normal user, not root.
USER app

# Download the embedding model at build time: the container then starts with no network.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='data/models')"

COPY --chown=app config ./config
COPY --chown=app src ./src
COPY --chown=app data/chunks ./data/chunks
COPY --chown=app data/qdrant ./data/qdrant
COPY --chown=app data/extraction ./data/extraction

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import socket,os; socket.create_connection(('127.0.0.1', int(os.environ['PORT'])), 3)"

CMD ["python", "-m", "companion.tools.mcp_server", "--http", "--root", "/app"]
