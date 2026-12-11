FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/app/src \
    CONFIG_PATH=src/config.docker.yaml \
    API_URL=http://127.0.0.1:8003/search \
    PORT=8501

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY docker/requirements.txt docker/requirements.txt
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r docker/requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')" \
 && chown -R app:app /app

COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app --chmod=755 docker/start.sh docker/start.sh
COPY --chown=app:app src/__init__.py src/backend.py src/frontend.py src/qdrant.py src/content_generator.py src/config.yaml src/config.docker.yaml src/
COPY --chown=app:app src/llm src/llm
COPY --chown=app:app src/dao/document_database.py src/dao/
COPY --chown=app:app src/models src/models
COPY --chown=app:app src/prompts src/prompts
COPY --chown=app:app src/utils src/utils

ENV HF_HUB_OFFLINE=1
USER app
WORKDIR /app/src
EXPOSE 8501

CMD ["/app/docker/start.sh"]
