# Dockerfile - packages IncidentIQ into a container image.
#
# Build:  docker build -t incidentiq .
# Run:    docker run --env-file .env -p 8000:8000 incidentiq
#
# The API key is passed at RUNTIME (--env-file .env). It is never copied
# into the image (.env is listed in .dockerignore).

FROM python:3.12-slim

# Don't write .pyc files; print logs immediately instead of buffering them.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install CPU-only PyTorch first (much smaller than the default GPU build),
# then the rest of the dependencies. Copying requirements.txt on its own
# lets Docker cache this slow step when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so the container starts fast
# and doesn't need internet access for embeddings.
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# Copy the application code and the sample dataset.
COPY app/ app/
COPY data/ data/

# Run as a non-root user for safety.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
