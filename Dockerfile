FROM python:3.12-slim

WORKDIR /app

# Copy only what's needed to resolve dependencies before the rest of the
# source, so dependency layers stay cached across code-only changes.
COPY pyproject.toml ./
COPY puma_rag ./puma_rag

RUN pip install --no-cache-dir -e '.[weaviate,api]'

ENTRYPOINT ["python", "-m", "puma_rag.cli"]
CMD ["--help"]
