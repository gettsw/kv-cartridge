# kv-cartridge operator proxy (OpenAI-compatible, cartridge + text modes), CUDA 12.8.
#   docker compose up --build        (see docker-compose.yml)
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/hf-cache
RUN pip install torch --index-url https://download.pytorch.org/whl/cu128

WORKDIR /app
COPY pyproject.toml README.md ./
COPY kv_cartridge ./kv_cartridge
RUN pip install ".[proxy]"

# Non-root: the Ed25519 operator key and curation.db live on the /data volume.
RUN useradd --create-home --uid 1000 kvop && mkdir -p /data /hf-cache && chown kvop /data /hf-cache
USER kvop
VOLUME ["/data", "/hf-cache"]
EXPOSE 8000

ENTRYPOINT ["python", "-m", "kv_cartridge.proxy", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/data"]
CMD ["--local-model", "Qwen/Qwen2.5-1.5B-Instruct", "--consolidation-mode", "idle", "--distiller-mode", "llm"]
