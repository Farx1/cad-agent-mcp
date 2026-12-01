FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake libgl1 libglu1-mesa libxrender1 libxext6 libx11-6 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY cadmcp cadmcp
COPY agent agent
COPY eval eval
COPY api api
COPY geomcheck geomcheck
COPY scripts scripts
RUN pip install --no-cache-dir -e ".[dev]" && python scripts/build_geomcheck.py

# Unprivileged user; the agent only writes to /app/out and /app/traces.
RUN useradd --create-home agent && mkdir -p out traces && chown agent out traces
USER agent

EXPOSE 8080
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8080"]
