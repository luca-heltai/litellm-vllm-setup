FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    git \
    openssl \
    ca-certificates \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel

RUN pip install \
    "litellm[proxy]" \
    "litellm[extra_proxy]" \
    "prisma" \
    "psycopg2-binary" \
    "opentelemetry-api" \
    "opentelemetry-sdk"

RUN python -m prisma generate \
    --schema /usr/local/lib/python3.11/site-packages/litellm/proxy/schema.prisma

WORKDIR /app
ENV PYTHONPATH=/app

EXPOSE 4000

ENTRYPOINT ["litellm"]
