FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

RUN uv pip install --system --no-cache \
    fastapi uvicorn[standard] pydantic-settings \
    "sqlalchemy[asyncio]" aiomysql cryptography \
    redis "elasticsearch[async]>=8.15,<9" aiohttp \
    aiokafka boto3 numpy onnxruntime

COPY app ./app
COPY migrations ./migrations
COPY scripts ./scripts

EXPOSE 8091
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8091"]
