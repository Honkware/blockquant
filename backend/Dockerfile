FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps -e /app

FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src

WORKDIR /app

RUN groupadd --system blockquant \
    && useradd --system --gid blockquant --create-home --home-dir /home/blockquant blockquant

COPY --from=builder /opt/venv /opt/venv
COPY --chown=blockquant:blockquant pyproject.toml gpu_table.json arch_support.json ./
COPY --chown=blockquant:blockquant templates ./templates
COPY --chown=blockquant:blockquant src ./src

RUN mkdir -p /data /home/blockquant/.ssh \
    && chown -R blockquant:blockquant /data /home/blockquant

USER blockquant

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=8).read()"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
