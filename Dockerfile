FROM python:3.12-slim AS build
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST=
ARG UV_INDEX_URL=https://pypi.org/simple
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1
ENV UV_INDEX_URL=${UV_INDEX_URL}
COPY requirements.txt requirements-prod.txt ./

RUN if [ -n "$PIP_TRUSTED_HOST" ]; then \
        pip install uv -i "$PIP_INDEX_URL" --trusted-host "$PIP_TRUSTED_HOST"; \
    else \
        pip install uv -i "$PIP_INDEX_URL"; \
    fi \
    && uv pip install --system --no-cache \
        --prefix=/install \
        -r requirements.txt -r requirements-prod.txt

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=build /install /usr/local
COPY app ./app
COPY scripts ./scripts
COPY pyproject.toml ./
RUN useradd -r -u 10001 agent \
    && mkdir -p /tmp/prometheus \
    && chmod 700 /tmp/prometheus \
    && chown -R agent:agent /app /tmp/prometheus
USER agent
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=10 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1
CMD ["sh", "-c", "PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus exec gunicorn -c app/gunicorn_conf.py app.main:app"]
