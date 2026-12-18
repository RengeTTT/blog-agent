FROM python:3.12-slim AS build
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1
ENV UV_INDEX_URL=http://mirrors.tencentyun.com/pypi/simple
COPY requirements.txt requirements-prod.txt ./

RUN pip install uv -i http://mirrors.tencentyun.com/pypi/simple \
        --trusted-host mirrors.tencentyun.com \
    && uv pip install --system --no-cache \
        --target=/install \
        -r requirements.txt -r requirements-prod.txt

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=build /install /usr/local
COPY app ./app
COPY scripts ./scripts
COPY pyproject.toml ./
RUN useradd -r -u 10001 agent && chown -R agent:agent /app
USER agent
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=10 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1
CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "-w", "2", "--threads", "8", "--timeout", "120", "-b", "0.0.0.0:8000", "app.main:app"]