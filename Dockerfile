# A service image that runs the tests during the build.
#
# Shipping an image whose tests were run somewhere else is how a broken build reaches production with a green badge. The
# test step here runs the same command a developer runs, on the same code, and the image does not exist if it fails.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN pip install --upgrade pip && pip install ".[dev,api]"

FROM base AS check
RUN ruff check . && ruff format --check . && mypy && python -m pytest -q

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY --from=base /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=base /usr/local/bin /usr/local/bin
COPY --from=base /app /app
RUN useradd --create-home --uid 10001 reid
USER reid
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "reid.api:app", "--host", "0.0.0.0", "--port", "8000"]
