FROM mcr.microsoft.com/playwright/python:v1.50.0-noble

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

COPY pyproject.toml README.md opencode.json ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install . && \
    playwright install chromium

ENTRYPOINT ["omni"]
CMD ["doctor"]
