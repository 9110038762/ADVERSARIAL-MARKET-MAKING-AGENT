FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MM_LOG_LEVEL=ERROR

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile ./
COPY config/ ./config/
COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY data/ ./data/
COPY tests/ ./tests/
RUN mkdir -p results

EXPOSE 8501

CMD ["python", "-m", "src.main", "run"]
