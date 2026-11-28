FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 10001 aic
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY webui ./webui
COPY alembic ./alembic
COPY alembic.ini pyproject.toml ./
COPY scripts ./scripts
RUN mkdir -p data logs && chown -R aic:aic /app
USER aic
EXPOSE 8000 5000
# API (default). The web UI service overrides the command: python -m webui
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["sh", "-c", "alembic upgrade head && uvicorn src.api.app:create_app --factory --host 0.0.0.0 --port 8000"]
