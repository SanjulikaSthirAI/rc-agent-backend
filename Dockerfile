# syntax=docker/dockerfile:1.7
FROM python:3.11-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# --- Python dependencies (cached layer) ---
COPY pyproject.toml ./
RUN pip install --no-cache-dir .

# --- Application code ---
COPY app ./app
RUN pip install --no-cache-dir --no-deps .

# --- Non-root user ---
RUN useradd -m appuser
USER appuser

EXPOSE 8080

# Uvicorn serves the FastAPI app. No --reload in production.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
