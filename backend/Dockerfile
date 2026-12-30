FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt "psycopg[binary]>=3.2" "rank-bm25>=0.2.2" "httpx>=0.27"

COPY ml_engine /app/ml_engine
COPY nlp_engine /app/nlp_engine
COPY rag_engine /app/rag_engine
COPY correlation_engine /app/correlation_engine
COPY intelligence_engine /app/intelligence_engine
COPY backend /app/backend

EXPOSE 8000
CMD ["python", "backend/manage.py", "runserver", "0.0.0.0:8000"]
