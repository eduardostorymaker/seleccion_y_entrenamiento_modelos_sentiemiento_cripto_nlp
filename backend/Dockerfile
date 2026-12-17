# Backend FastAPI + Motor Ensemble Offline (Compatible con Google Cloud Run y Docker local)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MOTOR_DEVICE=cpu \
    MOTOR_PRELOAD=1 \
    PORT=8000

WORKDIR /app

# Dependencias de sistema mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 1) Instalar PyTorch CPU (mucho más ligero para Cloud Run CPU; ~200 MB vs 2.8 GB CUDA)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2) Instalar el resto de dependencias Python
COPY requirements.txt ./
RUN grep -v -E '^\s*torch(\b|[>=<])' requirements.txt > requirements-no-torch.txt \
    && pip install --no-cache-dir -r requirements-no-torch.txt \
    && pip install --no-cache-dir pyarrow

# 3) Copiar código, esquema SQL, datos Parquet (respaldo) y los 4 modelos offline
COPY app ./app
COPY db ./db
COPY data/noticias_google_news_ner.parquet ./data/noticias_google_news_ner.parquet
COPY data/precios ./data/precios
COPY motor ./motor

EXPOSE 8000

# Compatible con GCP Cloud Run (inyecta $PORT=8080) y con Docker local ($PORT=8000)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
