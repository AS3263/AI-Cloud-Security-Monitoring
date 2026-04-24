
FROM python:3.10-slim

LABEL maintainer="Ashwin Krishna Sunil Pazhukkaparambil"
LABEL project="AI Cloud Security Monitoring Platform"
LABEL university="Anglia Ruskin University — BEng Computer Science 2026"

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements_api.txt

COPY api_service.py       \
     config_loader.py     \
     preprocessing.py     \
     model_manager.py     \
     logger.py            \
     evaluation.py        \
     main.py              \
     realtime.py          \
     simulate_realtime.py \
     ./

COPY models/  models/
COPY config/  config/

# bake trained models into image
COPY models_saved/ models_saved/

# include preprocessed cache if it exists
COPY data_cache/  data_cache/

RUN mkdir -p logs results

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=10s --start-period=90s --retries=5 \
  CMD python -c \
    "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
  || exit 1

CMD ["uvicorn", "api_service:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info"]