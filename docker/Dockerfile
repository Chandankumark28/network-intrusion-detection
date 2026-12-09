# NetGuard - FastAPI app with the trained Scikit-learn + TensorFlow models.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY app/ app/
COPY data_science/ data_science/
COPY models/ models/
COPY reports/figures/ reports/figures/

RUN useradd --create-home --uid 1000 nids && chown -R nids /app
USER nids

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
