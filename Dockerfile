FROM python:3.12-slim-bookworm
WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt \
    && useradd --create-home --uid 10001 router \
    && mkdir .state && chown router:router .state
COPY data/ data/
COPY eval/ eval/
COPY app/ app/
COPY router/ router/
COPY pipeline/ pipeline/
COPY dags/ dags/
COPY scripts/ scripts/
ARG CODE_REF
ENV CODE_REF=${CODE_REF}
USER router
RUN python -m pipeline run --variant stable --execution previous \
    && python -m pipeline run --variant candidate --execution selected
EXPOSE 8000
HEALTHCHECK --start-period=15s --interval=10s --timeout=4s --retries=5 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
