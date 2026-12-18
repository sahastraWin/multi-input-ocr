FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt
COPY main.py ./
COPY assets ./assets
COPY src ./src
COPY experiments ./experiments
COPY benchmarks ./benchmarks
RUN useradd --create-home app && mkdir var && chown app var
USER app

EXPOSE 8060
HEALTHCHECK --interval=5s --timeout=8s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8060/api/health')"
CMD ["python", "main.py", "serve", "--host", "0.0.0.0"]
