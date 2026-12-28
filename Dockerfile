FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONPATH=/app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY config config
COPY src src
COPY scripts scripts
CMD ["python", "-c", "import config.config, src.data, src.features, src.model; print('image works')"]
