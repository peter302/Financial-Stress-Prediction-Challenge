FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONPATH=/app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
ENV MODEL_URI=/app/model
COPY config config
COPY src src
COPY artifacts artifacts
COPY model model
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
