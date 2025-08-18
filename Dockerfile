# Minimal Dockerfile for CPU-only deployment
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PORT=8080

# system deps for common audio/video libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt

EXPOSE ${PORT}

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "${PORT}"]
