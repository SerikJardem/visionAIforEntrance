FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    cmake \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV INSIGHTFACE_HOME=/opt/insightface
ENV INSIGHTFACE_MODEL=buffalo_l
COPY scripts/prefetch_insightface.py /tmp/prefetch_insightface.py
RUN mkdir -p /opt/insightface && python /tmp/prefetch_insightface.py && rm /tmp/prefetch_insightface.py

COPY app ./app

ENV PORT=8080
ENV USER_DB_PATH=/tmp/sj-test-vision-users.db
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
