FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends docker-cli \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app/console

ENV PYTHONUNBUFFERED=1
ENV BOT_CONSOLE_BIND=0.0.0.0
ENV BOT_CONSOLE_PORT=8090

EXPOSE 8090
CMD ["python3", "/app/console/core/console_app.py", "--host", "0.0.0.0", "--port", "8090", "--root-dir", "/app"]
