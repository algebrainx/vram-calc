FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/algebrainx/vram-calc"
LABEL org.opencontainers.image.licenses="MIT"

RUN useradd --create-home --uid 10001 app

COPY vramcalc.py /app/vramcalc.py

WORKDIR /work
USER app
ENTRYPOINT ["python", "/app/vramcalc.py"]
