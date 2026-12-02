# syntax=docker/dockerfile:1.7
# API (FastAPI) and Virtual Camera simulator share this image.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10
# HTTPS mirror + retries: plain-HTTP access to deb.debian.org is refused on some networks.
ARG DEBIAN_MIRROR=https://deb.debian.org
RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/base.txt requirements/api.txt requirements/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements/api.txt
COPY trafficlens trafficlens
COPY config config
EXPOSE 8000
CMD ["uvicorn", "trafficlens.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]