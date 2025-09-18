FROM python:3.9-slim
ENV PYTHONUNBUFFERED 1
RUN apt update && apt install -y \
    vim \
    wget \
    curl \
    procps \
    iproute2 \
    git \
    && rm -fr /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
ADD . /app
WORKDIR /app
