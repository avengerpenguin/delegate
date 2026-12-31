FROM python:3.15-slim AS base
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        wget gcc libc6-dev gpg curl gh git gawk ripgrep graphviz docker-cli kubectl awscli \
        openjdk-21-jdk-headless openjdk-25-jdk-headless maven npm pipx glab pre-commit \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip setuptools && \
    pip install .

COPY . .
RUN pip install --no-deps --no-build-isolation .

ENTRYPOINT ["python", "-m", "delegate"]
