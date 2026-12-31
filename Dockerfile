FROM python:3.15-slim AS base
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        wget gcc libc6-dev gpg curl gh git gawk ripgrep graphviz docker-cli kubectl awscli \
        openjdk-21-jdk-headless openjdk-25-jdk-headless maven npm pipx glab pre-commit \
        python3-pytest \
    && rm -rf /var/lib/apt/lists/*

RUN gh config set git_protocol https --host github.com \
    && git config --system credential.https://github.com.helper '' \
    && git config --system --add credential.https://github.com.helper '!gh auth git-credential'

COPY pyproject.toml ./
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_AUTODELEGATE=0.0.0.0
RUN pip install --upgrade pip setuptools setuptools-scm && \
    pip install .

COPY . .
RUN pip install --no-deps --no-build-isolation .

ENTRYPOINT ["python", "-m", "delegate"]
