# Serves app.py on Hugging Face Spaces (Docker SDK). Also runs locally:
#   docker build -t gesture-classifier . && docker run --rm -p 7860:7860 gesture-classifier
FROM python:3.13-slim

# Spaces run the container as UID 1000, so everything the app writes must belong to that user.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR $HOME/app

# The default Linux torch wheel pulls in several GB of CUDA libraries; the Space only has a CPU. pip picks the
# "+cpu" build because it sorts above the plain version, and it still satisfies the "torch==2.15.0" pin (as in CI).
COPY --chown=user requirements.txt requirements-serve.txt ./
RUN pip install --user --extra-index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch torchvision \
    && pip install --user -c requirements.txt -r requirements-serve.txt

# The weights are gitignored; fetch the same release CI tests against and check it against the pinned hashes.
ARG MODEL_RELEASE_URL=https://github.com/nhablani99/image_classifier/releases/download/test-model-2026-11-27
ARG MODEL_DIR=data/2026-11-27_03-12-17
COPY --chown=user tests/model_files.sha256 ./model_files.sha256
RUN mkdir -p "$MODEL_DIR" \
    && for f in $(grep -v '^#' model_files.sha256 | awk '{print $2}'); do \
         curl -fsSL --retry 3 --retry-delay 2 -o "$f" "$MODEL_RELEASE_URL/$(basename "$f")" || exit 1; \
       done \
    && grep -v '^#' model_files.sha256 | sha256sum --check --strict

COPY --chown=user *.py ./
COPY --chown=user static ./static

# Registers the downloaded model as v1 and activates it (loads it and runs the smoke test), so a broken model fails
# the build instead of the running Space. The source folder is then redundant: the registry holds its own copy.
RUN python register_model.py "$MODEL_DIR" --notes "notebook baseline (resnet18d, 99.4% val acc)" --activate \
    && rm -rf "$MODEL_DIR"

# Public demo: never store uploads (photos of people). A threshold of 0 and a rate of 0 log nothing.
# Set LABEL_TOKEN as a Space secret to lock /label; ADMIN_API_KEY stays unset so model switching is disabled.
ENV LOW_CONFIDENCE_THRESHOLD=0 \
    RANDOM_LOG_RATE=0

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
