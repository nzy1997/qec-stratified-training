FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QEC_VALIDATOR_DATA_DIR=/data

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY mirrorq_validator ./mirrorq_validator

RUN python -m pip install --no-cache-dir numpy scipy stim pymatching && \
    python -m pip install --no-cache-dir --no-deps .

# Bake the 4 locked paper test sets + precomputed validator_fingerprints.json into /data
# Build context must include data/test/<scene> when building the production image:
#   docker buildx build --platform linux/amd64 --build-context data=path/to/dataset-v1 ...
COPY --from=data test /data/test
COPY --from=data validator_fingerprints.json /data/validator_fingerprints.json

ENTRYPOINT ["python", "/app/mirrorq_validator/validator.py"]
