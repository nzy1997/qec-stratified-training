# MirrorQ Validator (`qec-stratified-training`)

Validator Contract v3 implementation for hosting the paper's four locked low-noise QEC decoding benchmark test sets on **MirrorQ** (`https://bench.qudeleap.com`).

## Local Conformance Verification

```bash
QEC_VALIDATOR_SMOKE=1 python /path/to/mirrorq-server/tools/validator_conformance.py \
  --command "python mirrorq_validator/validator.py" \
  --all-pairs \
  --changelog mirrorq_validator/CHANGELOG.md
```

For full locked-corpus verification against `dataset-v1/` (the 4 paper-locked 10M/20M test sets):

```bash
QEC_VALIDATOR_DATA_DIR=/path/to/dataset-v1 python /path/to/mirrorq-server/tools/validator_conformance.py \
  --command "python mirrorq_validator/validator.py" \
  --changelog mirrorq_validator/CHANGELOG.md
```

## Building the `linux/amd64` OCI Image

```bash
docker buildx build --platform linux/amd64 \
  --build-context data=/path/to/dataset-v1 \
  -f mirrorq_validator/Dockerfile \
  -t <registry>/<namespace>/qec-stratified-training:1.0.0 .
```
