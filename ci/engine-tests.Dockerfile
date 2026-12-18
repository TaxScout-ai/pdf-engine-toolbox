# syntax=docker/dockerfile:1
# TAX-14279: the engine tests as a build step, so they run on a runner with no
# Docker daemon (our self-hosted builder reaches only a shared BuildKit). The
# same checks as the old `docker run`: the engine image built from this
# commit's Dockerfile, no network, the checkout mounted read-only on /src.
# `engine` is the named context ci/docker-bake.hcl points at that image.
FROM engine
ENV PYTHONPATH=/opt/opencv-headless:/src \
    OCR_QUEUE_KEY=ci-test-only \
    REQUIRE_REAL_OCR=1
WORKDIR /src
RUN --network=none --mount=type=bind,target=/src \
    python -m pytest -q -p no:cacheprovider -rfEX --durations=15 tests
