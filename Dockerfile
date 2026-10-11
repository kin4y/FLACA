# FLACA as a container: Oracle Cloud Always Free (Ampere A1, linux/arm64), Hugging Face
# Spaces (linux/amd64) or any Docker host. Every dependency installs from prebuilt wheels
# on both architectures; nothing is compiled.
#
#   docker build -t flaca --build-arg FLACA_GIT_HASH=$(git rev-parse --short HEAD) .
#   docker build -t flaca --build-arg WITH_SMART=1 ...    # with the optional smart selection
#   docker run -d -p 8000:7860 -v flaca-models:/home/user/models flaca
#
# The smart-selection model (about 45 MB) is never part of the image: it is downloaded on
# first use into FLACA_MODELS_DIR, a volume, so it survives image updates.

FROM python:3.13-slim

ARG WITH_SMART=0
ARG FLACA_GIT_HASH=unknown

# Hugging Face Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    FLACA_ENABLE_MESH=0 \
    FLACA_MODELS_DIR=/home/user/models \
    FLACA_GIT_HASH=${FLACA_GIT_HASH} \
    FORWARDED_ALLOW_IPS="*"
# FORWARDED_ALLOW_IPS: uvicorn trusts the X-Forwarded-* headers of the proxy in front
# (Caddy, Hugging Face), so FLACA knows it is served over HTTPS (secure token cookie).

WORKDIR /home/user/app
COPY --chown=user requirements.txt requirements-optional.txt ./
RUN pip install --no-cache-dir --user -r requirements.txt \
 && if [ "$WITH_SMART" = "1" ]; then pip install --no-cache-dir --user -r requirements-optional.txt; fi

COPY --chown=user . .
RUN mkdir -p /home/user/models temp_uploads static_results
VOLUME ["/home/user/models"]

EXPOSE 7860
# One worker: sessions live in this process's memory
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
