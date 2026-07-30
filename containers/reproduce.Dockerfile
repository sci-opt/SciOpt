FROM python:3.12-slim

RUN python -m pip install --no-cache-dir uv
WORKDIR /artifact
COPY . /artifact

ENV UV_CACHE_DIR=/artifact/.uv-cache
ENV MPLCONFIGDIR=/artifact/.cache/matplotlib
RUN uv sync --frozen --no-dev

CMD ["uv", "run", "--no-sync", "sciopt-reproduce", "verify", "--offline"]
