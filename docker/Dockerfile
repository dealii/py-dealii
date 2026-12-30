# Runtime and notebook CI read this same pinned index reference.
ARG BASE_IMAGE=ghcr.io/dealii/py-dealii-dependencies:9.8.0@sha256:71073fd23adf61980d6f3e1269d779003e67ab9c130933f0ed2d207a0f7049a1
FROM ${BASE_IMAGE} AS base

FROM base AS wheels
ARG BUILD_JOBS=2
ENV CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    CMAKE_ARGS="-DBUILD_TESTING=OFF -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache" \
    CCACHE_DIR=/home/dealii/.cache/ccache \
    CCACHE_BASEDIR=/home/dealii \
    SKBUILD_BUILD_DIR=/home/dealii/build/runtime \
    SKBUILD_BUILD_VERBOSE=true \
    CXXFLAGS="-ffile-prefix-map=/home/dealii/source=/py-dealii/source -ffile-prefix-map=/home/dealii/build=/py-dealii/build"
WORKDIR /home/dealii/source
COPY --chown=dealii:dealii compiler/ ./compiler/
COPY --chown=dealii:dealii runtime/ ./runtime/
# Only wheels cross into the final stage. Ignore host build products as well.
RUN --network=none --mount=type=cache,id=py-dealii-ccache,target=/home/dealii/.cache/ccache,uid=1001,gid=1001 \
    test "$BUILD_JOBS" -ge 1 && test "$BUILD_JOBS" -le 6 && \
    uv build --offline --wheel --no-build-isolation --out-dir /home/dealii/wheels ./compiler && \
    uv build --offline --wheel --no-build-isolation --out-dir /home/dealii/wheels ./runtime && \
    ccache --show-stats

FROM base AS notebook

LABEL org.opencontainers.image.source="https://github.com/dealii/py-dealii" \
      org.opencontainers.image.description="Jupyter Notebook with deal.II 9.8.0, UFL and PyVista"

RUN --network=none --mount=type=bind,from=wheels,source=/home/dealii/wheels,target=/wheels \
    mkdir -p /home/dealii/notebooks && \
    uv pip install --offline --strict /wheels/*.whl && \
    python -c "import dealii, dealii._native, dealii_ufl, PyDealII.Release, ufl, basix.ufl"

WORKDIR /home/dealii/notebooks
COPY --chown=dealii:dealii notebooks/Start.ipynb notebooks/Poisson.ipynb ./
EXPOSE 8888
CMD ["jupyter", "notebook", "--no-browser", "--ip=0.0.0.0", "--port=8888", "--ServerApp.port_retries=0", "--JupyterNotebookApp.default_url=/notebooks/Start.ipynb", "--ServerApp.custom_display_url=http://127.0.0.1:8888"]
