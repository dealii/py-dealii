# Runtime, notebook and Pages CI read this same pinned index reference.
ARG BASE_IMAGE=ghcr.io/dealii/py-dealii-dependencies:9.8.0-gmsh-4.12.1-issue195@sha256:028f976cf73b9c86347b0ddafa86fab8c63360b8cd41a7462076f51c785dd598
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
# Keep the reuse key sensitive to runtime/compiler sources, even when their
# package versions have not changed.
RUN { printf '%s\n' "$CMAKE_ARGS" "$CXXFLAGS"; \
      find compiler runtime -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; \
    } | sha256sum > /home/dealii/source-id
RUN --network=none --mount=type=cache,id=py-dealii-ccache,target=/home/dealii/.cache/ccache,uid=1001,gid=1001 \
    test "$BUILD_JOBS" -ge 1 && test "$BUILD_JOBS" -le 6 && \
    uv build --offline --wheel --no-build-isolation --out-dir /home/dealii/wheels ./compiler && \
    uv build --offline --wheel --no-build-isolation --out-dir /home/dealii/wheels ./runtime && \
    ccache --show-stats

FROM base AS installed
ENV PYVISTA_JUPYTER_BACKEND=static
RUN --network=none --mount=type=bind,from=wheels,source=/home/dealii/wheels,target=/wheels \
    uv pip install --offline --strict /wheels/*.whl && \
    python -c "import dealii, dealii._native, dealii_ufl, PyDealII.Release, ufl, basix.ufl, gmsh"

FROM scratch AS verified-notebooks
FROM scratch AS notebook-mpi-wheels

FROM installed AS notebook-runtime
RUN --network=none --mount=type=bind,from=notebook-mpi-wheels,target=/mpi-wheels \
    if test -n "$(find /mpi-wheels -maxdepth 1 -name '*.whl' -print -quit)"; then \
        uv pip install --offline --strict --no-deps /mpi-wheels/*.whl && \
        python -c "from mpi4py import MPI; print(MPI.Get_library_version())"; \
    fi

FROM notebook-runtime AS contents
ARG BASE_IMAGE
ARG NOTEBOOK_BASE_ID=${BASE_IMAGE}
WORKDIR /home/dealii/notebook-source
COPY --chown=dealii:dealii notebooks/Start.ipynb notebooks/Poisson.ipynb ./notebooks/
COPY --chown=dealii:dealii site/catalog/catalog.json site/catalog/upstream.json site/catalog/guides.schema.json ./site/catalog/
COPY --chown=dealii:dealii site/scripts/tutorial-guides.json ./site/scripts/
COPY --chown=dealii:dealii examples/ ./examples/
COPY --chown=dealii:dealii scripts/tutorial_catalog.py scripts/guide_catalog.py scripts/generate_notebooks.py scripts/notebook_execution.py scripts/notebook_kernel.py scripts/notebook_mpi.py scripts/notebook_reuse.py ./scripts/
COPY --chown=dealii:dealii scripts/notebook_series.py scripts/notebook_webm.py ./scripts/
COPY --chown=dealii:dealii docker/notebook_downloads.py docker/notebook_index.py ./docker/
RUN --network=none --mount=type=bind,from=verified-notebooks,target=/verified \
    --mount=type=bind,from=wheels,source=/home/dealii/source-id,target=/source-id \
    (printf '%s\n' "$NOTEBOOK_BASE_ID"; cat /source-id) > /home/dealii/.notebook-runtime-id && \
    PYTHONPATH="$PWD" python docker/notebook_downloads.py --repository "$PWD" \
        --destination /home/dealii/notebooks --seed /verified \
        --runtime-id /home/dealii/.notebook-runtime-id \
        --smoke-target /home/dealii/.notebook-smoke-target && \
    cp notebooks/Poisson.ipynb /home/dealii/notebooks/

FROM notebook-runtime AS notebook
LABEL org.opencontainers.image.source="https://github.com/dealii/py-dealii" \
      org.opencontainers.image.description="Jupyter Notebook with deal.II 9.8.0, UFL and PyVista"

WORKDIR /home/dealii/notebooks
COPY --from=contents --chown=dealii:dealii /home/dealii/notebooks/ ./
COPY --from=contents --chown=dealii:dealii /home/dealii/.notebook-runtime-id /home/dealii/.notebook-smoke-target /home/dealii/
EXPOSE 8888
CMD ["jupyter", "notebook", "--no-browser", "--ip=0.0.0.0", "--port=8888", "--ServerApp.port_retries=0", "--JupyterNotebookApp.default_url=/notebooks/Start.ipynb", "--ServerApp.custom_display_url=http://127.0.0.1:8888"]
