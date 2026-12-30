FROM dealii/dealii:v9.8.0-noble@sha256:07ee81e527aaa1278289c7e8e05439a674a13c129fb3c5f72c357fe875fa06d3 AS base

USER root
RUN apt-get update && apt-get install -y --no-install-recommends ccache && \
    rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.18@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 /uv /usr/local/bin/uv
USER dealii
RUN mkdir -p /home/dealii/.cache/ccache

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
RUN --mount=type=cache,id=py-dealii-ccache,target=/home/dealii/.cache/ccache,uid=1001,gid=1001 \
    test "$BUILD_JOBS" -ge 1 && test "$BUILD_JOBS" -le 6 && \
    uv build --wheel --out-dir /home/dealii/wheels ./compiler && \
    uv build --wheel --out-dir /home/dealii/wheels ./runtime && \
    ccache --show-stats

FROM base AS notebook

LABEL org.opencontainers.image.source="https://github.com/dealii/py-dealii" \
      org.opencontainers.image.description="Jupyter Notebook with deal.II 9.8.0, UFL and PyVista"

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 && \
    rm -rf /var/lib/apt/lists/*
USER dealii

ENV VIRTUAL_ENV=/home/dealii/.venv
ENV PATH="${VIRTUAL_ENV}/bin:/usr/lib/ccache:${PATH}"
ENV VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow \
    PYVISTA_OFF_SCREEN=true
RUN --mount=type=bind,from=wheels,source=/home/dealii/wheels,target=/wheels \
    mkdir -p /home/dealii/notebooks && \
    uv venv --python /usr/bin/python3 "${VIRTUAL_ENV}" && \
    uv pip install --no-cache notebook==7.7.0 fenics-ufl==2026.3.0 fenics-basix==0.12.0 \
        pyvista==0.46.4 vtk==9.5.2 /wheels/*.whl && \
    python -c "import pathlib, site, sys; pathlib.Path(site.getsitepackages()[0], 'dealii.pth').write_text('/usr/local/lib/python%d.%d/site-packages\\n' % sys.version_info[:2])" && \
    python -c "import dealii, dealii._native, dealii_ufl, PyDealII.Release, ufl, basix.ufl"

WORKDIR /home/dealii/notebooks
COPY --chown=dealii:dealii notebooks/Start.ipynb notebooks/Poisson.ipynb ./
EXPOSE 8888
CMD ["jupyter", "notebook", "--no-browser", "--ip=0.0.0.0", "--port=8888", "--ServerApp.port_retries=0", "--JupyterNotebookApp.default_url=/notebooks/Start.ipynb", "--ServerApp.custom_display_url=http://127.0.0.1:8888"]
