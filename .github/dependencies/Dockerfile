ARG BASE_IMAGE=dealii/dealii:v9.8.0-noble@sha256:07ee81e527aaa1278289c7e8e05439a674a13c129fb3c5f72c357fe875fa06d3
FROM ghcr.io/astral-sh/uv:0.9.18@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 AS uv
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
LABEL org.opencontainers.image.source="https://github.com/dealii/py-dealii" \
      org.opencontainers.image.description="Build and notebook dependencies for py-dealii" \
      org.opencontainers.image.base.name="${BASE_IMAGE}"

USER root
RUN gmsh_version=$(dpkg-query -W -f='${Version}' libgmsh-dev) && \
    apt-get update && apt-get install -y --no-install-recommends \
      ccache libosmesa6 "python3-gmsh=${gmsh_version}" && \
    rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
COPY requirements.lock /opt/py-dealii/requirements.lock

USER dealii
WORKDIR /home/dealii
ENV VIRTUAL_ENV=/home/dealii/.venv \
    XDG_CACHE_HOME=/home/dealii/.cache \
    CCACHE_DIR=/home/dealii/.cache/ccache \
    PYTHONPATH="" \
    VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow \
    PYVISTA_OFF_SCREEN=true
ENV PATH="${VIRTUAL_ENV}/bin:/usr/lib/ccache:${PATH}"
RUN mkdir -p "$CCACHE_DIR" && \
    uv venv --python /usr/bin/python3 "$VIRTUAL_ENV" && \
    uv pip sync --no-cache --only-binary=:all: /opt/py-dealii/requirements.lock && \
    python -c "import pathlib, site, sys; pathlib.Path(site.getsitepackages()[0], 'dealii.pth').write_text('/usr/local/lib/python%d.%d/site-packages\\n' % sys.version_info[:2])" && \
    test -r /usr/lib/python3/dist-packages/gmsh.py && \
    ln -s /usr/lib/python3/dist-packages/gmsh.py \
      "$(python -c 'import site; print(site.getsitepackages()[0])')/gmsh.py"
