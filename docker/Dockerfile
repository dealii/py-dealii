FROM dealii/dealii:v9.8.0-noble@sha256:07ee81e527aaa1278289c7e8e05439a674a13c129fb3c5f72c357fe875fa06d3

LABEL org.opencontainers.image.source="https://github.com/dealii/py-dealii" \
      org.opencontainers.image.description="Jupyter Notebook with deal.II 9.8.0 and UFL"

COPY --from=ghcr.io/astral-sh/uv:0.9.18@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 /uv /usr/local/bin/uv
USER dealii
ENV VIRTUAL_ENV=/home/dealii/.venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
RUN mkdir -p /home/dealii/notebooks && \
    uv venv --python /usr/bin/python3 "${VIRTUAL_ENV}" && \
    uv pip install --no-cache notebook==7.7.0 fenics-ufl==2026.3.0 fenics-basix==0.12.0 && \
    python -c "import site, sys, pathlib; pathlib.Path(site.getsitepackages()[0], 'dealii.pth').write_text('/usr/local/lib/python%d.%d/site-packages\\n' % sys.version_info[:2])" && \
    python -c "import PyDealII.Release, ufl, basix.ufl"

WORKDIR /home/dealii/notebooks
COPY --chown=dealii:dealii notebooks/Start.ipynb ./
EXPOSE 8888
CMD ["jupyter", "notebook", "--no-browser", "--ip=0.0.0.0", "--port=8888", "--ServerApp.port_retries=0", "--JupyterNotebookApp.default_url=/notebooks/Start.ipynb", "--ServerApp.custom_display_url=http://127.0.0.1:8888"]
