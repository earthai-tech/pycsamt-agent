# E5 replay environment 3: Debian (python:3.11-slim), pip wheels (OpenBLAS),
# Debian gfortran 12 build of the vendored Occam2D. pyCSAMT comes from the
# git-tracked files at the frozen commit (see build.sh).
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends gfortran make && rm -rf /var/lib/apt/lists/*
COPY src/ /opt/pycsamt-src/
RUN pip install /opt/pycsamt-src "pyproj>=3.3" \
    && cd /opt/pycsamt-src/pycsamt/models/occam2d/_source \
    && make FC90=gfortran "FCFLAGS=-O2 -ffree-line-length-none -fallow-argument-mismatch" \
    && install -m 755 Occam2D /usr/local/bin/Occam2D \
    && rm -rf /opt/pycsamt-src \
    && python -c "import pycsamt.site, numpy; print('ok', numpy.__version__)"
USER 65534:65534
WORKDIR /work
