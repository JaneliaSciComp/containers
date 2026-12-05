ARG BIGSTREAM_BRANCH=multipass-distributed
ARG BIGSTREAM_COMMIT=eeb038f
# pixi environment baked into the image: `fireants` adds torch + fireants
ARG PIXI_ENV=fireants

FROM ghcr.io/janeliascicomp/dask:2026.6.0-py12-ol9 AS builder
ARG BIGSTREAM_BRANCH
ARG BIGSTREAM_COMMIT
ARG PIXI_ENV

# git is needed to fetch bigstream and the git-pinned PyPI deps (fishspot, zarr-tools)
RUN dnf install -y git

ARG PIXI_VERSION=v0.84.1
RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} PIXI_HOME=/opt/pixi bash
ENV PATH=/opt/pixi/bin:${PATH}

WORKDIR /app/bigstream

# get bigstream from the specified commit
RUN git clone --branch ${BIGSTREAM_BRANCH} --depth 1 --progress https://github.com/JaneliaSciComp/bigstream.git . \
 && git reset --hard ${BIGSTREAM_COMMIT} \
 && echo ${BIGSTREAM_COMMIT} > .commit \
 && rm -rf .git resources

# install the locked pixi environment (bigstream is an editable install
# pointing at /app/bigstream, so the final image uses the same path)
RUN pixi install --locked -e ${PIXI_ENV} \
 && pixi clean cache -y

FROM ghcr.io/janeliascicomp/dask:2026.6.0-py12-ol9
ARG PIXI_ENV

LABEL software="BigStream"
LABEL version="5"
LABEL base_image="janeliascicomp/dask:2026.6.0-py12-ol9"
LABEL software.version="5.6.0-omezarr-dask2026.6.0-py12-ol9-torch"
LABEL about.summary="A wrapper of several SimpleITK algorithms for running blockwise image registration."
LABEL about.home="https://github.com/JaneliaSciComp/bigstream"
LABEL about.license="BSD-3-Clause"
LABEL about.tags="implemented-in::python"
LABEL conda_forge.minforge.version="26.3.2-2"
LABEL python.version="3.12"
LABEL extra.identifiers.biotools=SimpleITK,BigStream
LABEL bioimagetools.image.authors="fleishmang@janelia.hhmi.org,goinac@janelia.hhmi.org,rokickik@janelia.hhmi.org"

RUN dnf install -y mesa-libGL \
 && dnf clean all \
 && rm -rf /var/cache/dnf

WORKDIR /app/bigstream

ENV ITK_THREADS=
ENV MKL_NUM_THREADS=
ENV NUM_MKL_THREADS=
ENV OPENBLAS_NUM_THREADS=
ENV OPENMP_NUM_THREADS=
ENV OMP_NUM_THREADS=

ENV PYTHONPATH=/app/bigstream
ENV ITKWASM_CACHE_DIR=/tmp

# source, .commit and the pixi env, all at the same path as in the builder
COPY --from=builder /app/bigstream /app/bigstream

# the pixi env goes first on PATH so python and dask resolve to it
# rather than to the base image's conda env
ENV PATH=/app/bigstream/.pixi/envs/${PIXI_ENV}/bin:${PATH}

RUN python -c "import SimpleITK as sitk; print('SITK with Elastix support' if hasattr(sitk, 'ElastixImageFilter') else 'SITK without Elastix support')"
RUN python -c "import torch, fireants; print(f'torch {torch.__version__}, CUDA build {torch.version.cuda}')"
