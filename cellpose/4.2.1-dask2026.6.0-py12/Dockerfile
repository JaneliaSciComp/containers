ARG CELLPOSE_TOOLS_BRANCH=main
ARG CELLPOSE_TOOLS_COMMIT=d5462bf

FROM ghcr.io/janeliascicomp/dask:2026.6.0-py12-ol9 AS builder
ARG CELLPOSE_TOOLS_BRANCH
ARG CELLPOSE_TOOLS_COMMIT

# git is needed to fetch cellpose-tools and the git-pinned PyPI deps
# (zarr-tools, dinov3); the development tools for any source builds
RUN dnf install -y git \
 && dnf group install -y "Development Tools"

ARG PIXI_VERSION=v0.84.1
RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} PIXI_HOME=/opt/pixi bash
ENV PATH=/opt/pixi/bin:${PATH}

WORKDIR /opt/scripts/cellpose

RUN git clone --branch ${CELLPOSE_TOOLS_BRANCH} --depth 1 --progress https://github.com/JaneliaSciComp/cellpose-tools.git . \
 && git reset --hard ${CELLPOSE_TOOLS_COMMIT} \
 && echo "cellpose-tools:${CELLPOSE_TOOLS_BRANCH}:${CELLPOSE_TOOLS_COMMIT}" > .commit \
 && rm -rf .git

# install the locked pixi environment (cellpose-tools is an editable install
# pointing at /opt/scripts/cellpose, so the final image uses the same path)
RUN pixi install --locked -e default \
 && pixi clean cache -y

FROM ghcr.io/janeliascicomp/dask:2026.6.0-py12-ol9

LABEL software="cellpose"
LABEL version="4"
LABEL base_image="janeliascicomp/dask:2026.6.0-py12-ol9"
LABEL software.version="4.2.1-dask2026.6.0-py12"
LABEL about.summary="A generalist algorithm for cell and nucleus segmentation."
LABEL about.home="https://github.com/MouseLand/cellpose"
LABEL about.license="BSD-3-Clause"
LABEL about.license_file="https://github.com/MouseLand/cellpose/blob/main/LICENSE"
LABEL about.documentation="https://cellpose.readthedocs.io/en/latest/"
LABEL extra.binaries="/opt/scripts/cellpose/.pixi/envs/default/bin"
LABEL extra.scripts="/opt/scripts/cellpose"
LABEL about.tags="implemented-in::python"
LABEL conda_forge.minforge.version="26.3.2-2"
LABEL python.version="3.12"
LABEL extra.identifiers.biotools=cellpose
LABEL bioimagetools.image.authors="goinac@janelia.hhmi.org,rokickik@janelia.hhmi.org"

WORKDIR /opt/scripts/cellpose

# source, .commit and the pixi env, all at the same path as in the builder
COPY --from=builder /opt/scripts/cellpose /opt/scripts/cellpose

# the pixi env goes first on PATH so python and dask resolve to it
# rather than to the base image's conda env
ENV PATH=/opt/scripts/cellpose/.pixi/envs/default/bin:${PATH}

RUN mkdir -p /etc/cellpose/config \
 && cp configs/* /etc/cellpose/config

RUN python -c "import cellpose, torch; print(f'cellpose OK, torch {torch.__version__}')"
