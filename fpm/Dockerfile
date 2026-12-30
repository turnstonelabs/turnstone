# fpm/Dockerfile - Floatplane "turnstone-ops" image (fork fpm-git/turnstone).
# Extends the pinned upstream Turnstone image with this fork's Python source,
# static ops/observability CLIs, and the prom-query / loki-query wrappers.
# Built and pushed by
# .github/workflows/fpm-turnstone-ops.yml to ghcr.io/fpm-git/turnstone-ops.
# Local build (context = repo root, so the file lives at fpm/Dockerfile):
#   docker buildx build --platform linux/amd64 -f fpm/Dockerfile \
#     --build-arg TURNSTONE_BASE=ghcr.io/turnstonelabs/turnstone:1.9.5@sha256:<UPSTREAM_DIGEST> \
#     -t ghcr.io/fpm-git/turnstone-ops:1.9.5 --push .

ARG TURNSTONE_BASE=ghcr.io/turnstonelabs/turnstone:1.9.5

# ---------------------------------------------------------------------------
# Stage 1: Fetch static ops, observability, and Git CLI binaries
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS tools-builder
ARG TARGETARCH=amd64
# Defaults = 2026-12-20 verified latest releases (override via build-args).
# Note the URL forms: kustomize's tag/file carry a "v" (kustomize/v5.8.3);
# prometheus and gh URLs add the "v" themselves, so those args have NO leading v.
ARG TINI_VERSION=v0.19.0
ARG LOGCLI_VERSION=v3.7.11
ARG KUBECTL_VERSION=v1.36.5
ARG HELM_VERSION=v4.3.3
ARG KUSTOMIZE_VERSION=v5.8.3
# Matches the version pinned by Floatplane-helm's manifests CI.
ARG KUBECONFORM_VERSION=v0.6.7
ARG YQ_VERSION=v4.55.1
ARG PROMETHEUS_VERSION=3.17.0
ARG GH_VERSION=2.108.0

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl unzip tar gzip xz-utils && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /out/bin

# tini (PID 1 zombie reaper for detached background bash tool subprocesses)
RUN curl -fsSL "https://github.com/krallin/tini/releases/download/${TINI_VERSION}/tini-${TARGETARCH}" \
      -o /out/bin/tini && chmod 0755 /out/bin/tini

# kubectl (matched to lmg-labs01 RKE2 API minor version)
RUN curl -fsSL "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${TARGETARCH}/kubectl" \
      -o /out/bin/kubectl && chmod 0755 /out/bin/kubectl

# helm (read-only list/status/template inspection)
RUN curl -fsSL "https://get.helm.sh/helm-${HELM_VERSION}-linux-${TARGETARCH}.tar.gz" \
      | tar -xz -C /tmp && mv "/tmp/linux-${TARGETARCH}/helm" /out/bin/helm && chmod 0755 /out/bin/helm

# kustomize
RUN curl -fsSL "https://github.com/kubernetes-sigs/kustomize/releases/download/kustomize%2F${KUSTOMIZE_VERSION}/kustomize_${KUSTOMIZE_VERSION}_linux_${TARGETARCH}.tar.gz" \
      | tar -xz -C /out/bin && chmod 0755 /out/bin/kustomize

# kubeconform (Floatplane-helm scripts/validate-manifests.sh needs it)
RUN curl -fsSL "https://github.com/yannh/kubeconform/releases/download/${KUBECONFORM_VERSION}/kubeconform-linux-${TARGETARCH}.tar.gz" \
      | tar -xz -C /out/bin kubeconform && chmod 0755 /out/bin/kubeconform

# yq (mikefarah)
RUN curl -fsSL "https://github.com/mikefarah/yq/releases/download/${YQ_VERSION}/yq_linux_${TARGETARCH}" \
      -o /out/bin/yq && chmod 0755 /out/bin/yq

# Grafana logcli (Loki CLI fallback; v3.7.11 verified release)
RUN curl -fsSL "https://github.com/grafana/loki/releases/download/${LOGCLI_VERSION}/logcli-linux-${TARGETARCH}.zip" \
      -o /tmp/logcli.zip && unzip -q /tmp/logcli.zip -d /tmp && \
      mv "/tmp/logcli-linux-${TARGETARCH}" /out/bin/logcli && chmod 0755 /out/bin/logcli

# Prometheus promtool (PromQL instant/range CLI fallback & rule validation)
RUN curl -fsSL "https://github.com/prometheus/prometheus/releases/download/v${PROMETHEUS_VERSION}/prometheus-${PROMETHEUS_VERSION}.linux-${TARGETARCH}.tar.gz" \
      | tar -xz -C /tmp && \
      mv "/tmp/prometheus-${PROMETHEUS_VERSION}.linux-${TARGETARCH}/promtool" /out/bin/promtool && \
      chmod 0755 /out/bin/promtool

# GitHub CLI (gh)
RUN curl -fsSL "https://github.com/cli/cli/releases/download/v${GH_VERSION}/gh_${GH_VERSION}_linux_${TARGETARCH}.tar.gz" \
      -o /tmp/gh.tar.gz && tar -xzf /tmp/gh.tar.gz -C /tmp && \
      mv "/tmp/gh_${GH_VERSION}_linux_${TARGETARCH}/bin/gh" /out/bin/gh && chmod 0755 /out/bin/gh

# ---------------------------------------------------------------------------
# Stage 2: Final hardened non-root runtime extending pinned Turnstone image
# ---------------------------------------------------------------------------
FROM ${TURNSTONE_BASE}

USER root

# Overlay source changes from this fork onto the matching upstream release.
COPY turnstone/ /app/turnstone/

# Core dev, search, build, and Python/Node tooling.
# Go and Rust are omitted from the base image to avoid 10+ GiB pull bloat across 3 workers;
# engineers needing Go/Rust keep user-scoped toolchains on persistent /workspace/<user>/.toolchains.
RUN apt-get update && apt-get install -y --no-install-recommends \
      git git-lfs openssh-client \
      jq ripgrep fd-find tmux make gcc g++ libc6-dev pkg-config \
      curl less tree diffutils patch ca-certificates \
      nodejs npm && \
    ln -sf /usr/bin/fdfind /usr/local/bin/fd && \
    rm -rf /var/lib/apt/lists/*

# Pre-bake Python test/lint packages so pytest and ruff work completely offline
RUN if command -v uv >/dev/null 2>&1; then \
      uv pip install --system --no-cache pytest ruff pyyaml; \
    else \
      python -m pip install --no-cache-dir pytest ruff pyyaml; \
    fi

# Copy static ops & observability CLIs
COPY --from=tools-builder /out/bin/ /usr/local/bin/

# Install read-only observability CLI wrappers (Section 7 fallback)
# (build context is the repo root, file fpm/Dockerfile)
COPY fpm/bin/prom-query /usr/local/bin/prom-query
COPY fpm/bin/loki-query /usr/local/bin/loki-query
RUN chmod 0755 /usr/local/bin/prom-query /usr/local/bin/loki-query

# Preserve upstream 'turnstone' user ownership on persistent mount points
RUN mkdir -p /data /workspace /run/turnstone /run/secrets /tmp && \
    chown -R turnstone:turnstone /data /workspace

ENV TURNSTONE_WORKSPACE=/workspace \
    NODE_OPTIONS=--use-openssl-ca \
    GIT_TERMINAL_PROMPT=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NPM_CONFIG_UPDATE_NOTIFIER=false

USER turnstone
WORKDIR /data

# Wrap upstream entrypoint under tini as PID 1 (verify exact entrypoint.sh path via `docker inspect`)
ENTRYPOINT ["/usr/local/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
