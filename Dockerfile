# syntax=docker/dockerfile:1
#
# Tarmac container image (coordinator by default; `agent` also works for
# CPU-only or service-only nodes). Build from the repository root:
#
#   docker build -t tarmac:latest .
#   docker build --build-arg VERSION=0.3.0 -t tarmac:0.3.0 .
#
# GPU nodes should run the native `tarmac agent` binary on bare metal so it can
# probe and launch engines directly; see examples/docker/README.md.

############################
# Stage 1: static build
############################
FROM golang:1.24-alpine AS build

ARG VERSION=dev
ARG TARGETOS
ARG TARGETARCH

WORKDIR /src

# Module download first so the layer is cached across source edits.
COPY go.mod go.sum ./
RUN go mod download

COPY cmd ./cmd
COPY internal ./internal

RUN CGO_ENABLED=0 GOOS=${TARGETOS:-linux} GOARCH=${TARGETARCH} \
    go build -trimpath -ldflags "-s -w -X main.version=${VERSION}" \
      -o /out/tarmac ./cmd/tarmac \
 && /out/tarmac version

############################
# Stage 2: minimal runtime
############################
FROM alpine:3.21

ARG VERSION=dev
LABEL org.opencontainers.image.title="tarmac" \
      org.opencontainers.image.description="Tarmac local-AI fleet coordinator and agent" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

# ca-certificates: HTTPS upstreams. tzdata: readable log timestamps with TZ=.
# Fixed UID/GID 10001 so bind-mounted config/secrets can be chowned predictably.
RUN apk add --no-cache ca-certificates tzdata \
 && addgroup -S -g 10001 tarmac \
 && adduser  -S -D -H -u 10001 -G tarmac -s /sbin/nologin tarmac \
 && mkdir -p /etc/tarmac/secrets /etc/tarmac/state \
 && chown -R tarmac:tarmac /etc/tarmac

COPY --from=build /out/tarmac /usr/local/bin/tarmac

USER tarmac:tarmac
WORKDIR /etc/tarmac

# 8092 data/control plane, 8099 dashboard + Prometheus /metrics, 8190 agent proxy.
EXPOSE 8092 8099 8190

# Coordinator answers /health on 8092; an agent answers on 8190.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8092/health \
   || wget -q -O /dev/null http://127.0.0.1:8190/health \
   || exit 1

ENTRYPOINT ["/usr/local/bin/tarmac"]
CMD ["coordinator", "--config", "/etc/tarmac/coordinator.yaml"]
