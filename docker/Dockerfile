# syntax=docker/dockerfile:1

FROM golang:1.27-alpine AS builder

RUN apk add --no-cache ca-certificates

WORKDIR /src

COPY go.mod go.sum ./
RUN go mod download

COPY cmd/ ./cmd/
COPY internal/ ./internal/

RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/qwen-asr-bridge ./cmd/qwen-asr-bridge

FROM scratch

COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=builder /out/qwen-asr-bridge /qwen-asr-bridge

USER 65532:65532

EXPOSE 8080

ENTRYPOINT ["/qwen-asr-bridge"]
