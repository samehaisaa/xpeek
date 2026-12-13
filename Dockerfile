FROM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY skills ./skills
RUN cargo build --release --locked

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -u 10001 -m -s /usr/sbin/nologin xpeek
COPY --from=builder /src/target/release/xpeek /usr/local/bin/xpeek
USER 10001:10001
ENTRYPOINT ["xpeek", "mcp"]
