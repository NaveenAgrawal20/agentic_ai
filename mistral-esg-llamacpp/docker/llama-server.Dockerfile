# llama-server (OpenAI-compatible /v1/chat/completions) at the pinned llama.cpp commit.
# The GGUF is mounted at runtime (see docker-compose.yml), not baked into the image.
ARG UBUNTU=ubuntu:24.04

# Source stage: clones the pinned commit. To build offline from a checkout that
# scripts/build_llamacpp.sh already verified, override it with a named context:
#   docker build --build-context llamacpp_src=third_party/llama.cpp ...
FROM ${UBUNTU} AS clone
ARG LLAMACPP_COMMIT=d2640767401fd480bd939b18209b460b57a648a4
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN git init -q /llama.cpp && cd /llama.cpp \
 && git remote add origin https://github.com/ggml-org/llama.cpp \
 && git fetch -q --depth 1 origin "${LLAMACPP_COMMIT}" && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${LLAMACPP_COMMIT}" && rm -rf .git

FROM scratch AS llamacpp_src
COPY --from=clone /llama.cpp/ /

FROM ${UBUNTU} AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=llamacpp_src / llama.cpp/
RUN rm -rf llama.cpp/build
# GGML_NATIVE=OFF + CPU_ALL_VARIANTS: portable binary that picks AVX2/AVX-512/AMX at runtime.
RUN cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
        -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
 && cmake --build build -j"$(nproc)" --target llama-server \
 && mkdir -p /out/lib && cp build/bin/llama-server /out/ \
 && find build -name '*.so*' -exec cp -P {} /out/lib/ \;

FROM ${UBUNTU}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* && useradd -r -u 10001 llama
COPY --from=build /out/lib/ /app/
COPY --from=build /out/llama-server /app/llama-server
ENV LD_LIBRARY_PATH=/app \
    LLAMA_ARG_HOST=0.0.0.0 LLAMA_ARG_PORT=8080 \
    LLAMA_ARG_MODEL=/models/ft-Q8_0.gguf LLAMA_ARG_ALIAS=esg \
    LLAMA_ARG_CTX_SIZE=4096 LLAMA_ARG_N_PARALLEL=2
USER llama
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=6 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/app/llama-server"]
