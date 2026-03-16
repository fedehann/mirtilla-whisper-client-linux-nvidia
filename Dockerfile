# Base image: nvidia/cuda devel (CUDA 12.8 — richiesto per RTX 5090 Blackwell sm_120)
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# 1. Installazione dipendenze
# curl e wget servono per il download, ffmpeg per l'audio
RUN apt-get update && apt-get install -y \
    git \
    cmake \
    build-essential \
    ffmpeg \
    libsdl2-dev \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Setup directory
WORKDIR /app/whisper.cpp

# 3. Clone del repo (versione v1.8.2)
RUN git clone --branch v1.8.2 --depth 1 https://github.com/ggml-org/whisper.cpp.git .

# 4. Download SPECIFICO del modello large-v3-turbo (FULL F16)
# (prima della compilazione: così se la build cambia, il modello rimane in cache)
RUN wget https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin -O models/ggml-large-v3-turbo.bin

# 5. Compilazione ottimizzata per RTX 5090 Mobile (Blackwell)
# GGML_CUDA=ON abilita CUDA
# sm_120 è la compute capability di Blackwell (RTX 5090)
# Il symlink libcuda.so.1 serve solo al linker durante la build (nessun driver disponibile
# in docker build). Viene cancellato subito dopo: a runtime nvidia-container-runtime
# inietta la vera libcuda.so.1 del driver host in /usr/lib, che viene trovata dal loader.
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="120" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build build --config Release -j $(nproc) \
    && rm /usr/local/cuda/lib64/stubs/libcuda.so.1

# Setup workdir finale per l'esecuzione
WORKDIR /app/whisper.cpp/build/bin

# Default command
CMD ["./whisper-cli", "--help"]