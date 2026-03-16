#!/bin/bash
# Test script per il container whisper-cpp-turbo
set -e

IMAGE="whisper-cpp-turbo"
WORKDIR="$(cd "$(dirname "$0")" && pwd)"
TEST_AUDIO="test_audio.wav"
TEST_OUTPUT="test_output"

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; exit 1; }
info() { echo -e "${YELLOW}[INFO]${NC} $1"; }

# ── 1. Immagine presente ──────────────────────────────────────────────────────
info "Controllo immagine Docker '$IMAGE'..."
docker image inspect "$IMAGE" > /dev/null 2>&1 \
    && pass "Immagine trovata" \
    || fail "Immagine '$IMAGE' non trovata. Esegui prima: docker build -t $IMAGE ."

# ── 2. whisper-cli risponde ───────────────────────────────────────────────────
info "Verifica che whisper-cli risponda (--help)..."
docker run --rm \
    --gpus all \
    "$IMAGE" \
    ./whisper-cli --help > /dev/null 2>&1 \
    && pass "whisper-cli --help OK" \
    || fail "whisper-cli non risponde"

# ── 3. Modello presente nel container ─────────────────────────────────────────
info "Verifica che il modello ggml-large-v3-turbo.bin sia presente..."
docker run --rm \
    --gpus all \
    "$IMAGE" \
    test -f /app/whisper.cpp/models/ggml-large-v3-turbo.bin \
    && pass "Modello trovato" \
    || fail "Modello ggml-large-v3-turbo.bin non trovato nel container"

# ── 4. ffmpeg disponibile nel container ───────────────────────────────────────
info "Verifica ffmpeg nel container..."
docker run --rm \
    --gpus all \
    "$IMAGE" \
    ffmpeg -version > /dev/null 2>&1 \
    && pass "ffmpeg disponibile" \
    || fail "ffmpeg non trovato nel container"

# ── 5. Trascrizione su audio sintetico ────────────────────────────────────────
info "Generazione audio di test (3 secondi di silenzio)..."
ffmpeg -f lavfi -i anullsrc=r=16000:cl=mono -t 3 -c:a pcm_s16le \
    "$WORKDIR/$TEST_AUDIO" -y -hide_banner -loglevel error \
    && pass "Audio di test generato: $TEST_AUDIO" \
    || fail "Impossibile generare l'audio di test (ffmpeg installato sull'host?)"

info "Esecuzione trascrizione sul container..."
set +e
TRANSC_LOG=$(docker run --rm \
    --gpus all \
    -v "$WORKDIR:/data" \
    "$IMAGE" \
    ./whisper-cli \
        -m ../../models/ggml-large-v3-turbo.bin \
        --output-json \
        --output-file "/data/$TEST_OUTPUT" \
        -f "/data/$TEST_AUDIO" \
    2>&1)
TRANSC_EXIT=$?
set -e
if [ $TRANSC_EXIT -eq 0 ]; then
    pass "Trascrizione completata senza errori"
else
    echo ""
    echo "── Output container (stdout+stderr) ────────────────"
    echo "$TRANSC_LOG"
    echo "────────────────────────────────────────────────────"
    fail "Errore durante la trascrizione (exit code: $TRANSC_EXIT)"
fi

# ── 6. Output JSON prodotto ───────────────────────────────────────────────────
info "Verifica output JSON..."
if [ -f "$WORKDIR/${TEST_OUTPUT}.json" ]; then
    pass "File JSON prodotto: ${TEST_OUTPUT}.json"
    echo ""
    echo "── Contenuto JSON ──────────────────────────────────"
    cat "$WORKDIR/${TEST_OUTPUT}.json"
    echo ""
    echo "────────────────────────────────────────────────────"
else
    fail "File ${TEST_OUTPUT}.json non trovato"
fi

# ── Pulizia ───────────────────────────────────────────────────────────────────
rm -f "$WORKDIR/$TEST_AUDIO" "$WORKDIR/${TEST_OUTPUT}.json"
info "File temporanei rimossi."

echo ""
pass "Tutti i test superati. Il container è funzionante."
