#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Avvio failure.py..."
    uv run python "$SCRIPT_DIR/failure.py"
    EXIT_CODE=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] failure.py terminato con codice $EXIT_CODE. Riavvio tra 3 secondi..."
    sleep 3
done
