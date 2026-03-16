# Build container

docker build -t whisper-cpp-turbo .

# Test container

bash test_whisper_container.sh

# Installazione venv

uv init --no-workspace
uv sync
uv lock
uv run pip-audit

# Run

./run_main.sh
./run_failure.sh