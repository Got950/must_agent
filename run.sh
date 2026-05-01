#!/usr/bin/env bash
# MUST Agent — macOS / Linux launcher
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "[1/3] Creating virtual environment..."
  python3 -m venv .venv
fi

echo "[2/3] Installing dependencies (first run only)..."
./.venv/bin/python -m pip install --quiet --disable-pip-version-check -r backend/requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — set OPENAI_API_KEY and MUST_AGENT_API_KEY (see README)."
fi

if ! grep -qE '^[[:space:]]*MUST_AGENT_API_KEY=[^[:space:]]' .env 2>/dev/null; then
  k="$(./.venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))")"
  printf '\nMUST_AGENT_API_KEY=%s\n' "$k" >> .env
  echo "Generated MUST_AGENT_API_KEY in .env — paste the same value in the UI (shield) → Backend API key."
fi

BIND="${MUST_BIND_HOST:-127.0.0.1}"
export MUST_BIND_HOST="$BIND"
PREFERRED="${MUST_AGENT_PORT:-8000}"
export MUST_AGENT_PORT="$PREFERRED"
PORT="$(./.venv/bin/python - <<'PY'
import os, socket
bind = os.environ.get("MUST_BIND_HOST", "127.0.0.1")
pref = int(os.environ.get("MUST_AGENT_PORT", "8000"))
order = [pref] + [p for p in range(8000, 8011) if p != pref]
for p in order:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((bind, p))
        print(p)
        break
    except OSError:
        pass
    finally:
        s.close()
else:
    raise SystemExit("No free port in 8000-8010")
PY
)"
if [ "$PORT" != "$PREFERRED" ]; then
  echo "NOTE: Port $PREFERRED busy — using $PORT (http://127.0.0.1:${PORT}/)"
fi
echo "[3/3] Starting backend on http://127.0.0.1:${PORT}/ (listen $BIND) (Ctrl+C to stop)"
(
  for _ in {1..90}; do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      case "$(uname -s)" in
        Darwin) open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true ;;
        Linux)  xdg-open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true ;;
      esac
      break
    fi
    sleep 0.25
  done
) &
UVICORN_EXTRA=()
if [ "${MUST_UVICORN_RELOAD:-1}" != "0" ]; then
  UVICORN_EXTRA=(--reload)
fi
exec ./.venv/bin/python -m uvicorn backend.main:app --host "$BIND" --port "$PORT" "${UVICORN_EXTRA[@]}"
