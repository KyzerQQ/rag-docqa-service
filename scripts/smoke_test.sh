#!/usr/bin/env sh
# End-to-end check against a running container: upload the sample manual,
# ask a question, and expect an answer that cites it.
# Usage: docker compose up -d --build --wait && sh scripts/smoke_test.sh
set -eu
BASE="${BASE_URL:-http://localhost:8000}"

curl -fsS "$BASE/health"
echo
curl -fsS -F "file=@samples/helios-inverter-manual.md" "$BASE/documents"
echo
answer=$(curl -fsS "$BASE/ask" -H "content-type: application/json" \
  -d '{"question": "How long is the warranty and can it be extended?"}')
echo "$answer"
echo "$answer" | grep -q '"doc_name":"helios-inverter-manual.md"' || { echo "FAIL: no citation"; exit 1; }
echo "$answer" | grep -q '10 years' || { echo "FAIL: unexpected answer"; exit 1; }
echo "smoke test passed"
