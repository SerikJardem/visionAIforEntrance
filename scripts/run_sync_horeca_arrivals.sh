#!/usr/bin/env bash
# Sync HoReCa guest_arrivals → sj-test-vision Firestore analytics.
# Default source: hostai VM Postgres (docker service `postgres` on fast-api-backend).
# Override DATABASE_URL to point at Cloud SQL hostai-postgres-prod when reachable.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export USER_STORE="${USER_STORE:-firestore}"
export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:-hostai-505414}"
export FIRESTORE_DATABASE="${FIRESTORE_DATABASE:-sj-test-vision}"
export DATABASE_URL="${DATABASE_URL:?Set DATABASE_URL to HoReCa Postgres (hostai-postgres-prod / VM)}"

SINCE_DAYS="${1:-90}"
shift || true

exec python scripts/sync_horeca_arrivals.py --since-days "$SINCE_DAYS" "$@"
