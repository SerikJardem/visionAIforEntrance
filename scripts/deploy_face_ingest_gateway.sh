#!/usr/bin/env bash
# API Gateway /api/v1/face-ingest → sj-test-vision (single production).
# Never updates hostai-camera-ingest or fast-api-backend.
set -euo pipefail

PROJECT="${GCP_PROJECT:-hostai-505414}"
REGION="${GCP_GATEWAY_REGION:-asia-northeast1}"
RUN_REGION="${GCP_REGION:-asia-south1}"
SERVICE="${FACE_INGEST_SERVICE:-sj-test-vision}"
API_ID="${FACE_INGEST_API:-hostai-face-ingest}"
GATEWAY_ID="${FACE_INGEST_GATEWAY:-hostai-face-ingest}"
CONFIG_ID="face-ingest-$(date -u +%Y%m%d%H%M%S)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPEC="$ROOT/deploy/api-gateway-face-ingest.yaml"

if [[ "$GATEWAY_ID" == "hostai-camera-ingest" || "$API_ID" == "hostai-camera-ingest" ]]; then
  echo "Refusing to touch the production camera-ingest gateway." >&2
  exit 1
fi
if [[ "$SERVICE" == "sj-test-vision-lab" ]]; then
  echo "Lab is retired. Point face-ingest at sj-test-vision." >&2
  exit 1
fi

SERVICE_URL="$(gcloud run services describe "$SERVICE" \
  --region="$RUN_REGION" --project="$PROJECT" --format='value(status.url)')"
if [[ -z "$SERVICE_URL" ]]; then
  echo "Service URL missing for $SERVICE" >&2
  exit 1
fi

echo "==> Backend: $SERVICE_URL"
gcloud run services add-iam-policy-binding "$SERVICE" \
  --region="$RUN_REGION" \
  --project="$PROJECT" \
  --member="allUsers" \
  --role="roles/run.invoker" \
  --quiet >/dev/null

TMP_SPEC="$(mktemp -t face-ingest-openapi).yaml"
sed -e "s|https://sj-test-vision-rcngn7e2aa-el.a.run.app|${SERVICE_URL}|g" \
    -e "s|https://sj-test-vision-lab-rcngn7e2aa-el.a.run.app|${SERVICE_URL}|g" \
  "$SPEC" > "$TMP_SPEC"

gcloud services enable apigateway.googleapis.com servicemanagement.googleapis.com \
  servicecontrol.googleapis.com --project="$PROJECT" --quiet

if ! gcloud api-gateway apis describe "$API_ID" --project="$PROJECT" >/dev/null 2>&1; then
  echo "==> Creating API $API_ID"
  gcloud api-gateway apis create "$API_ID" --project="$PROJECT" --display-name="$API_ID"
fi

echo "==> Creating API config $CONFIG_ID"
gcloud api-gateway api-configs create "$CONFIG_ID" \
  --api="$API_ID" \
  --openapi-spec="$TMP_SPEC" \
  --project="$PROJECT" \
  --display-name="$CONFIG_ID"
rm -f "$TMP_SPEC"

if gcloud api-gateway gateways describe "$GATEWAY_ID" --location="$REGION" --project="$PROJECT" >/dev/null 2>&1; then
  echo "==> Updating gateway $GATEWAY_ID"
  gcloud api-gateway gateways update "$GATEWAY_ID" \
    --api="$API_ID" \
    --api-config="$CONFIG_ID" \
    --location="$REGION" \
    --project="$PROJECT"
else
  echo "==> Creating gateway $GATEWAY_ID in $REGION"
  gcloud api-gateway gateways create "$GATEWAY_ID" \
    --api="$API_ID" \
    --api-config="$CONFIG_ID" \
    --location="$REGION" \
    --project="$PROJECT" \
    --display-name="$GATEWAY_ID"
fi

HOST="$(gcloud api-gateway gateways describe "$GATEWAY_ID" \
  --location="$REGION" --project="$PROJECT" --format='value(defaultHostname)')"

echo ""
echo "OK gateway=$GATEWAY_ID"
echo "Face ingest: https://${HOST}/api/v1/face-ingest"
echo "Backend:     $SERVICE_URL"
echo "Untouched:   hostai-camera-ingest → fast-api-backend"
