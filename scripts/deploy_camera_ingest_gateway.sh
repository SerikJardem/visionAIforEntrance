#!/usr/bin/env bash
# API Gateway /api/v1/camera-ingest → sj-test-vision, with no hop through HostAI Admin.
#
# Cameras keep the address they are set up with:
#   https://hostai-camera-ingest-91739urc.an.gateway.dev/api/v1/camera-ingest
#
# Roll back to the Admin backend:
#   gcloud api-gateway gateways update hostai-camera-ingest \
#     --api=hostai-camera-ingest --api-config=camera-ingest-put \
#     --location=asia-northeast1 --project=hostai-505414
set -euo pipefail

PROJECT="${GCP_PROJECT:-hostai-505414}"
REGION="${GCP_GATEWAY_REGION:-asia-northeast1}"
RUN_REGION="${GCP_REGION:-asia-south1}"
SERVICE="${CAMERA_INGEST_SERVICE:-sj-test-vision}"
API_ID="hostai-camera-ingest"
GATEWAY_ID="hostai-camera-ingest"
CONFIG_ID="camera-ingest-vision-$(date -u +%Y%m%d%H%M%S)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPEC="$ROOT/deploy/api-gateway-camera-ingest.yaml"

SERVICE_URL="$(gcloud run services describe "$SERVICE" \
  --region="$RUN_REGION" --project="$PROJECT" --format='value(status.url)')"
if [[ -z "$SERVICE_URL" ]]; then
  echo "Service URL missing for $SERVICE" >&2
  exit 1
fi

# The backend must already recognize frames on this path; before the direct
# path existed it only acknowledged them, and every frame would be lost.
PROBE="$(curl -s -m 20 -X POST -H 'Content-Type: application/json' \
  -d '{"device_id":"gateway-deploy-probe"}' "$SERVICE_URL/api/v1/camera-ingest")"
if [[ "$PROBE" != *'"resource":"face_ingest"'* ]]; then
  echo "$SERVICE does not recognize frames on /api/v1/camera-ingest yet: $PROBE" >&2
  exit 1
fi
curl -s -m 20 -o /dev/null -X DELETE "$SERVICE_URL/v1/pending-devices/gateway-deploy-probe" || true

TMP_SPEC="$(mktemp -t camera-ingest-openapi).yaml"
sed -e "s|https://sj-test-vision-rcngn7e2aa-el.a.run.app|${SERVICE_URL}|g" "$SPEC" > "$TMP_SPEC"

PREVIOUS="$(gcloud api-gateway gateways describe "$GATEWAY_ID" \
  --location="$REGION" --project="$PROJECT" --format='value(apiConfig.basename())')"

echo "==> Backend: $SERVICE_URL"
echo "==> Creating API config $CONFIG_ID (current: $PREVIOUS)"
gcloud api-gateway api-configs create "$CONFIG_ID" \
  --api="$API_ID" \
  --openapi-spec="$TMP_SPEC" \
  --project="$PROJECT" \
  --display-name="$CONFIG_ID"
rm -f "$TMP_SPEC"

echo "==> Updating gateway $GATEWAY_ID"
gcloud api-gateway gateways update "$GATEWAY_ID" \
  --api="$API_ID" \
  --api-config="$CONFIG_ID" \
  --location="$REGION" \
  --project="$PROJECT"

HOST="$(gcloud api-gateway gateways describe "$GATEWAY_ID" \
  --location="$REGION" --project="$PROJECT" --format='value(defaultHostname)')"

echo ""
echo "OK gateway=$GATEWAY_ID config=$CONFIG_ID"
echo "Camera ingest: https://${HOST}/api/v1/camera-ingest"
echo "Backend:       $SERVICE_URL"
echo "Roll back:     gcloud api-gateway gateways update $GATEWAY_ID --api=$API_ID --api-config=$PREVIOUS --location=$REGION --project=$PROJECT"
