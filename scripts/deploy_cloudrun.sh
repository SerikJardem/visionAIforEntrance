#!/usr/bin/env bash
# Single production deploy: sj-test-vision + PUBLIC_BASE_URL for Telegram webhooks.
set -euo pipefail

PROJECT="${GCP_PROJECT:-hostai-505414}"
REGION="${GCP_REGION:-asia-south1}"
AR_REPO="${AR_REPO:-sj-test-vision}"
SERVICE="${SERVICE:-sj-test-vision}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/${SERVICE}:latest"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ "$SERVICE" == "sj-test-vision-lab" ]]; then
  echo "Lab is retired. Deploy SERVICE=sj-test-vision only." >&2
  exit 1
fi

gcloud config set project "$PROJECT"
gcloud config set run/region "$REGION"

gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  cloudscheduler.googleapis.com \
  secretmanager.googleapis.com \
  --project "$PROJECT"

if ! gcloud artifacts repositories describe "$AR_REPO" --location="$REGION" --project="$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$AR_REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$PROJECT" \
    --description="sj-test-vision images"
fi

echo "==> Building $IMAGE"
gcloud builds submit --tag "$IMAGE" --project "$PROJECT" --timeout=3600 "$ROOT"

TMP_YAML="$(mktemp)"
sed "s|asia-south1-docker.pkg.dev/hostai-505414/sj-test-vision/sj-test-vision:latest|${IMAGE}|g" \
  "$ROOT/cloudrun-service.yaml" > "$TMP_YAML"

echo "==> Replacing Cloud Run service $SERVICE"
gcloud run services replace "$TMP_YAML" --region="$REGION" --project="$PROJECT"
rm -f "$TMP_YAML"

gcloud run services add-iam-policy-binding "$SERVICE" \
  --region="$REGION" \
  --project="$PROJECT" \
  --member="allUsers" \
  --role="roles/run.invoker" \
  --quiet >/dev/null

SERVICE_URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT" --format='value(status.url)')"

SECRET_NAME="${INTERNAL_JOB_SECRET_NAME:-sj-test-vision-internal-job}"
SCHEDULER_JOB="${SCHEDULER_JOB:-sj-test-vision-scan-duplicates}"
SCHEDULER_LOCATION="${SCHEDULER_LOCATION:-$REGION}"

if ! gcloud secrets describe "$SECRET_NAME" --project="$PROJECT" >/dev/null 2>&1; then
  echo "==> Creating Secret Manager secret $SECRET_NAME"
  openssl rand -hex 24 | gcloud secrets create "$SECRET_NAME" \
    --project="$PROJECT" \
    --replication-policy=automatic \
    --data-file=-
fi

# Allow Cloud Run runtime SA to read the secret (best-effort; may already be bound).
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
RUNTIME_SA="$(gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT" --format='value(spec.template.spec.serviceAccountName)' 2>/dev/null || true)"
if [[ -z "$RUNTIME_SA" || "$RUNTIME_SA" == "null" ]]; then
  RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
fi
gcloud secrets add-iam-policy-binding "$SECRET_NAME" \
  --project="$PROJECT" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/secretmanager.secretAccessor" \
  --quiet >/dev/null || true

INTERNAL_JOB_SECRET="$(gcloud secrets versions access latest --secret="$SECRET_NAME" --project="$PROJECT")"

echo "==> Setting PUBLIC_BASE_URL=$SERVICE_URL + INTERNAL_JOB_SECRET=[redacted] + Sheet SA secret (Telegram / night scan / ops Sheet)"
# Drop legacy single-bot env; Telegram is per-venue via /admin venue accordion.
# Never echo INTERNAL_JOB_SECRET — value is only passed into gcloud argv.
gcloud secrets add-iam-policy-binding hostai-admin-google-sa-json \
  --project="$PROJECT" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/secretmanager.secretAccessor" \
  --quiet >/dev/null || true
gcloud run services update "$SERVICE" \
  --region="$REGION" \
  --project="$PROJECT" \
  --container=api \
  --update-env-vars="PUBLIC_BASE_URL=${SERVICE_URL},INTERNAL_JOB_SECRET=${INTERNAL_JOB_SECRET},HOSTAI_GUEST_CAPTURE_PREFIX=sjtv-bridge" \
  --update-secrets="GOOGLE_SERVICE_ACCOUNT_JSON=hostai-admin-google-sa-json:latest,HOSTAI_ARRIVAL_WEBHOOK_SECRET=hostai-arrival-webhook-secret:latest" \
  --remove-env-vars="TELEGRAM_BOT_TOKEN,TELEGRAM_CHAT_ID,TELEGRAM_WEBHOOK_SECRET"

SERVICE_URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT" --format='value(status.url)')"
SCAN_URI="${SERVICE_URL}/internal/scan-duplicates"

echo "==> Ensuring Cloud Scheduler job $SCHEDULER_JOB (06:00 Asia/Almaty → $SCAN_URI)"
# create uses --headers; update uses --update-headers (gcloud rejects --headers on update).
SCHEDULER_COMMON=(
  --project="$PROJECT"
  --location="$SCHEDULER_LOCATION"
  --schedule="0 6 * * *"
  --time-zone="Asia/Almaty"
  --uri="$SCAN_URI"
  --http-method=POST
  --message-body="{}"
  --attempt-deadline=320s
)
SCHEDULER_HEADERS="Content-Type=application/json,X-Internal-Job-Secret=${INTERNAL_JOB_SECRET}"
# Redirect gcloud stdout: job describe dumps headers (incl. secret) by default.
if gcloud scheduler jobs describe "$SCHEDULER_JOB" --location="$SCHEDULER_LOCATION" --project="$PROJECT" >/dev/null 2>&1; then
  gcloud scheduler jobs update http "$SCHEDULER_JOB" \
    "${SCHEDULER_COMMON[@]}" \
    --update-headers="$SCHEDULER_HEADERS" \
    >/dev/null
else
  gcloud scheduler jobs create http "$SCHEDULER_JOB" \
    "${SCHEDULER_COMMON[@]}" \
    --headers="$SCHEDULER_HEADERS" \
    >/dev/null
fi
echo "==> Scheduler job $SCHEDULER_JOB headers updated (secret redacted)"

echo ""
echo "OK pipeline=sj-test-vision (single production)"
echo "URL=$SERVICE_URL"
echo "Admin:  $SERVICE_URL/admin  (sign-in required)"
echo "Ready:  curl -s $SERVICE_URL/ready"
echo "Nightly duplicate scan: $SCHEDULER_JOB @ 0 6 * * * Asia/Almaty → POST /internal/scan-duplicates"
echo "INTERNAL_JOB_SECRET: set from Secret Manager ($SECRET_NAME) — value not printed"
