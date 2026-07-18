#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8080/predict}"
REQUESTS="${REQUESTS:-50}"
SLEEP_SECONDS="${SLEEP_SECONDS:-0.2}"

payloads=(
'{"season":1,"holiday":0,"workingday":1,"weathersit":1,"temp":0.24,"atemp":0.2879,"hum":0.81,"windspeed":0.0,"mnth":1,"hr":8,"weekday":6}'
'{"season":1,"holiday":0,"workingday":1,"weathersit":2,"temp":0.30,"atemp":0.31,"hum":0.65,"windspeed":0.10,"mnth":2,"hr":9,"weekday":1}'
'{"season":2,"holiday":0,"workingday":1,"weathersit":1,"temp":0.52,"atemp":0.50,"hum":0.52,"windspeed":0.08,"mnth":5,"hr":17,"weekday":3}'
'{"season":3,"holiday":0,"workingday":0,"weathersit":1,"temp":0.68,"atemp":0.64,"hum":0.48,"windspeed":0.12,"mnth":7,"hr":14,"weekday":0}'
'{"season":4,"holiday":1,"workingday":0,"weathersit":3,"temp":0.18,"atemp":0.16,"hum":0.90,"windspeed":0.22,"mnth":12,"hr":19,"weekday":6}'
)

echo "Sending ${REQUESTS} requests to ${API_URL}"

for ((i=0; i<REQUESTS; i++)); do
  idx=$((i % ${#payloads[@]}))
  payload="${payloads[$idx]}"

  curl -s -o /dev/null -w "request=%{num_connects} status=%{http_code} total=%{time_total}\n" \
    -X POST "${API_URL}" \
    -H "accept: application/json" \
    -H "Content-Type: application/json" \
    -d "${payload}"

  sleep "${SLEEP_SECONDS}"
done

echo "Traffic generation completed."