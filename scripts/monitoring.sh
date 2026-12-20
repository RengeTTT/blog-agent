#!/usr/bin/env bash
set -euo pipefail

# Wrapper for the independent ECS monitoring stack; keeps the .env.monitoring
# file and compose file out of every operator command.
cd "$(dirname "$0")/.."
exec docker compose \
  --env-file .env.monitoring \
  -f docker-compose.monitoring.yml \
  "$@"
