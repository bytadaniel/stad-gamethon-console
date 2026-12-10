#!/usr/bin/env bash
set -euo pipefail

CONSOLE_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPOSE_FILE="$CONSOLE_DIR/docker-compose.yaml"

for env_file in "$CONSOLE_DIR/../.env" "$CONSOLE_DIR/.env"; do
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
done

if docker compose version >/dev/null 2>&1; then
  COMPOSE_CMD=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE_CMD=(docker-compose)
else
  echo "Neither 'docker compose' nor 'docker-compose' found" >&2
  exit 1
fi

usage() {
  cat <<EOF
Usage: bash console/cli.sh <command> [args]

Commands:
  up                                  Build all images and start console
  stop | down                         Stop console compose stack
  restart                             Restart console container only
  status | ps                         Show console & worker containers status
  build [bot|dashboard|round-runner|visualizer|console|all]
                                      Rebuild specific image without stopping running containers
  logs [service]                      Follow logs (default: console)
  help                                Show this help
EOF
}

build_target() {
  local target="${1:-all}"
  case "$target" in
    bot) "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" --profile build-only build bot-image ;;
    dashboard) "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" --profile build-only build dashboard-image ;;
    scheduler|round-runner) "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" --profile build-only build round-runner-image ;;
    visualizer) "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" --profile build-only build visualizer-image ;;
    console) "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" build console ;;
    all)
      "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" --profile build-only build \
        bot-image dashboard-image round-runner-image visualizer-image
      "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" build console
      ;;
    *)
      echo "Unknown build target: $target" >&2
      usage >&2
      exit 2
      ;;
  esac
}

case "${1:-up}" in
  up)
    build_target all
    "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" up -d console
    echo "Console running in Docker: http://127.0.0.1:${BOT_CONSOLE_PORT:-8090}"
    ;;
  stop|down)
    "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" down
    ;;
  restart)
    "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" restart console
    ;;
  status|ps)
    "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" ps
    docker ps --filter "name=datsescape-" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}"
    ;;
  build)
    build_target "${2:-all}"
    ;;
  logs)
    "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" logs -f "${2:-console}"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    exec "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" "$@"
    ;;
esac
