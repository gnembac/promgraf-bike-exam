.DEFAULT_GOAL := help

COMPOSE := docker compose
PYTHON := python
API_URL := http://localhost:8080

.PHONY: help all build stop down restart ps logs evaluation fire-alert test-api test-metrics

help: ## Zeigt alle verfügbaren Targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

all: ## Startet alle Services (API, Prometheus, Grafana, node-exporter)
	$(COMPOSE) up -d --build

build: ## Baut alle Container neu
	$(COMPOSE) build

stop: ## Stoppt alle Services
	$(COMPOSE) down

down: ## Alias für stop
	$(COMPOSE) down

restart: ## Startet den Stack neu
	$(COMPOSE) down
	$(COMPOSE) up -d --build

ps: ## Zeigt laufende Container
	$(COMPOSE) ps

logs: ## Zeigt Logs aller Services
	$(COMPOSE) logs -f

fire-alert: ## Löst absichtlich einen ML-Alert über /trigger-drift aus
	curl -X POST $(API_URL)/trigger-drift -H "accept: application/json"

test-api: ## Testet, ob die API erreichbar ist
	curl -s $(API_URL)/ | python -m json.tool

test-metrics: ## Testet, ob der /metrics Endpoint erreichbar ist
	curl -s $(API_URL)/metrics | head

health: ## Prüft Health Endpoint
	curl -s http://localhost:8080/health | python -m json.tool

traffic: ## Generiert Test-Traffic auf /predict
	bash scripts/generate_traffic.sh

evaluation: ## Führt run_evaluation.py aus, um Modellmetriken zu aktualisieren
	test -f run_evaluation.py && $(PYTHON) run_evaluation.py || echo "run_evaluation.py fehlt noch"