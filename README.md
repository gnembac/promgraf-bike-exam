# Exam of the Prometheus & Grafana course

This project implements a complete monitoring stack for a **Bike Sharing** regression model predicting the target variable `cnt` from the UCI Bike Sharing dataset.

The stack includes:

- A **FastAPI** service exposing prediction and evaluation endpoints
- **Prometheus** for metrics scraping and alerting
- **Grafana** for dashboards and visualization
- **Node Exporter** for infrastructure monitoring
- A **Makefile** for reproducible startup, shutdown, evaluation, and alert triggering

The goal of the project is to monitor both:
- **API performance**
- **Model performance**
- **Data drift / model drift signals**
- **Infrastructure health**

## Repository Structure

```text
├── deployment
│   ├── grafana
│   │   ├── dashboards
│   │   │   ├── api-performance.json
│   │   │   ├── infrastructure-overview.json
│   │   │   └── model-performance-drift.json
│   │   └── provisioning
│   │       ├── dashboards
│   │       │   └── dashboards.yaml
│   │       └── datasources
│   │           └── datasources.yaml
│   ├── prometheus
│   │   ├── prometheus.yml
│   │   └── rules
│   │       └── alert_rules.yml
├── scripts
│   └── generate_traffic.sh
├── src
│   └── api
│       ├── Dockerfile
│       ├── main.py
│       ├── requirements.txt
│       └── data
│           └── hour.csv
├── docker-compose.yml
├── Makefile
└── run_evaluation.py
```

## Exam Context

You are tasked with implementing a comprehensive monitoring solution for a bike sharing prediction model (`cnt`) based on the **Bike Sharing UCI** dataset.

The objective is to ensure that:
- prediction requests are monitored,
- model evaluation metrics are exposed,
- drift signals are tracked,
- dashboards are automatically provisioned,
- alerts can be triggered and verified.

Initial template repository:

[https://github.com/DataScientest/PromGraf-MLOps-Exam-Student](https://github.com/DataScientest/PromGraf-MLOps-Exam-Student)

## Dataset Variables

- **Target variable:** `cnt`
- **Numerical variables:** `temp`, `atemp`, `hum`, `windspeed`, `mnth`, `hr`, `weekday`
- **Categorical variables:** `season`, `holiday`, `workingday`, `weathersit`

## Implemented Features

### 1. FastAPI regression API

The API is implemented in `src/api/main.py`.

It:
- loads and prepares the Bike Sharing dataset,
- trains a `RandomForestRegressor` on **January 2011** data,
- keeps the trained model in memory,
- exposes prediction and monitoring endpoints.

### 2. Endpoints

- `GET /`
  - Welcome message

- `GET /health`
  - Health status of the API
  - Confirms whether the model and reference dataset are loaded

- `POST /predict`
  - Accepts bike sharing features
  - Returns a predicted bike count

- `POST /evaluate`
  - Accepts current evaluation data for a given time period
  - Runs prediction on the batch
  - Computes regression metrics
  - Runs Evidently-based drift analysis
  - Updates Prometheus gauges

- `POST /trigger-drift`
  - Intentionally sets extreme metric values
  - Used to test alerting behavior

- `GET /metrics`
  - Exposes Prometheus metrics

## Prometheus Metrics

The following metrics are instrumented:

- `api_requests_total`
  - Counter
  - Labels: `endpoint`, `method`, `status_code`

- `api_request_duration_seconds`
  - Histogram
  - Labels: `endpoint`, `method`, `status_code`

- `model_rmse_score`
  - Gauge

- `model_mae_score`
  - Gauge

- `model_r2_score`
  - Gauge

- `model_mape_score`
  - Gauge

- `evidently_data_drift_detected_status`
  - Gauge
  - `1` means drift detected, `0` means no drift detected

### Why the custom metric is relevant

Two additional model monitoring signals are used:

- `model_mape_score` helps interpret prediction error in relative terms
- `evidently_data_drift_detected_status` provides a simple and alert-friendly drift signal for dashboarding and alerting

## Docker Compose Services

The stack starts the following services:

- `bike-api` on port `8080`
- `prometheus` on port `9090`
- `grafana` on port `3000`
- `node-exporter` on port `9100`

## Prometheus Configuration

Prometheus scrapes:
- `bike-api`
- `node-exporter`
- `prometheus`

An alert rule is defined in:

```text
deployment/prometheus/rules/alert_rules.yml
```

### Implemented Prometheus Alert

- **BikeApiDown**
  - Condition: `up{job="bike-api"} == 0`
  - Duration: `for: 1m`

This alert verifies that the API is reachable.

## Grafana Dashboards

Grafana is configured using **Dashboards as Code**.

Provisioning files:
- `deployment/grafana/provisioning/datasources/datasources.yaml`
- `deployment/grafana/provisioning/dashboards/dashboards.yaml`

Dashboard JSON files:
- `deployment/grafana/dashboards/api-performance.json`
- `deployment/grafana/dashboards/model-performance-drift.json`
- `deployment/grafana/dashboards/infrastructure-overview.json`

### Dashboard 1: API Performance

Includes:
- request rate
- API latency (P95)
- error rate

### Dashboard 2: Model Performance & Drift

Includes:
- RMSE
- MAE
- R2
- MAPE
- drift detection status

### Dashboard 3: Infrastructure Overview

Includes:
- CPU usage
- memory usage
- disk usage

## Alerting

### Prometheus alert
A Prometheus alert is configured for API availability.

### Grafana alert
A Grafana UI alert should be configured on an ML metric, for example:
- `model_rmse_score > threshold`
- or `evidently_data_drift_detected_status == 1`

The `fire-alert` Make target can be used to trigger this state intentionally.

## Traffic Simulation

A shell script is provided:

```text
scripts/generate_traffic.sh
```

It sends repeated POST requests to `/predict` using realistic Bike Sharing samples.

## Evaluation Script

The provided script:

```text
run_evaluation.py
```

fetches the Bike Sharing dataset, prepares weekly February batches, and sends them to:

```text
POST /evaluate
```

This updates the model monitoring metrics in Prometheus.

## Makefile Targets

The root `Makefile` contains the following targets:

- `make all`
  - Start all services

- `make stop`
  - Stop all services

- `make traffic`
  - Generate prediction traffic on `/predict`

- `make evaluation`
  - Run `run_evaluation.py`

- `make fire-alert`
  - Trigger artificial drift / degraded model metrics

- `make ps`
  - Show running services

## How to Run

### 1. Start the full stack

```bash
make all
```

### 2. Check API health

```bash
curl -s http://localhost:8080/health | python -m json.tool
```

### 3. Generate traffic

```bash
make traffic
```

### 4. Run evaluation

```bash
make evaluation
```

### 5. Trigger alert state

```bash
make fire-alert
```

### 6. Check running services

```bash
make ps
```

## Access URLs

- API: [http://localhost:8080](http://localhost:8080)
- Prometheus: [http://localhost:9090](http://localhost:9090)
- Grafana: [http://localhost:3000](http://localhost:3000)
- Node Exporter: [http://localhost:9100](http://localhost:9100)

Default Grafana login:
- user: `admin`
- password: `admin`

## Final Deliverable

The final submission must be a `.tar` or `.zip` archive containing:
- source code
- Docker and Compose files
- Prometheus configuration
- Grafana provisioning files
- dashboard JSON files
- Makefile
- evaluation script
- traffic script

Example archive command:

```bash
tar --exclude='.git' --exclude='__pycache__' --exclude='.venv' --exclude='*.pyc' -cvf bike-monitoring-exam.tar .
```

## Notes

- The model is trained once on startup using January 2011 reference data.
- Evaluation batches use later periods to simulate production monitoring.
- The `trigger-drift` endpoint is intentionally used for alert testing.
- Dashboard provisioning requires correct JSON file paths and Grafana provisioning mounts.

## Grafana Provisioning Troubleshooting

Grafana dashboard provisioning uses a file-based provider located at:

`/etc/grafana/provisioning/dashboards/dashboards.yaml`

Dashboard JSON files must be placed in the folder configured in `options.path`, which is:

`/var/lib/grafana/dashboards`

If dashboards do not appear in Grafana, check:
- the provider YAML path,
- the dashboard JSON mount path,
- the validity of the JSON files,
- Grafana startup logs for provisioning errors.

## Grafana Dashboard Provisioning

Grafana dashboards are provisioned via file-based configuration.

- Provider file: `/etc/grafana/provisioning/dashboards/dashboards.yaml`
- Dashboard JSON files: `/var/lib/grafana/dashboards`
- Datasource file: `/etc/grafana/provisioning/datasources/datasources.yaml`

The dashboard provider loads all JSON dashboard definitions from the configured path at startup and continuously watches for updates.

If dashboards are not visible, check:
- the provider YAML path,
- the dashboard JSON mount path,
- the validity of the JSON files,
- Grafana logs for provisioning errors.