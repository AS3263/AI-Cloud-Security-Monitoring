# AI Cloud Security Monitor

A system that watches network traffic and detects cyber attacks using AI models.
It runs three parts together: an API that does the predictions, a dashboard you
open in your browser to see live alerts, and a monitor that feeds data through
the AI.

---

## What You Need Before Starting

You only need two things installed on your computer. Everything else is handled
automatically.

**1. Docker Desktop**

Docker is what runs the whole project. You do not need Python or anything else
installed manually.

- Download it from: https://www.docker.com/products/docker-desktop
- Install it and open it
- Wait until the bottom left corner says "Engine running"


## Step 1 - Check Your Folder Is Complete

Before running anything, make sure these files and folders are present:

    Final_Project_AI_Cloud_Security/
    |
    |-- docker-compose.yml
    |-- Dockerfile
    |-- Dockerfile.dashboard
    |-- .dockerignore
    |-- main.py
    |-- api_service.py
    |-- dashboard.py
    |-- realtime.py
    |-- logger.py
    |-- config_loader.py
    |-- preprocessing.py
    |-- model_manager.py
    |-- simulate_realtime.py
    |-- test_system.py
    |
    |-- config/
    |   |-- config.yaml
    |
    |-- models_saved/
    |   |-- random_forest.pkl
    |   |-- xgboost.pkl
    |   |-- mlp.pkl
    |   |-- isolation.pkl
    |   |-- scaler.pkl
    |   |-- feature_columns.pkl
    |
    |-- data_cache/
        |-- train_data.npz
        |-- test_data.npz

IMPORTANT: The models_saved and data_cache folders must already contain their
files before you start Docker. These are created by training the models. If
they are missing, see the Troubleshooting section at the bottom.

---

## Step 3 - Start Everything

In your terminal, make sure you are inside the project folder. Then run this
one command:

    docker-compose up -d --build

This will build and start all three parts of the system automatically, in the
correct order.

The first time you run this it will take around 5 to 10 minutes because Docker
needs to download and set up everything inside its containers. After the first
time it will be much faster.

You will know it is done when your terminal returns to the command prompt and
stops printing messages.

---

## Step 4 - Open the Dashboard

Once the system is running, open any web browser and go to:

    http://localhost:8501

You will see the live security dashboard showing attack alerts, severity levels,
attack types, and score charts that update automatically.

---

## Step 5 - Check That Everything Is Running

Open a new terminal window and type:

    docker-compose ps

You should see all three services listed with a status of Up or healthy:

    NAME                      STATUS
    ai_security_api           Up (healthy)
    ai_security_dashboard     Up (healthy)
    ai_security_monitor       Up

To watch what the system is doing in real time:

    docker-compose logs -f

To watch only the monitor:

    docker-compose logs -f monitor

Press Ctrl and C together to stop watching the logs. This does not stop the
system itself.

---

## Useful Links While the System Is Running

    Dashboard (live alerts)       http://localhost:8501
    API health check              http://localhost:8000/health
    API documentation             http://localhost:8000/docs

---

## Step 6 - Stopping the System

When you are finished, run:

    docker-compose down

This stops everything cleanly. Your model files and log files are not deleted.

---

## Common Commands Summary

    Start (first time or after code changes)    docker-compose up -d --build
    Start (no code changes)                     docker-compose up -d
    Stop                                        docker-compose down
    Check status                                docker-compose ps
    Watch all logs                              docker-compose logs -f
    Watch monitor only                          docker-compose logs -f monitor

---

## Reading the Security Logs

The system writes every detection to a log file at logs/security.log.

To read it on Mac or Linux:

    cat logs/security.log

To read it on Windows:

    type logs\security.log

Each line in the log looks like this:

    2025-01-15 14:32:01 | INFO | Prediction=Batch Alert | Score=0.847231 | Severity=HIGH | AttackTypes=DDoS attacks-LOIC-HTTP:143

---

## Running the Tests

To check that all parts of the system are connected and working correctly, run:

    python test_system.py

Make sure the system is running via docker-compose before you do this.

You should see at the end:

    Result: 28/28 tests passed

---

## Troubleshooting

**Port already in use**

This means another application is using port 8000 or 8501. Close that
application, or run these two commands:

    docker-compose down
    docker-compose up -d --build

**Dashboard is blank or not loading**

The API might still be starting up. Wait two minutes and refresh the browser.
The dashboard only becomes available after the API has fully started.

**Model file not found error**

The models_saved folder is missing or empty. You need to train the models first.
Make sure you have Python installed locally, then run:

    python main.py

This will train all five models and save them into the models_saved folder.
After it finishes, run docker-compose up -d --build again.

**"No CSV files found" message in the monitor logs**

This is not an error. It means the CICIDS 2018 dataset files are not present in
the Data folder. When this happens, the monitor automatically switches to
synthetic simulation mode and generates realistic fake traffic instead. The
dashboard will still work exactly the same.

**Docker Desktop is not running**

Make sure Docker Desktop is open and the engine is running before using any
docker-compose command.

---

## What Each File Does

    main.py                       Master controller, starts the full pipeline
    api_service.py                Runs the AI prediction API on port 8000
    dashboard.py                  The live web dashboard on port 8501
    realtime.py                   Feeds real CSV network data through the AI
    simulate_realtime.py          Generates synthetic traffic if no CSV files found
    preprocessing.py              Cleans and prepares raw data for the models
    model_manager.py              Trains and loads all AI models
    logger.py                     Writes alerts to logs/security.log
    config_loader.py              Reads settings from config/config.yaml
    evaluate_models.py            Measures accuracy of each model
    abrt.py                       ABRT framework for per-category thresholds
    swbd.py                       Bot detector using traffic timing patterns
    per_attack_analysis.py        Per-attack-type detection analysis
    per_category_threshold.py     Optimises thresholds per attack category
    advanced_evaluation.py        Cross-validation and speed benchmarks
    generate_evaluation_plots.py  Generates all result charts
    test_system.py                Runs 28 checks to verify the full system
    docker-compose.yml            Defines and connects all three services
    Dockerfile                    Builds the API and Monitor container
    Dockerfile.dashboard          Builds the Dashboard container

---

## Project Information

    Project title    AI-Powered Cloud Security Monitoring Platform
    Dataset          CICIDS 2018 (Canadian Institute for Cybersecurity)
    Models           Random Forest, XGBoost, MLP, Isolation Forest, Autoencoder
    Contributions    ABRT Framework, SWBD Bot Detector
    University       Anglia Ruskin University, Cambridge
