#!/bin/bash

# Fail on error
set -e

# Determine credentials
# Prefer specific DAGSHUB vars, fallback to MLFLOW vars (often the same for DagsHub)
USER=${DAGSHUB_USERNAME:-$MLFLOW_TRACKING_USERNAME}
PASS=${DAGSHUB_TOKEN:-$MLFLOW_TRACKING_PASSWORD}

if [ -n "$USER" ] && [ -n "$PASS" ]; then
    echo "Configuring DVC authentication for DagsHub..."
    # Configure local config (not committed)
    dvc remote modify origin --local auth basic
    dvc remote modify origin --local user "$USER"
    dvc remote modify origin --local password "$PASS"
else
    echo "WARNING: No DagsHub credentials found. DVC pull might fail if the remote is private."
fi

echo "Pulling models from DVC..."
# Pull only the necessary files for inference
dvc pull models/random_forest_tfidf_gridsearch.pkl \
         models/tfidf_vectorizer.pkl \
         models/label_names.pkl

echo "Starting FastAPI application..."
uvicorn hopcroft_skill_classification_tool_competition.main:app --host 0.0.0.0 --port 7860
