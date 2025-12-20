#!/bin/bash

# Fail on error
set -e

# Ensure DVC is initialized (in case .dvc folder was not copied)
if [ ! -d ".dvc" ]; then
    echo "Initializing DVC..."
    dvc init --no-scm
    dvc remote add -d origin https://dagshub.com/se4ai2526-uniba/Hopcroft.dvc
fi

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
dvc pull models/random_forest_tfidf_gridsearch.pkl.dvc \
         models/tfidf_vectorizer.pkl.dvc \
         models/label_names.pkl.dvc

# Create Nginx temp directories
mkdir -p /tmp/client_temp /tmp/proxy_temp /tmp/fastcgi_temp /tmp/uwsgi_temp /tmp/scgi_temp

echo "Checking models existence..."
ls -la models/

echo "Starting FastAPI application in background..."
uvicorn hopcroft_skill_classification_tool_competition.main:app --host 127.0.0.1 --port 8000 >> /tmp/fastapi.log 2>&1 &

# Wait for API to start
echo "Waiting for API to start..."
sleep 15

echo "Starting Nginx reverse proxy..."
# Check if nginx is in path
if ! command -v nginx &> /dev/null; then
    echo "ERROR: nginx not found in PATH"
    exit 1
fi
nginx -c /app/nginx.conf -g "daemon off;" >> /tmp/nginx_startup.log 2>&1 &

echo "Waiting for Nginx to initialize..."
sleep 5

# Check if Nginx is running
if ps aux | grep -v grep | grep -q "nginx"; then
    echo "Nginx is running."
else
    echo "ERROR: Nginx failed to start. Logs:"
    cat /tmp/nginx_startup.log
    # Try to start it without the config to see if it's a binary issue
    # nginx -v
fi

echo "Starting Streamlit application..."
export API_BASE_URL="http://127.0.0.1:8000"
streamlit run hopcroft_skill_classification_tool_competition/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
