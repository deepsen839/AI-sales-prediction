#!/bin/bash

echo "Checking trained models..."

if [ ! -f app/saved_models/training_complete.flag ]; then

    echo "No trained models found."

    echo "Starting training..."

    python -m app.forecasting.train

    touch app/saved_models/training_complete.flag

    echo "Training completed."

else

    echo "Models already trained."

fi

echo "Starting FastAPI server..."

uvicorn app.main:app --host 0.0.0.0 --port 8000