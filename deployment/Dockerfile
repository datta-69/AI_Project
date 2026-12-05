FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY machine_learning/__init__.py ./machine_learning/__init__.py
COPY machine_learning/configs ./machine_learning/configs
COPY machine_learning/src ./machine_learning/src
COPY machine_learning/model_registry/production_model.json ./machine_learning/model_registry/production_model.json
COPY machine_learning/saved_models/best_model.joblib ./machine_learning/saved_models/best_model.joblib
COPY machine_learning/evaluation_results ./machine_learning/evaluation_results

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "backend.run:app"]
