FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Model dilatih saat build supaya artifact besar tidak perlu masuk repo.
RUN python -m src.train_compare

ENV PORT=8000
EXPOSE 8000
CMD uvicorn src.main:app --host 0.0.0.0 --port $PORT
