# multi-stage to keep the runtime image small
FROM python:3.8-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt


FROM python:3.8-slim

RUN useradd -m appuser
WORKDIR /app

# bring in the user-installed deps from the builder
COPY --from=builder /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH

COPY src ./src
COPY configs ./configs
COPY data ./data
# models dir may be empty at build time - mount via volume in compose
RUN mkdir -p ./models ./artifacts && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

ENV MODEL_PATH=/app/models/churn_xgb.pkl
ENV PREPROCESSOR_PATH=/app/models/preprocessor.pkl
ENV PYTHONPATH=/app

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
