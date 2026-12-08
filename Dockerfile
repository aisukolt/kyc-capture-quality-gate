FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV KYC_MODEL_PATH=/models/model.pt
EXPOSE 8000
CMD ["uvicorn", "kyc_capture_quality.api:app", "--host", "0.0.0.0", "--port", "8000"]

