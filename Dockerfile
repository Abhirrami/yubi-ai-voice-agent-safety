FROM python:3.11-slim

WORKDIR /app

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY dashboard/ ./dashboard/
COPY run.py ./run.py

# Test stage: run the full invariant + accuracy + throughput suite.
#   docker build -t yubi-voice-safety-test .
#   docker run --rm yubi-voice-safety-test
FROM python:3.11-slim AS test
WORKDIR /app
COPY --from=0 /usr/local /usr/local
COPY --from=0 /app /app
CMD ["sh", "-c", "python -m pytest -v && python -m src.evaluate && python -m src.engine"]

# Service stage: run the FastAPI microservice + dashboard.
#   docker build -t yubi-voice-safety .
#   docker run --rm -p 8000:8000 yubi-voice-safety
FROM python:3.11-slim AS service
WORKDIR /app
COPY --from=0 /usr/local /usr/local
COPY --from=0 /app /app
EXPOSE 8000
CMD ["python", "run.py", "--no-install"]
