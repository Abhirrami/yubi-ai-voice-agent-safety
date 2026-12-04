.PHONY: run test eval bench api docker-test docker-service

# Single-command local execution: install, verify, benchmark, then serve.
run:
	python run.py

test:
	python -m pytest -v

eval:
	python -m src.evaluate

bench:
	python -m src.benchmark --calls 1000 --workers 8 --turns-per-call 9 --queue-maxsize 1024 --out reports

api:
	python -m uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-test:
	docker build -t yubi-voice-safety-test --target test .
	docker run --rm yubi-voice-safety-test

docker-service:
	docker build -t yubi-voice-safety --target service .
	docker run --rm -p 8000:8000 yubi-voice-safety
