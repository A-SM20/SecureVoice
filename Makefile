.PHONY: run test serve docker-build docker-run

run:
	python -m src.cli

test:
	pytest -v

serve:
	uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t securevoice-auditor .

docker-run:
	docker run --rm securevoice-auditor
