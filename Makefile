.PHONY: help dev db migrate ingest test simulate clean

help:
	@echo "Available commands:"
	@echo "  make dev        - Run FastAPI development server"
	@echo "  make db         - Run Alembic migrations"
	@echo "  make migrate    - Generate new Alembic migration"
	@echo "  make ingest     - Ingest sample content data"
	@echo "  make simulate   - Run user simulation"
	@echo "  make test       - Run test suite"
	@echo "  make clean      - Clean generated files"

dev:
	uvicorn src.app:app --reload --host 0.0.0.0 --port 8000

db:
	alembic upgrade head

migrate:
	alembic revision --autogenerate -m "$(msg)"

ingest:
	python src/pipelines/ingest_contents.py --src data/sample_contents.jsonl

simulate:
	python src/pipelines/simulate_users.py

test:
	pytest tests/ -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf data/faiss.index data/faiss_id_map.json
