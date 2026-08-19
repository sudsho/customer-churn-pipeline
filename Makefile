.PHONY: install smoke train serve test docker-build clean

install:
	pip install -r requirements.txt

smoke:
	python scripts/smoke.py

train:
	python -m src.train --config configs/default.yaml

train-grid:
	python -m src.train --config configs/grid.yaml

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -q

docker-build:
	docker build -t customer-churn-pipeline:latest .

docker-run:
	docker run --rm -p 8000:8000 customer-churn-pipeline:latest

clean:
	rm -rf models/*.pkl artifacts/*.json __pycache__ .pytest_cache
