.PHONY: install data train evaluate api dashboard test lint

install:
	pip install -e '.[train,serve,dashboard,dev]'

data:
	python -m traffic.data.download
	python -m traffic.data.preprocess

train:
	python -m traffic.train --config configs/baseline.yaml
	python -m traffic.train --config configs/lstm.yaml
	python -m traffic.train --config configs/graph_wavenet.yaml

evaluate:
	python -m traffic.evaluate

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check .
