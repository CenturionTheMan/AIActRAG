PY := .venv/bin/python

.PHONY: install download db frontend api dev-frontend docker

install:
	$(PY) -m pip install -r backend/requirements-dev.txt
	cd frontend && npm install

# Fetch the latest AI Act from EUR-Lex into data/xml
download:
	$(PY) backend/ingest/download_ai_act.py

# Build data/ai_act.db from data/xml (pass extra flags with ARGS="--model ...")
db:
	$(PY) backend/ingest/build_db.py $(ARGS)

frontend:
	cd frontend && npm run build

api:
	cd backend && ../$(PY) -m uvicorn api.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

docker:
	docker build -t ai-act-rag .
	docker run --rm -p 127.0.0.1:8000:8000 --env-file .env ai-act-rag
