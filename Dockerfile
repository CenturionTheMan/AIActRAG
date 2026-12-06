# Stage 1: build the Svelte frontend
FROM node:24-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: API serves the API and frontend/dist from one process
FROM python:3.12-slim
WORKDIR /app
# CPU-only torch: the default wheel pulls several GB of CUDA libs we don't use
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt
# Bake the embedding model into the image so startup doesn't download it (must match the "model" setting in data/ai_act.db)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
COPY backend/ backend/
COPY data/ai_act.db data/
COPY --from=frontend /app/frontend/dist frontend/dist
WORKDIR /app/backend
EXPOSE 8000
# Gemini_API_Key comes from the environment (docker run --env-file .env)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
