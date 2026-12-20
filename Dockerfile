FROM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package.json .
RUN npm install --no-audit --no-fund --no-update-notifier
COPY frontend/ .
RUN npm test && npm run build

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/work OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /work
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt && pip check && python -c "import pyarrow,numpy,fastapi,streamlit,sklearn,xgboost;print(numpy.__version__,pyarrow.__version__)"
COPY --from=frontend /ui/dist /opt/iq-ui
COPY . .
RUN python -m compileall -q -f -x 'node_modules' /work && python -c "from api import app"
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
