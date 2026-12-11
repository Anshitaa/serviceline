# syntax=docker/dockerfile:1

# ---- stage 1: build the React dashboard ------------------------------------------
FROM node:20-slim AS dashboard
WORKDIR /app/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

# ---- stage 2: the API ------------------------------------------------------------
FROM python:3.13-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PORT=8000
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY serviceline/ serviceline/
COPY --from=dashboard /app/dashboard/dist dashboard/dist

# Bake in a small simulated evaluation run so /dashboard has something to show on first start.
# (Mock model, simulated latency: the dashboard labels it as such.) Disable with --build-arg SEED_RUN=0.
ARG SEED_RUN=1
RUN mkdir -p runs && if [ "$SEED_RUN" = "1" ]; then python -m serviceline.harness --calls 300 --concurrency 100 --out runs >/dev/null; fi

RUN useradd --system --uid 10001 --no-create-home app && chown -R app /app/runs
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/readyz', timeout=2)"

# One worker on purpose: call state and the mock booking system live in this process's memory.
# Running more than one instance splits that state (see docs/DEPLOY.md before scaling out).
CMD ["sh", "-c", "exec uvicorn serviceline.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
