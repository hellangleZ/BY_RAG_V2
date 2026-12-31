FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Default command starts ONE stateless API node; scale horizontally with more containers
# (`docker compose up --scale api=N`). Do NOT add --workers > 1 unless AUTH_SECRET_KEY and
# JOB_BACKEND=redis are configured (see README "多进程 / 多节点部署").
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
