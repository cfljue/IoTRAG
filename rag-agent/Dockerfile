FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/rag-agent

COPY rag-agent/requirements-core.txt .
RUN python -m pip install --no-cache-dir -r requirements-core.txt

COPY rag-agent /workspace/rag-agent

EXPOSE 8000

CMD ["python", "src/server.py"]
