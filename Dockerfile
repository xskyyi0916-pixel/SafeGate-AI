FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-api.txt requirements-llm.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-api.txt -r requirements-llm.txt

COPY src ./src
COPY data ./data
COPY docs ./docs
RUN pip install --no-cache-dir --no-deps -e .

ENV SAFEGATE_DB_PATH=/tmp/safegate_audit.db
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn safegate.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
