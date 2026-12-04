FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY chatdft ./chatdft
COPY science ./science
COPY server ./server
COPY client ./client
COPY configs ./configs

RUN pip install --no-cache-dir -e ".[ssh,ui]"

EXPOSE 8000 8501
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
