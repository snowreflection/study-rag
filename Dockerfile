# StudyRAG Studio — CPU-only Python 3.11 image
# Build:  docker build -t studyrag-studio .
# Run:    docker run --rm -p 8000:8000 -e DEEPSEEK_API_KEY=... studyrag-studio
# NOTE: this file is a declared, self-consistent build recipe (no daemon is required locally).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.lock pyproject.toml README.md ./
RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.lock \
    && python -m pip install -e . --no-deps \
    && python -m pip check

COPY app ./app
COPY corpus ./corpus
COPY reports ./reports
COPY evals ./evals

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
