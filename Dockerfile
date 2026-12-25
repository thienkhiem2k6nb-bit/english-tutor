FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    SESSION_DB=/home/user/sessions.db

# Hugging Face Spaces runs containers as UID 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /app

# CPU build of torch first: the default Linux wheel pulls several GB of CUDA libraries.
# For a GPU Space, delete this line.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user:user . .
USER user

EXPOSE 7860
# Every extra worker loads its own copy of the models (about 6 GB RAM on CPU).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
