FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt \
 && python -m textblob.download_corpora lite \
 && python -m nltk.downloader -d /usr/local/share/nltk_data punkt punkt_tab

# Bake the public Hugging Face base models into the image so cold starts are fast
RUN python -c "from transformers import AutoTokenizer, AutoModel, pipeline; \
AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
AutoModel.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
pipeline('text-classification', model='cardiffnlp/twitter-roberta-base-irony')"

COPY . .

# One worker: each worker loads ~1.5 GB of models into RAM. Threads handle concurrency.
CMD gunicorn "src.app:create_app()" --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 300
