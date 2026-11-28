FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    NLTK_DATA=/usr/local/share/nltk_data \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt \
 && python -m nltk.downloader -d /usr/local/share/nltk_data \
      punkt punkt_tab brown wordnet averaged_perceptron_tagger averaged_perceptron_tagger_eng conll2000 movie_reviews

# Bake the public Hugging Face base models into the image so cold starts are fast
RUN python -c "from transformers import AutoTokenizer, AutoModel, pipeline; \
AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
AutoModel.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); \
pipeline('text-classification', model='cardiffnlp/twitter-roberta-base-irony')"

COPY . .

# Hugging Face Spaces runs the container as a non-root user (uid 1000):
# make /app writable so the private model download and prototype cache can be saved.
# NLTK data must NOT be writable by others: newer NLTK refuses to load it if it is.
RUN chmod -R a+rwX /app && chmod -R a+rX,go-w /usr/local/share/nltk_data

# PORT defaults to 7860 (Hugging Face Spaces); Railway and others override it.
# One worker: each worker loads ~1.5 GB of models into RAM. Threads handle concurrency.
CMD gunicorn "src.app:create_app()" --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300
