# Document AI System - container image.
#
# Build:                    docker build -t docai .
# Build (no TensorFlow):    docker build --build-arg INSTALL_TENSORFLOW=0 -t docai .
# Run:                      docker run -p 8080:8080 docai      then open http://localhost:8080/
#
# The model is downloaded from MODEL_URL while building. If the download fails the image is still
# built, and the app then works out the document type from the words on the page.

FROM python:3.12-slim

ARG INSTALL_TENSORFLOW=1
ARG MODEL_URL="https://github.com/adars904/intelligent-document-processing-system/releases/download/model-v1/transfer_model_phase25.keras"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATABASE_URL=sqlite:////tmp/docai.db \
    UPLOAD_DIR=/tmp/uploads \
    TF_CPP_MIN_LOG_LEVEL=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt
RUN if [ "$INSTALL_TENSORFLOW" = "1" ]; then pip install tensorflow; fi

COPY api ./api
COPY extraction ./extraction
COPY frontend ./frontend
COPY data/class_indices.json ./data/class_indices.json

RUN mkdir -p models \
    && if [ "$INSTALL_TENSORFLOW" = "1" ] && [ -n "$MODEL_URL" ]; then \
         python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], 'models/transfer_model_phase25.keras')" "$MODEL_URL" \
         || echo "The model could not be downloaded. Continuing without it."; \
       fi

RUN useradd --create-home appuser && mkdir -p /tmp/uploads && chown -R appuser /app /tmp/uploads
USER appuser

EXPOSE 8080

# Cloud Run and similar services tell the app which port to use through PORT.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
