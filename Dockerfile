# Container for the web app (app/app.py), used by the Hugging Face Space (Docker SDK) and for local tests:
#   docker build -t cme434-app .
#   docker run --rm -p 7860:7860 cme434-app        then open http://localhost:7860
# Hugging Face runs the container as user 1000 and sends visitors to port 7860 (app_port in the Space's README).
# The repository must hold the data files (the public copy does: data/processed, models, data/raw/gee).
FROM python:3.12-slim

# System libraries the Python wheels do not bring: the OpenMP runtime for LightGBM and XGBoost, and the XML parser
# rasterio's GDAL links to ("ImportError: libexpat.so.1" without it). GDAL and PROJ themselves come in the wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CME434_PUBLIC=1
WORKDIR $HOME/app

# Packages first, so a change in the code does not reinstall them.
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user . .

EXPOSE 7860
# XSRF protection is off because the Space shows the app inside an iframe on huggingface.co, where Streamlit's
# XSRF cookie is blocked and file uploads (Data & model page) would fail with "403 Forbidden".
CMD ["python", "-m", "streamlit", "run", "app/app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
