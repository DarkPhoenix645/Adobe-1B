FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app"
ENV CUDA_VISIBLE_DEVICES=""

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

WORKDIR /app

# Copy dependency definition files
COPY requirements.txt .

# Install all Python dependencies using uv sync
RUN pip install -r requirements.txt

COPY src/ src/
COPY models/ models/

# Create and switch to a non-root user for security
RUN useradd -m -s /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

# Command to run your application
CMD ["python", "src/main.py"]