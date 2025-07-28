# --- Build Stage ---
# This stage installs all build-time dependencies and Python packages using uv.
FROM python:3.11-slim-bookworm as builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app"
ENV CUDA_VISIBLE_DEVICES=""

WORKDIR /app

# Copy dependency definition files
COPY requirements.txt .

# Install all Python dependencies using uv sync
RUN pip install requirements.txt

COPY src/ src/

# Create and switch to a non-root user for security
RUN useradd -m -s /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

# Command to run your application
CMD ["python", "src/main.py"]