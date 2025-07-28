# --- Build Stage ---
# This stage installs all build-time dependencies and Python packages using uv.
FROM python:3.11-slim-bookworm as builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app"
ENV CUDA_VISIBLE_DEVICES=""

WORKDIR /app

# Install uv - essential for dependency management
RUN pip install --no-cache-dir uv==0.1.39

# Copy dependency definition files
COPY pyproject.toml .
COPY uv.lock .

# Install all Python dependencies using uv sync
RUN uv sync --system

COPY src/ src/

# --- Runtime Stage ---
FROM python:3.11-slim-bookworm as runner

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app"
ENV CUDA_VISIBLE_DEVICES=""

WORKDIR /app

# Copy installed Python packages from the builder stage
# uv sync --system installs into /usr/local/lib/python3.11/site-packages
# Copy your application source code
COPY --from=builder /usr/local/lib/python3.11/site-packages/ /usr/local/lib/python3.11/site-packages/
COPY --from=builder /app/src/ /app/src/

# Create and switch to a non-root user for security
RUN useradd -m -s /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

# Command to run your application
CMD ["python", "src/main.py"]