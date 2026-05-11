# Use a lightweight Python base image
FROM python:3.12-slim

# Install uv (fast Python package manager)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory inside the container
WORKDIR /app

# Copy dependency file first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN uv pip install --system --no-cache-dir --index-strategy unsafe-best-match -r requirements.txt

# Copy the rest of the application source code
COPY . .

# Ensure logs are printed immediately (no buffering)
ENV PYTHONUNBUFFERED=1

# Expose application port
EXPOSE 8000

# Start the FastAPI application using Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]