FROM python:3.12-slim

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy the application into the container.
COPY . /app

RUN pip install uv uvicorn

# Install the application dependencies.
WORKDIR /app
RUN uv pip install --no-cache-dir --index-strategy unsafe-best-match -r requirements.txt

EXPOSE 8000