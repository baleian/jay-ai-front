FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY . .

RUN uv sync

# Expose the application port
EXPOSE 8501

# Command to run the application
CMD ["uv", "run", "streamlit", "run", "app.py"]
