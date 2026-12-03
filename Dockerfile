# One image for both services; docker-compose.yml picks which command to run.
FROM python:3.12-slim
WORKDIR /app

# Install dependencies before copying code: Docker then reuses this slow layer when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
ENV PYTHONPATH=/app/src:/app PYTHONUNBUFFERED=1

# The model and data are mounted at run time (see docker-compose.yml), not baked into the image.
RUN useradd --create-home app
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
