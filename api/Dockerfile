FROM python:3.11-slim

# Work inside /app in the container
WORKDIR /app

# Copy dependencies from the project root into the image
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy MLflow runs and the FastAPI app into the image
COPY mlruns ./mlruns
COPY api/app.py ./app.py

# Expose port 8000 for HTTP
EXPOSE 8000

# Start the FastAPI server when the container runs
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
