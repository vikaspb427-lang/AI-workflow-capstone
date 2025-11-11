# Minimal Dockerfile for serving the model
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "deployment.app:app"]
