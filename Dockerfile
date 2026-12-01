FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENTRYPOINT ["python", "-m", "serving.app"]
CMD ["--input", "data/inference_batch.csv", "--output", "outputs/scored.csv"]
