FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Mount /documents at runtime: docker run -v /host/docs:/documents ...
ENTRYPOINT ["python", "ingest.py"]
