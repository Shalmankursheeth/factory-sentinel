# Build from the factory-sentinel folder:  docker build -f station/Dockerfile -t inspection-station .
FROM python:3.12-slim
WORKDIR /srv
COPY station/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY station/app.py station/index.html station/steel.onnx ./station/
COPY real_measure/measure_photos.py ./real_measure/
ENV DATABASE_URL=sqlite:////data/station.db REJECT_SIGNAL=/data/reject_signal.json
VOLUME /data
EXPOSE 8000
WORKDIR /srv/station
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
