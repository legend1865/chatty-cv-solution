FROM python:3.11-slim-bookworm
WORKDIR /solution
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chmod=755 run /solution/run
COPY vision.py speaker.py ./
COPY models/ models/
