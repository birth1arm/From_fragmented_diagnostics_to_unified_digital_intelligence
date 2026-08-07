FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y python3.11 python3.11-dev python3-pip git libgl1 libglib2.0-0 && apt-get clean && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY requirements.txt pyproject.toml ./
COPY code ./code
RUN python3.11 -m pip install --no-cache-dir --upgrade pip==25.0 && python3.11 -m pip install --no-cache-dir -r requirements.txt && python3.11 -m pip install --no-cache-dir .
ENTRYPOINT ["python3.11"]
