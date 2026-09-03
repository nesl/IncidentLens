FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /build
COPY requirements.txt /build/incidentlens/requirements.txt
RUN pip install --no-cache-dir -r /build/incidentlens/requirements.txt

COPY --from=urban_observations / /build/urban-observations
COPY pyproject.toml README.md /app/
COPY detection /app/detection
COPY utilities /app/utilities
RUN pip install --no-cache-dir --no-deps /build/urban-observations \
    && pip install --no-cache-dir --no-deps /app \
    && rm -rf /build

WORKDIR /app
CMD ["python", "-m", "detection.full_pipeline"]
