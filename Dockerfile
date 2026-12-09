FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TEA_ROAST_DB_PATH=/app/data/tea_roast_feats.sqlite \
    TEA_ROAST_POLICY_PATH=/app/configs/oolong_roast_policy.json \
    TEA_ROAST_SEED_PATH=/app/configs/charcoal_kiln_seed.json

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src

RUN mkdir -p /app/data

COPY tests ./tests
EXPOSE 8000

CMD ["python3", "-m", "tea_roast_feats.server", "--host", "0.0.0.0", "--port", "8000"]
