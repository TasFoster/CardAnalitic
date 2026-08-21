# Стартовый образ конкурса — уже содержит torch/transformers/CUDA-рантайм.
# Свой образ нужен, т.к. requirements.txt включает пакеты, которых может не быть
# в baseline-образе (scikit-learn для CategoryScorer и т.п.).
FROM odsai/ecup26-quality-baseline:1.0

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY run.py train.py check_submission.py ./

# Дублирует entry_point из metadata.json — нужен для локального docker run
# при отладке; проверяющая система запускает решение по metadata.json, не по этому ENTRYPOINT.
ENTRYPOINT ["python", "-u", "run.py"]
