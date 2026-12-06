# Сайт дообучения в контейнере, только CPU
# Сборка из папки web: docker compose up -d --build (контекст сборки - папка Ilya_Lyamin)
# Веса, models.json, фото карт и запуски не входят в образ, а подключаются папками в docker-compose.yml
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=5000

WORKDIR /app/Ilya_Lyamin

# torch без CUDA: на сервере нет GPU, а сборка с CUDA весит несколько гигабайт
COPY web/requirements.txt web/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r web/requirements.txt

COPY article_RND/*.py article_RND/
COPY upgrade_rnd/*.py upgrade_rnd/
COPY fine_tuning/*.py fine_tuning/
COPY web/*.py web/
COPY web/static web/static

EXPOSE 5000
CMD ["python", "web/app.py"]
