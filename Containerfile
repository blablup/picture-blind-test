# Standard library plus Pillow, which shrinks pictures for judge models and previews.
FROM docker.io/library/alpine:3.23
RUN apk add --no-cache python3 py3-pillow tzdata
COPY app /app
# There is no login. The container listens on all of its own addresses, so publish the port on 127.0.0.1 only.
ENV BLINDTEST_BIND=0.0.0.0 BLINDTEST_DATA=/data BLINDTEST_MODELS=/models PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8013
CMD ["python3", "/app/app.py"]
