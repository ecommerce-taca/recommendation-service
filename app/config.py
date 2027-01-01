from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = "development"
    app_port: int = 8091
    mysql_dsn: str = "mysql+aiomysql://root:password@127.0.0.1:3306/recommendationdb"
    redis_url: str = "redis://127.0.0.1:6379/2"
    elasticsearch_url: str = "http://127.0.0.1:9200"
    elasticsearch_index: str = "taca_rec_items_v1"
    kafka_bootstrap_servers: str = "127.0.0.1:9092"
    kafka_consumer_group: str = "recommendation-service-v1"
    minio_endpoint: str = "http://127.0.0.1:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "taca-recommendations"
    trusted_gateway_token: str = ""
    embedder_backend: str = "auto"
    enable_background_workers: bool = False
    local_onnx_path: str = "artifacts/lgbm_ranker_int8.onnx"
    telemetry_rate_limit_per_min: int = 120


def get_settings() -> Settings:
    return Settings()
