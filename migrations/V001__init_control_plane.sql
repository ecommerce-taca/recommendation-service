-- Control-Plane MySQL 8.4 DDL (docs/recommendation-docs/docs/db/recommendation.md)

CREATE TABLE IF NOT EXISTS model_registry (
  model_id CHAR(36) PRIMARY KEY,
  model_name VARCHAR(100) NOT NULL,
  version VARCHAR(50) NOT NULL,
  placement VARCHAR(32) NOT NULL,
  framework VARCHAR(32) NOT NULL DEFAULT 'LIGHTGBM_ONNX',
  artifact_uri VARCHAR(512) NOT NULL,
  metrics_json JSON NOT NULL,
  status VARCHAR(24) NOT NULL DEFAULT 'STAGING',
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  UNIQUE KEY uq_model_name_version (model_name, version),
  KEY idx_model_placement_status (placement, status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS experiments (
  experiment_id CHAR(36) PRIMARY KEY,
  name VARCHAR(120) NOT NULL,
  placement VARCHAR(32) NOT NULL,
  control_model_id CHAR(36) NOT NULL,
  treatment_model_id CHAR(36) NOT NULL,
  traffic_split_pct TINYINT UNSIGNED NOT NULL DEFAULT 10,
  status VARCHAR(24) NOT NULL DEFAULT 'DRAFT',
  start_at DATETIME(3) NULL,
  end_at DATETIME(3) NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  CONSTRAINT fk_exp_control FOREIGN KEY (control_model_id) REFERENCES model_registry(model_id),
  CONSTRAINT fk_exp_treatment FOREIGN KEY (treatment_model_id) REFERENCES model_registry(model_id),
  KEY idx_exp_placement_status (placement, status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS experiment_metrics_daily (
  metric_date DATE NOT NULL,
  experiment_id CHAR(36) NOT NULL,
  variant VARCHAR(16) NOT NULL,
  impressions BIGINT UNSIGNED NOT NULL DEFAULT 0,
  clicks BIGINT UNSIGNED NOT NULL DEFAULT 0,
  add_to_carts BIGINT UNSIGNED NOT NULL DEFAULT 0,
  orders BIGINT UNSIGNED NOT NULL DEFAULT 0,
  gmv_vnd BIGINT UNSIGNED NOT NULL DEFAULT 0,
  error_rate DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  PRIMARY KEY (metric_date, experiment_id, variant),
  CONSTRAINT fk_emd_exp FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS decision_policies (
  placement VARCHAR(32) PRIMARY KEY,
  max_per_shop TINYINT UNSIGNED NOT NULL DEFAULT 2,
  max_per_category TINYINT UNSIGNED NOT NULL DEFAULT 4,
  bandit_explore_ratio DECIMAL(4,3) NOT NULL DEFAULT 0.150,
  min_stock_threshold INT UNSIGNED NOT NULL DEFAULT 1,
  enable_uplift_voucher TINYINT(1) NOT NULL DEFAULT 1,
  updated_by VARCHAR(64) NOT NULL DEFAULT 'system',
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS sku_bit_mapping (
  bit_offset BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  sku_id VARCHAR(64) NOT NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  UNIQUE KEY uq_sku_bit_sku_id (sku_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS outbox_events (
  event_id CHAR(36) PRIMARY KEY,
  aggregate_id VARCHAR(64) NOT NULL,
  event_type VARCHAR(64) NOT NULL,
  payload_json JSON NOT NULL,
  status VARCHAR(24) NOT NULL DEFAULT 'PENDING',
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  published_at DATETIME(3) NULL,
  KEY idx_outbox_status_created (status, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
