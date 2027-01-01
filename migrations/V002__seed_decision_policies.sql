-- Default Decision Policies for HOME, PDP, CART
INSERT INTO decision_policies (
  placement, max_per_shop, max_per_category, bandit_explore_ratio,
  min_stock_threshold, enable_uplift_voucher, updated_by
) VALUES
  ('HOME', 2, 4, 0.150, 1, 1, 'system'),
  ('PDP',  2, 4, 0.100, 1, 1, 'system'),
  ('CART', 2, 4, 0.050, 1, 1, 'system')
ON DUPLICATE KEY UPDATE
  updated_at = CURRENT_TIMESTAMP(3);
