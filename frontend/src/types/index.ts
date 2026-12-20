export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH';
export type RecommendedAction = 'APPROVE' | 'REVIEW' | 'DECLINE';
export type ActionFilter = 'ALL' | RecommendedAction;
export type AlertStatus = 'pending' | 'investigating' | 'reviewed' | 'resolved' | 'false_positive';

/** Must match MerchantCategory in ml/preprocessing/schema.py. */
export const MERCHANT_CATEGORIES = [
  'retail',
  'grocery',
  'travel',
  'electronics',
  'digital_goods',
  'gaming',
  'crypto',
  'transfer',
] as const;
export type MerchantCategory = (typeof MERCHANT_CATEGORIES)[number];

/** Must match CurrencyCode in ml/preprocessing/schema.py. */
export const CURRENCIES = ['USD', 'EUR', 'GBP', 'CAD', 'AUD', 'INR', 'JPY'] as const;
export type Currency = (typeof CURRENCIES)[number];

export interface TransactionPayload {
  transaction_reference: string;
  amount: number;
  currency: Currency;
  merchant_category: MerchantCategory;
  transaction_hour: number;
  country: string;
  customer_age_days: number;
  transactions_last_hour: number;
  average_transaction_amount: number;
  failed_transactions_last_day: number;
  device_trust_score: number;
}

export interface TransactionScoreResponse {
  transaction_reference: string;
  risk_score: number;
  risk_level: RiskLevel;
  recommended_action: RecommendedAction;
  reason_codes: string[];
  triggered_rules: string[];
  model_version: string;
  scoring_mode: 'hybrid' | 'rules_only';
  is_synthetic_evaluation: boolean;
}

/** A stored transaction. Records imported from earlier versions may lack most fields. */
export interface TransactionDetail {
  id: number;
  transaction_reference: string | null;
  amount: number;
  currency: string;
  merchant_category: string | null;
  transaction_hour: number | null;
  country: string | null;
  customer_age_days: number | null;
  transactions_last_hour: number | null;
  average_transaction_amount: number | null;
  failed_transactions_last_day: number | null;
  device_trust_score: number | null;
  risk_score: number | null;
  risk_level: RiskLevel | null;
  recommended_action: RecommendedAction | null;
  /** JSON-encoded string arrays. */
  reason_codes: string | null;
  triggered_rules: string | null;
  model_version: string | null;
  created_at: string;
}

export interface TransactionPage {
  total: number;
  skip: number;
  limit: number;
  transactions: TransactionDetail[];
}

export interface AlertItem {
  id: number;
  transaction_id: number;
  transaction_reference: string | null;
  fraud_score: number;
  threshold: number;
  severity: string;
  alert_status: AlertStatus;
  created_at: string;
}

export interface AnalyticsSummary {
  total: number;
  actions: { approve: number; review: number; decline: number };
  score_buckets: { range: string; count: number }[];
  alerts_by_status: Record<string, number>;
  open_alerts: number;
}

export interface ModelMetadata {
  model_name: string | null;
  model_type: string | null;
  version: string;
  is_operational: boolean;
  unavailable_reason: string | null;
  trained_at: string | null;
  threshold_config: { low_risk_upper_bound: number; medium_risk_upper_bound: number };
  input_features: string[];
  registered_rules: {
    name: string;
    description: string;
    enabled: boolean;
    severity: string;
    score_boost: number;
  }[];
  evaluation_metrics: { roc_auc?: number; pr_auc?: number; f1_score?: number } | null;
  evaluation_context: string | null;
  synthetic_disclaimer: string;
}

export interface Profile {
  user: { id: number; username: string; role: string; otp_enabled: boolean };
  organization: { id: number; name: string; slug: string } | null;
  permissions: string[];
}

export interface ApiKeyItem {
  id: number;
  key_name: string;
  key_prefix: string;
  is_active: boolean;
  created_at: string;
  last_used_at: string | null;
}

export interface ApiKeyCreated {
  id: number;
  key_name: string;
  key_prefix: string;
  raw_key: string;
}
