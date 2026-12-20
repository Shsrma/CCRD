import { vi } from 'vitest';
import type { AlertItem, ModelMetadata, Profile, TransactionDetail } from '../types';

export const ADMIN: Profile = {
  user: { id: 1, username: 'ada', role: 'tenant_admin', otp_enabled: false },
  organization: { id: 1, name: 'Acme', slug: 'acme' },
  permissions: ['transaction:read', 'transaction:score', 'alert:write', 'api_key:manage'],
};
export const VIEWER: Profile = {
  ...ADMIN,
  user: { ...ADMIN.user, username: 'vic', role: 'viewer' },
  permissions: ['transaction:read'],
};

export const YEN_TRANSACTION: TransactionDetail = {
  id: 7,
  transaction_reference: 'tx_yen',
  amount: 5000,
  currency: 'JPY',
  merchant_category: 'digital_goods',
  transaction_hour: 12,
  country: 'JP',
  customer_age_days: 100,
  transactions_last_hour: 0,
  average_transaction_amount: 4500,
  failed_transactions_last_day: 0,
  device_trust_score: 0.9,
  risk_score: 0.01,
  risk_level: 'LOW',
  recommended_action: 'APPROVE',
  reason_codes: '["NORMAL"]',
  triggered_rules: '[]',
  model_version: '9.9.9',
  created_at: '2026-01-01T10:00:00',
};

export const ALERT: AlertItem = {
  id: 3,
  transaction_id: 8,
  transaction_reference: 'tx_bad',
  fraud_score: 0.91,
  threshold: 0.7,
  severity: 'HIGH',
  alert_status: 'pending',
  created_at: '2026-01-01T10:00:00',
};

export const MODEL: ModelMetadata = {
  model_name: 'xgboost',
  model_type: 'test model',
  version: '9.9.9',
  is_operational: true,
  unavailable_reason: null,
  trained_at: '2026-01-01T00:00:00+00:00',
  threshold_config: { low_risk_upper_bound: 0.25, medium_risk_upper_bound: 0.65 },
  input_features: [],
  registered_rules: [],
  evaluation_metrics: { roc_auc: 0.811, pr_auc: 0.422, f1_score: 0.333 },
  evaluation_context: 'Synthetic test',
  synthetic_disclaimer: 'Synthetic only',
};

type Reply = { status?: number; body?: unknown } | Error;
type Handler = Reply | ((request: { headers: Headers; body: unknown; url: string }) => Reply);

/** Replace fetch. Keys look like "GET /alerts"; query strings are ignored when matching. */
export function fakeApi(overrides: Record<string, Handler> = {}) {
  const routes: Record<string, Handler> = {
    'POST /auth/login': { body: { access_token: 'token-1' } },
    'POST /auth/signup': { status: 201, body: {} },
    'POST /auth/logout': { body: {} },
    'GET /auth/me': { body: ADMIN },
    'GET /transactions': {
      body: { total: 120, skip: 0, limit: 25, transactions: [YEN_TRANSACTION] },
    },
    'GET /analytics/summary': {
      body: {
        total: 120,
        actions: { approve: 90, review: 18, decline: 12 },
        score_buckets: [],
        alerts_by_status: { pending: 4 },
        open_alerts: 4,
      },
    },
    'GET /alerts': { body: [ALERT] },
    'GET /model/info': { body: MODEL },
    ...overrides,
  };
  const calls: { key: string; url: string; headers: Headers; body: unknown }[] = [];

  vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => {
    const path = url.replace('/api/v1', '').split('?')[0];
    const key = `${init.method ?? 'GET'} ${path}`;
    const headers = new Headers(init.headers);
    const body: unknown = init.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ key, url, headers, body });
    const handler = routes[key];
    if (!handler) throw new Error(`No fake reply for ${key}`);
    const reply = typeof handler === 'function' ? handler({ headers, body, url }) : handler;
    if (reply instanceof Error) throw reply;
    const { status = 200, body: replyBody } = reply;
    return new Response(status === 204 ? null : JSON.stringify(replyBody), { status });
  });
  return calls;
}
