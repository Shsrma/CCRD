import type {
  ActionFilter,
  AlertItem,
  AlertStatus,
  AnalyticsSummary,
  ApiKeyCreated,
  ApiKeyItem,
  ModelMetadata,
  Profile,
  TransactionPage,
  TransactionPayload,
  TransactionScoreResponse,
} from '../types';

const API_BASE = '/api/v1';
const TOKEN_KEY = 'ccrd.token';

/** An error the API reported, or status 0 when it could not be reached. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong';
}

/**
 * The token lives in sessionStorage: it survives a reload and ends with the tab. Any script running
 * on this origin could read it, so the API also sends a strict Content-Security-Policy.
 */
export const session = {
  get token(): string | null {
    return sessionStorage.getItem(TOKEN_KEY);
  },
  set(token: string) {
    sessionStorage.setItem(TOKEN_KEY, token);
  },
  clear() {
    sessionStorage.removeItem(TOKEN_KEY);
  },
};

let onSessionExpired: () => void = () => {};

/** Called once when the API rejects the stored token. */
export function setSessionExpiredHandler(handler: () => void) {
  onSessionExpired = handler;
}

interface ErrorBody {
  detail?: unknown;
  code?: unknown;
  errors?: { field?: string; message?: string }[];
}

async function toApiError(response: Response): Promise<ApiError> {
  const body = (await response.json().catch(() => ({}))) as ErrorBody;
  let message =
    typeof body.detail === 'string' ? body.detail : `Request failed (HTTP ${response.status})`;
  if (Array.isArray(body.errors) && body.errors.length > 0) {
    message = body.errors
      .map((e) => [e.field, e.message].filter(Boolean).join(': '))
      .join('; ');
  }
  const code = typeof body.code === 'string' ? body.code : 'http_error';
  return new ApiError(message, response.status, code);
}

async function request<T>(path: string, options: { method?: string; body?: unknown } = {}) {
  const { method = 'GET', body } = options;
  const token = session.token;
  const headers: Record<string, string> = {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (token) headers.Authorization = `Bearer ${token}`;

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError('Cannot reach the API. Is the backend running?', 0, 'network_error');
  }

  if (!response.ok) {
    // Only react if this is still the current session, so a late reply cannot end a newer one.
    if (response.status === 401 && token && session.token === token) {
      session.clear();
      onSessionExpired();
    }
    throw await toApiError(response);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export interface SignupInput {
  username: string;
  password: string;
  email?: string;
  organization_name?: string;
}

export const api = {
  async login(username: string, password: string, otpCode?: string): Promise<void> {
    session.clear();
    const { access_token } = await request<{ access_token: string }>('/auth/login', {
      method: 'POST',
      body: { username, password, ...(otpCode ? { otp_code: otpCode } : {}) },
    });
    session.set(access_token);
  },

  async signup(input: SignupInput): Promise<void> {
    await request('/auth/signup', { method: 'POST', body: input });
  },

  /** Revokes the token on the server. The local session ends even if that request fails. */
  async logout(): Promise<void> {
    try {
      await request('/auth/logout', { method: 'POST' });
    } finally {
      session.clear();
    }
  },

  getProfile: () => request<Profile>('/auth/me'),

  scoreTransaction: (payload: TransactionPayload) =>
    request<TransactionScoreResponse>('/transactions/score', { method: 'POST', body: payload }),

  getTransactions(skip: number, limit: number, action: ActionFilter) {
    const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
    if (action !== 'ALL') params.set('action', action);
    return request<TransactionPage>(`/transactions?${params}`);
  },

  getSummary: () => request<AnalyticsSummary>('/analytics/summary'),

  getAlerts: () => request<AlertItem[]>('/alerts'),

  updateAlertStatus: (id: number, status: AlertStatus) =>
    request<AlertItem>(`/alerts/${id}`, { method: 'PUT', body: { status } }),

  getModelInfo: () => request<ModelMetadata>('/model/info'),

  listApiKeys: () => request<ApiKeyItem[]>('/organizations/me/api-keys'),

  createApiKey: (key_name: string) =>
    request<ApiKeyCreated>('/organizations/me/api-keys', { method: 'POST', body: { key_name } }),

  revokeApiKey: (id: number) =>
    request<void>(`/organizations/me/api-keys/${id}`, { method: 'DELETE' }),
};
