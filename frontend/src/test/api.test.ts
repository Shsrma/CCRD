import { describe, expect, it, vi } from 'vitest';
import { api, ApiError, session, setSessionExpiredHandler } from '../services/api';
import { fakeApi } from './fakeApi';

describe('API client', () => {
  it('sends the stored token', async () => {
    const calls = fakeApi();
    await api.login('ada', 'pw');
    await api.getAlerts();
    expect(calls[0].headers.has('Authorization')).toBe(false);
    expect(calls[1].headers.get('Authorization')).toBe('Bearer token-1');
  });

  it('reports errors instead of returning made-up data', async () => {
    fakeApi({
      'GET /alerts': { status: 403, body: { detail: 'Not allowed', code: 'forbidden' } },
      'GET /model/info': new TypeError('connection refused'),
    });
    await expect(api.getAlerts()).rejects.toMatchObject({ status: 403, message: 'Not allowed' });
    await expect(api.getModelInfo()).rejects.toMatchObject({ status: 0, code: 'network_error' });
  });

  it('names the invalid fields', async () => {
    fakeApi({
      'POST /auth/signup': {
        status: 422,
        body: {
          detail: 'Validation failed',
          code: 'validation_error',
          errors: [{ field: 'password', message: 'too short' }],
        },
      },
    });
    await expect(api.signup({ username: 'a', password: 'b' })).rejects.toThrow(
      'password: too short',
    );
  });

  it('ends the session when the token is rejected, but not on a failed login', async () => {
    const expired = vi.fn();
    setSessionExpiredHandler(expired);
    const unauthorized = { status: 401, body: { detail: 'No', code: 'invalid' } };
    fakeApi({ 'GET /alerts': unauthorized, 'POST /auth/login': unauthorized });

    await expect(api.login('ada', 'wrong')).rejects.toBeInstanceOf(ApiError);
    expect(expired).not.toHaveBeenCalled();

    session.set('old');
    await expect(api.getAlerts()).rejects.toBeInstanceOf(ApiError);
    expect(expired).toHaveBeenCalledOnce();
    expect(session.token).toBeNull();
  });
});
