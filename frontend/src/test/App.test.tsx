import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { session } from '../services/api';
import { CURRENCIES, MERCHANT_CATEGORIES } from '../types';
import { ADMIN, ALERT, fakeApi, MODEL, VIEWER } from './fakeApi';

async function openDashboard(overrides: Parameters<typeof fakeApi>[0] = {}) {
  session.set('token-1');
  const calls = fakeApi(overrides);
  render(<App />);
  await screen.findByText('Scored Transactions');
  await waitFor(() => expect(calls.some((c) => c.key === 'GET /model/info')).toBe(true));
  return { calls, user: userEvent.setup() };
}

describe('Signing in', () => {
  it('asks for a login before showing any data', () => {
    const calls = fakeApi();
    render(<App />);
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(calls).toHaveLength(0);
  });

  it('asks for a two-factor code only when the API wants one', async () => {
    const calls = fakeApi({
      'POST /auth/login': ({ body }) =>
        (body as { otp_code?: string }).otp_code === '123456'
          ? { body: { access_token: 'token-1' } }
          : { status: 401, body: { detail: 'Code needed', code: 'mfa_required' } },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('Username'), 'ada');
    await user.type(screen.getByLabelText('Password'), 'pw');
    expect(screen.queryByLabelText('Two-factor code')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    await user.type(await screen.findByLabelText('Two-factor code'), '123456');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByText('Acme')).toBeInTheDocument();
    expect(calls.filter((c) => c.key === 'POST /auth/login')).toHaveLength(2);
  });

  it('shows why a login failed', async () => {
    fakeApi({
      'POST /auth/login': { status: 401, body: { detail: 'Incorrect username or password' } },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('Username'), 'ada');
    await user.type(screen.getByLabelText('Password'), 'bad');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect username or password');
  });

  it('creates an account and signs in', async () => {
    const calls = fakeApi();
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: /create an account/i }));
    await user.type(screen.getByLabelText('Username'), 'ada');
    await user.type(screen.getByLabelText('Password'), 'Passw0rd1');
    await user.click(screen.getByRole('button', { name: 'Create account' }));
    await screen.findByText('Acme');
    expect(calls.slice(0, 3).map((c) => c.key)).toEqual([
      'POST /auth/signup',
      'POST /auth/login',
      'GET /auth/me',
    ]);
  });

  it('signs out on the server and here', async () => {
    const { calls, user } = await openDashboard();
    await user.click(screen.getByRole('button', { name: 'Sign out' }));
    expect(await screen.findByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(calls.at(-1)?.key).toBe('POST /auth/logout');
    expect(session.token).toBeNull();
  });

  it('returns to the login when the session expires', async () => {
    session.set('old');
    fakeApi({ 'GET /auth/me': { status: 401, body: { detail: 'Expired' } } });
    render(<App />);
    expect(await screen.findByRole('status')).toHaveTextContent('session has ended');
  });
});

describe('Dashboard', () => {
  it('shows totals over all transactions, not over the visible page', async () => {
    await openDashboard();
    const total = screen.getByRole('region', { name: 'Total Scored' });
    expect(await within(total).findByText('120')).toBeInTheDocument();
    const declined = screen.getByRole('region', { name: /declined/i });
    expect(declined).toHaveTextContent('12(10.0%)');
    expect(declined).toHaveTextContent('Score of 0.65 or more');
    expect(screen.getByText('4 open')).toBeInTheDocument();
  });

  it('keeps the totals when the table is filtered', async () => {
    const { calls, user } = await openDashboard();
    await user.click(screen.getByRole('button', { name: 'DECLINE' }));
    await waitFor(() => expect(calls.some((c) => c.url.includes('action=DECLINE'))).toBe(true));
    expect(screen.getByRole('region', { name: 'Total Scored' })).toHaveTextContent('120');
  });

  it('requests the next page', async () => {
    const { calls, user } = await openDashboard();
    await screen.findByText('tx_yen');
    await user.click(screen.getByRole('button', { name: 'Next page' }));
    await waitFor(() => expect(calls.some((c) => c.url.includes('skip=25'))).toBe(true));
  });

  it('shows amounts in their own currency', async () => {
    const { user } = await openDashboard();
    expect(await screen.findByText('¥5,000')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Inspect tx_yen' }));
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('¥5,000');
    expect(dialog).toHaveTextContent('NORMAL');
    expect(dialog).not.toHaveTextContent('$');
  });

  it('reports a failing part and still shows the others', async () => {
    await openDashboard({
      'GET /alerts': { status: 500, body: { detail: 'Alerts are broken' } },
    });
    expect(await screen.findByRole('alert')).toHaveTextContent('Alerts are broken');
    expect(screen.getByText('tx_yen')).toBeInTheDocument();
  });

  it('hides actions a viewer may not perform', async () => {
    await openDashboard({ 'GET /auth/me': { body: VIEWER } });
    await screen.findByText(ALERT.transaction_reference!);
    expect(screen.queryByText('Transaction Simulator')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'API keys' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Confirm Fraud' })).not.toBeInTheDocument();
  });
});

describe('Model information', () => {
  it('shows the metrics the API reports', async () => {
    const { user } = await openDashboard();
    expect(await screen.findByText('Model Online (v9.9.9)')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Model info' }));
    const dialog = screen.getByRole('dialog');
    for (const text of ['0.811', '0.422', '0.333', 'test model', 'Synthetic test']) {
      expect(dialog).toHaveTextContent(text);
    }
  });

  it('shows no numbers when there is no model', async () => {
    const { user } = await openDashboard({
      'GET /model/info': {
        body: {
          ...MODEL,
          is_operational: false,
          evaluation_metrics: null,
          unavailable_reason: 'Model artifact not found',
        },
      },
    });
    expect(await screen.findByText('Rules only (no model)')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Model info' }));
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('Model artifact not found');
    expect(within(dialog).getAllByText('—').length).toBeGreaterThanOrEqual(3);
    expect(dialog).not.toHaveTextContent('NaN');
  });
});

describe('Simulator', () => {
  const decision = {
    transaction_reference: 'sim_x',
    risk_score: 0.42,
    risk_level: 'MEDIUM',
    recommended_action: 'REVIEW',
    reason_codes: ['SOME_REASON'],
    triggered_rules: [],
    model_version: '9.9.9',
    scoring_mode: 'hybrid',
    is_synthetic_evaluation: true,
  };

  it('sends every field of a custom transaction and refreshes the dashboard', async () => {
    const { calls, user } = await openDashboard({ 'POST /transactions/score': { body: decision } });
    await user.click(screen.getByRole('button', { name: 'Custom Builder' }));
    const options = (label: string) =>
      [...(screen.getByLabelText(label) as HTMLSelectElement).options].map((o) => o.value);
    expect(options('Category')).toEqual([...MERCHANT_CATEGORIES]);
    expect(options('Currency')).toEqual([...CURRENCIES]);

    await user.selectOptions(screen.getByLabelText('Currency'), 'JPY');
    await user.selectOptions(screen.getByLabelText('Category'), 'digital_goods');
    await user.clear(screen.getByLabelText('Country code'));
    await user.type(screen.getByLabelText('Country code'), 'jp');
    const before = calls.filter((c) => c.key === 'GET /analytics/summary').length;
    await user.click(screen.getByRole('button', { name: /score custom/i }));

    const result = await screen.findByRole('region', { name: 'Latest decision' });
    expect(result).toHaveTextContent('REVIEW (MEDIUM RISK)');
    expect(result).toHaveTextContent('42.0%');
    expect(calls.find((c) => c.key === 'POST /transactions/score')?.body).toEqual({
      transaction_reference: expect.stringMatching(/^sim_\d+_\d+$/),
      amount: 125,
      currency: 'JPY',
      merchant_category: 'digital_goods',
      transaction_hour: 14,
      country: 'JP',
      customer_age_days: 120,
      transactions_last_hour: 1,
      average_transaction_amount: 80,
      failed_transactions_last_day: 0,
      device_trust_score: 0.88,
    });
    await waitFor(() =>
      expect(calls.filter((c) => c.key === 'GET /analytics/summary').length).toBe(before + 1),
    );
  });

  it('shows a scoring error', async () => {
    const { user } = await openDashboard({
      'POST /transactions/score': { status: 422, body: { detail: 'Too large' } },
    });
    await user.click(screen.getByRole('button', { name: /normal purchase/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Too large');
  });
});

describe('Alerts and API keys', () => {
  it('updates an alert and reports failures', async () => {
    let fail = true;
    const { calls, user } = await openDashboard({
      'PUT /alerts/3': () =>
        fail ? { status: 500, body: { detail: 'Update failed' } } : { body: ALERT },
    });
    await user.click(await screen.findByRole('button', { name: 'Investigate' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Update failed');
    fail = false;
    await user.click(screen.getByRole('button', { name: 'Confirm Fraud' }));
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument());
    expect(calls.filter((c) => c.key === 'PUT /alerts/3').at(-1)?.body).toEqual({
      status: 'resolved',
    });
  });

  it('creates, shows once and revokes a key, with a complete example', async () => {
    const key = {
      id: 5,
      key_name: 'Gateway',
      key_prefix: 'ccrd_live_ab',
      is_active: true,
      created_at: '2026-01-01T00:00:00',
      last_used_at: null,
    };
    let keys = [key];
    const { calls, user } = await openDashboard({
      'GET /auth/me': { body: ADMIN },
      'GET /organizations/me/api-keys': () => ({ body: keys }),
      'POST /organizations/me/api-keys': { status: 201, body: { ...key, raw_key: 'raw-secret' } },
      'DELETE /organizations/me/api-keys/5': () => {
        keys = [{ ...key, is_active: false }];
        return { status: 204 };
      },
    });
    await user.click(screen.getByRole('button', { name: 'API keys' }));
    await user.type(await screen.findByLabelText('Key name'), 'Gateway');
    await user.click(screen.getByRole('button', { name: 'Generate' }));
    expect(await screen.findByText('raw-secret')).toBeInTheDocument();

    const example = screen.getByTestId('curl-example').textContent ?? '';
    const body = JSON.parse(example.slice(example.indexOf("'") + 1, example.lastIndexOf("'")));
    expect(Object.keys(body)).toHaveLength(11);
    expect(example).not.toContain('raw-secret');

    vi.spyOn(window, 'confirm').mockReturnValue(true);
    await user.click(screen.getByRole('button', { name: 'Revoke Gateway' }));
    expect(await screen.findByText('No active API keys.')).toBeInTheDocument();
    expect(calls.some((c) => c.key === 'DELETE /organizations/me/api-keys/5')).toBe(true);
  });
});
