import { useState, type FormEvent } from 'react';
import { ShieldAlert } from 'lucide-react';
import { api, ApiError, errorMessage } from '../services/api';
import { ErrorNotice } from './ErrorNotice';

interface AuthScreenProps {
  notice: string | null;
  onAuthenticated: () => void;
}

const INPUT =
  'w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500';

export function AuthScreen({ notice, onAuthenticated }: AuthScreenProps) {
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [organization, setOrganization] = useState('');
  const [otpCode, setOtpCode] = useState('');
  const [needsOtp, setNeedsOtp] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isSignup = mode === 'signup';

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (isSignup) {
        await api.signup({
          username,
          password,
          organization_name: organization.trim() || undefined,
        });
        setMode('login'); // if the login below fails, retrying must not sign up again
      }
      await api.login(username, password, otpCode || undefined);
      onAuthenticated();
    } catch (err) {
      if (err instanceof ApiError && err.code === 'mfa_required') {
        setNeedsOtp(true);
      } else {
        setError(errorMessage(err));
      }
      setBusy(false);
    }
  };

  const switchMode = () => {
    setMode(isSignup ? 'login' : 'signup');
    setNeedsOtp(false);
    setOtpCode('');
    setError(null);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-4">
      <div className="w-full max-w-sm bg-slate-900/90 border border-slate-800 rounded-2xl p-6 shadow-2xl space-y-5">
        <div className="flex items-center space-x-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center">
            <ShieldAlert className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="font-bold text-lg text-white">CCRD</h1>
            <p className="text-xs text-slate-400">Fraud scoring demonstration on synthetic data</p>
          </div>
        </div>

        {notice && !error && (
          <p role="status" className="text-xs text-amber-300">
            {notice}
          </p>
        )}
        <ErrorNotice message={error} />

        <form onSubmit={submit} className="space-y-3">
          <label className="block text-xs text-slate-400 space-y-1">
            <span>Username</span>
            <input
              className={INPUT}
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              required
            />
          </label>
          <label className="block text-xs text-slate-400 space-y-1">
            <span>Password</span>
            <input
              className={INPUT}
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={isSignup ? 'new-password' : 'current-password'}
              required
            />
          </label>
          {isSignup && (
            <>
              <p className="text-[11px] text-slate-500">
                At least 8 characters, with an uppercase letter and a digit.
              </p>
              <label className="block text-xs text-slate-400 space-y-1">
                <span>Organization name (optional)</span>
                <input
                  className={INPUT}
                  value={organization}
                  onChange={(e) => setOrganization(e.target.value)}
                  autoComplete="organization"
                />
              </label>
            </>
          )}
          {needsOtp && !isSignup && (
            <label className="block text-xs text-slate-400 space-y-1">
              <span>Two-factor code</span>
              <input
                className={INPUT}
                value={otpCode}
                onChange={(e) => setOtpCode(e.target.value.trim())}
                inputMode="numeric"
                pattern="[0-9]{6}"
                title="The 6-digit code from your authenticator app"
                autoComplete="one-time-code"
                autoFocus
                required
              />
            </label>
          )}
          <button
            type="submit"
            disabled={busy}
            className="w-full py-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-sm rounded-lg font-semibold"
          >
            {busy ? 'Please wait…' : isSignup ? 'Create account' : 'Sign in'}
          </button>
        </form>

        <button
          type="button"
          onClick={switchMode}
          className="w-full text-xs text-slate-400 hover:text-white"
        >
          {isSignup ? 'I already have an account' : 'Create an account and a new organization'}
        </button>
      </div>
    </div>
  );
}
