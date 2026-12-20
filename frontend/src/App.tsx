import { useCallback, useEffect, useState } from 'react';
import { AuthScreen } from './components/AuthScreen';
import { Dashboard } from './components/Dashboard';
import { ErrorNotice } from './components/ErrorNotice';
import { api, errorMessage, session, setSessionExpiredHandler } from './services/api';
import type { Profile } from './types';

type State =
  | { view: 'loading' }
  | { view: 'signed-out'; notice: string | null }
  | { view: 'failed'; message: string }
  | { view: 'signed-in'; profile: Profile };

const SIGNED_OUT: State = { view: 'signed-out', notice: null };

export function App() {
  const [state, setState] = useState<State>(() =>
    session.token ? { view: 'loading' } : SIGNED_OUT,
  );

  const loadProfile = useCallback(async () => {
    try {
      const profile = await api.getProfile();
      setState({ view: 'signed-in', profile });
    } catch (err) {
      // A 401 has already cleared the token and shown the sign-in screen.
      if (session.token) setState({ view: 'failed', message: errorMessage(err) });
    }
  }, []);

  useEffect(() => {
    setSessionExpiredHandler(() =>
      setState({ view: 'signed-out', notice: 'Your session has ended. Please sign in again.' }),
    );
    if (session.token) void loadProfile();
    return () => setSessionExpiredHandler(() => {});
  }, [loadProfile]);

  const logout = async () => {
    let next = SIGNED_OUT;
    try {
      await api.logout();
    } catch {
      next = {
        view: 'signed-out',
        notice: 'Signed out here, but the server could not be told to revoke the session.',
      };
    }
    setState(next);
  };

  switch (state.view) {
    case 'signed-in':
      return <Dashboard profile={state.profile} onLogout={() => void logout()} />;
    case 'signed-out':
      return <AuthScreen notice={state.notice} onAuthenticated={() => void loadProfile()} />;
    default:
      return (
        <div className="min-h-screen flex items-center justify-center p-4 text-sm text-slate-400">
          {state.view === 'loading' ? (
            'Loading…'
          ) : (
            <ErrorNotice message={state.message} onRetry={() => void loadProfile()} />
          )}
        </div>
      );
  }
}
