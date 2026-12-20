import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Check, Copy, Key, Plus, Terminal, Trash2 } from 'lucide-react';
import type { ApiKeyItem } from '../types';
import { api, errorMessage } from '../services/api';
import { ErrorNotice } from './ErrorNotice';
import { Modal } from './Modal';

interface ApiKeyModalProps {
  onClose: () => void;
}

const EXAMPLE_BODY = {
  transaction_reference: 'order_000123',
  amount: 42.5,
  currency: 'USD',
  merchant_category: 'grocery',
  transaction_hour: 15,
  country: 'US',
  customer_age_days: 180,
  transactions_last_hour: 0,
  average_transaction_amount: 40,
  failed_transactions_last_day: 0,
  device_trust_score: 0.96,
};

export function ApiKeyModal({ onClose }: ApiKeyModalProps) {
  const [keys, setKeys] = useState<ApiKeyItem[] | null>(null);
  const [newKeyName, setNewKeyName] = useState('');
  const [freshRawKey, setFreshRawKey] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadKeys = useCallback(async () => {
    try {
      setKeys(await api.listApiKeys());
    } catch (err) {
      setError(errorMessage(err));
    }
  }, []);

  useEffect(() => {
    void loadKeys();
  }, [loadKeys]);

  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
    await loadKeys();
  };

  const handleCreate = (event: FormEvent) => {
    event.preventDefault();
    void run(async () => {
      const created = await api.createApiKey(newKeyName.trim());
      setFreshRawKey(created.raw_key);
      setCopied(false);
      setNewKeyName('');
    });
  };

  const handleRevoke = (key: ApiKeyItem) => {
    if (window.confirm(`Revoke "${key.key_name}"? Systems that use it will stop working.`)) {
      void run(() => api.revokeApiKey(key.id));
    }
  };

  const handleCopy = async () => {
    if (!freshRawKey) return;
    try {
      await navigator.clipboard.writeText(freshRawKey);
      setCopied(true);
    } catch {
      setError('Could not copy automatically. Select the key and copy it.');
    }
  };

  const activeKeys = keys?.filter((key) => key.is_active) ?? [];
  const curl = `curl -X POST ${window.location.origin}/api/v1/transactions/score \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: $CCRD_API_KEY" \\
  -d '${JSON.stringify(EXAMPLE_BODY, null, 2)}'`;

  return (
    <Modal title="API Keys" icon={<Key className="h-5 w-5 text-amber-400" />} onClose={onClose}>
      <p className="text-slate-400">
        Send a key in the <code className="text-amber-300 font-mono">X-API-Key</code> header to
        score transactions from your backend. Keys can score and read transactions, nothing else.
      </p>

      <ErrorNotice message={error} />

      {freshRawKey && (
        <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-300 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-white">New API key</span>
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="flex items-center space-x-1 px-2 py-0.5 rounded bg-amber-500 text-slate-950 font-bold hover:bg-amber-400"
            >
              {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
          <p className="font-mono bg-slate-950 p-2 rounded break-all select-all text-white border border-slate-800">
            {freshRawKey}
          </p>
          <span className="text-[11px] block">Store it now. It will not be shown again.</span>
        </div>
      )}

      <form onSubmit={handleCreate} className="flex space-x-2">
        <input
          aria-label="Key name"
          placeholder="Key name (e.g. Payment gateway)"
          value={newKeyName}
          onChange={(e) => setNewKeyName(e.target.value)}
          maxLength={100}
          className="flex-1 bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-white placeholder-slate-500 focus:outline-none focus:border-blue-500"
        />
        <button
          type="submit"
          disabled={busy || !newKeyName.trim()}
          className="px-3 py-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white rounded-lg font-semibold flex items-center space-x-1"
        >
          <Plus className="h-4 w-4" />
          <span>Generate</span>
        </button>
      </form>

      <div className="space-y-2">
        <span className="text-slate-400 font-semibold block uppercase text-[10px] tracking-wider">
          Active Keys ({keys ? activeKeys.length : '—'})
        </span>
        {keys && activeKeys.length === 0 && (
          <div className="p-4 rounded-lg bg-slate-950/60 border border-slate-800 text-center text-slate-400">
            No active API keys.
          </div>
        )}
        {activeKeys.map((key) => (
          <div
            key={key.id}
            className="p-3 rounded-lg bg-slate-950/80 border border-slate-800 flex items-center justify-between"
          >
            <div>
              <span className="font-medium text-white block">{key.key_name}</span>
              <span className="font-mono text-slate-400 text-[11px]">{key.key_prefix}…</span>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleRevoke(key)}
              aria-label={`Revoke ${key.key_name}`}
              className="p-1.5 text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 rounded transition-colors"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        ))}
      </div>

      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800/80 space-y-1">
        <div className="flex items-center space-x-1 text-slate-400 text-[11px]">
          <Terminal className="h-3 w-3" />
          <span>Example request (bash). Use a new reference for every transaction.</span>
        </div>
        <pre
          data-testid="curl-example"
          className="text-[10px] font-mono text-slate-300 overflow-x-auto p-1.5 bg-slate-900 rounded"
        >
          {curl}
        </pre>
      </div>
    </Modal>
  );
}
