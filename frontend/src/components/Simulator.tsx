import { useState, type FormEvent } from 'react';
import { AlertOctagon, AlertTriangle, ArrowRight, CheckCircle2, Sliders, Zap } from 'lucide-react';
import {
  CURRENCIES,
  MERCHANT_CATEGORIES,
  type TransactionPayload,
  type TransactionScoreResponse,
} from '../types';
import { api, errorMessage } from '../services/api';
import { formatCategory, formatPercent } from '../lib/format';
import { ErrorNotice } from './ErrorNotice';

interface SimulatorProps {
  onTransactionScored: (latencyMs: number) => void;
}

type Fields = Omit<TransactionPayload, 'transaction_reference'>;

const PRESETS: {
  name: string;
  summary: string;
  tone: 'emerald' | 'amber' | 'rose';
  fields: Fields;
}[] = [
  {
    name: 'Normal Purchase',
    summary: '$42.50 grocery • trusted device (0.96)',
    tone: 'emerald',
    fields: {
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
    },
  },
  {
    name: 'Velocity Attack',
    summary: '8 tx/hour • 3 AM • untrusted device',
    tone: 'rose',
    fields: {
      amount: 15,
      currency: 'USD',
      merchant_category: 'digital_goods',
      transaction_hour: 3,
      country: 'US',
      customer_age_days: 12,
      transactions_last_hour: 8,
      average_transaction_amount: 25,
      failed_transactions_last_day: 4,
      device_trust_score: 0.12,
    },
  },
  {
    name: 'Account Takeover',
    summary: '$3,800, 63x the average • 2 AM',
    tone: 'rose',
    fields: {
      amount: 3800,
      currency: 'USD',
      merchant_category: 'electronics',
      transaction_hour: 2,
      country: 'MX',
      customer_age_days: 340,
      transactions_last_hour: 2,
      average_transaction_amount: 60,
      failed_transactions_last_day: 2,
      device_trust_score: 0.08,
    },
  },
  {
    name: 'New Account Risk',
    summary: '4-day-old account • $850 crypto',
    tone: 'amber',
    fields: {
      amount: 850,
      currency: 'USD',
      merchant_category: 'crypto',
      transaction_hour: 20,
      country: 'US',
      customer_age_days: 4,
      transactions_last_hour: 1,
      average_transaction_amount: 120,
      failed_transactions_last_day: 1,
      device_trust_score: 0.35,
    },
  },
];

// Written out in full, because Tailwind only finds complete class names.
const TONES = {
  emerald: {
    border: 'border-emerald-500/30 hover:border-emerald-500/60',
    text: 'text-emerald-400',
    Icon: CheckCircle2,
  },
  amber: {
    border: 'border-amber-500/30 hover:border-amber-500/60',
    text: 'text-amber-400',
    Icon: AlertTriangle,
  },
  rose: {
    border: 'border-rose-500/30 hover:border-rose-500/60',
    text: 'text-rose-400',
    Icon: AlertOctagon,
  },
};

const ACTION_STYLES = {
  APPROVE: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
  REVIEW: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
  DECLINE: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
};

const NUMBER_FIELDS = [
  { name: 'amount', label: 'Amount', min: 0.01, step: 'any' },
  { name: 'average_transaction_amount', label: '30-day average amount', min: 0, step: 'any' },
  { name: 'transaction_hour', label: 'Local hour (0-23)', min: 0, max: 23, step: 1 },
  { name: 'customer_age_days', label: 'Account age (days)', min: 0, max: 36500, step: 1 },
  { name: 'transactions_last_hour', label: 'Transactions last hour', min: 0, max: 1000, step: 1 },
  { name: 'failed_transactions_last_day', label: 'Failed last 24h', min: 0, max: 500, step: 1 },
  { name: 'device_trust_score', label: 'Device trust (0-1)', min: 0, max: 1, step: 'any' },
] as const;

const INPUT = 'w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-white';

/** Kept as text while typing, so that an empty field stays empty instead of turning into 0. */
type FormState = Record<keyof Fields, string>;

const INITIAL_FORM: FormState = {
  amount: '125',
  currency: 'USD',
  merchant_category: 'retail',
  transaction_hour: '14',
  country: 'US',
  customer_age_days: '120',
  transactions_last_hour: '1',
  average_transaction_amount: '80',
  failed_transactions_last_day: '0',
  device_trust_score: '0.88',
};

function toFields(form: FormState): Fields {
  return {
    amount: Number(form.amount),
    currency: form.currency as Fields['currency'],
    merchant_category: form.merchant_category as Fields['merchant_category'],
    transaction_hour: Number(form.transaction_hour),
    country: form.country.toUpperCase(),
    customer_age_days: Number(form.customer_age_days),
    transactions_last_hour: Number(form.transactions_last_hour),
    average_transaction_amount: Number(form.average_transaction_amount),
    failed_transactions_last_day: Number(form.failed_transactions_last_day),
    device_trust_score: Number(form.device_trust_score),
  };
}

/** Score under a new random reference and measure the round trip. */
async function timedScore(fields: Fields) {
  const start = performance.now();
  const result = await api.scoreTransaction({
    ...fields,
    transaction_reference: `sim_${crypto.getRandomValues(new Uint32Array(2)).join('_')}`,
  });
  return { result, ms: Math.round(performance.now() - start) };
}

export function Simulator({ onTransactionScored }: SimulatorProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<{ result: TransactionScoreResponse; ms: number } | null>(
    null,
  );
  const [customMode, setCustomMode] = useState(false);
  const [form, setForm] = useState<FormState>(INITIAL_FORM);

  const update = (name: keyof Fields, value: string) =>
    setForm((current) => ({ ...current, [name]: value }));

  const score = async (fields: Fields) => {
    setLoading(true);
    setError(null);
    try {
      const scored = await timedScore(fields);
      setLatest(scored);
      onTransactionScored(scored.ms);
    } catch (err) {
      setLatest(null);
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void score(toFields(form));
  };

  return (
    <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-5 shadow-lg">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-slate-800 gap-2">
        <div>
          <div className="flex items-center space-x-2">
            <Zap className="h-5 w-5 text-amber-400" />
            <h2 className="text-base font-semibold text-white tracking-tight">
              Transaction Simulator
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Send a synthetic transaction to the scoring API. Each one is stored in your organization.
          </p>
        </div>

        <button
          type="button"
          aria-expanded={customMode}
          onClick={() => setCustomMode(!customMode)}
          className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
            customMode
              ? 'bg-blue-600 text-white border-blue-500'
              : 'bg-slate-800 hover:bg-slate-700 text-slate-300 border-slate-700'
          }`}
        >
          <Sliders className="h-3.5 w-3.5" />
          <span>{customMode ? 'Hide Custom Builder' : 'Custom Builder'}</span>
        </button>
      </div>

      <div className="mt-4 grid grid-cols-2 lg:grid-cols-4 gap-2.5">
        {PRESETS.map(({ name, summary, tone, fields }) => {
          const { border, text, Icon } = TONES[tone];
          return (
            <button
              key={name}
              type="button"
              disabled={loading}
              onClick={() => void score(fields)}
              className={`flex flex-col items-start p-3 rounded-lg bg-slate-950/70 hover:bg-slate-800/80 disabled:opacity-50 border ${border} transition-all text-left`}
            >
              <span className={`flex items-center space-x-1.5 text-xs font-semibold ${text}`}>
                <Icon className="h-3.5 w-3.5" />
                <span>{name}</span>
              </span>
              <span className="text-[11px] text-slate-400 mt-1">{summary}</span>
            </button>
          );
        })}
      </div>

      {customMode && (
        <form
          onSubmit={submit}
          className="mt-4 p-4 rounded-lg bg-slate-950/80 border border-slate-800 text-xs space-y-3"
        >
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <label className="text-slate-400 space-y-1">
              <span className="block">Currency</span>
              <select
                className={INPUT}
                value={form.currency}
                onChange={(e) => update('currency', e.target.value)}
              >
                {CURRENCIES.map((code) => (
                  <option key={code}>{code}</option>
                ))}
              </select>
            </label>
            <label className="text-slate-400 space-y-1">
              <span className="block">Category</span>
              <select
                className={`${INPUT} capitalize`}
                value={form.merchant_category}
                onChange={(e) => update('merchant_category', e.target.value)}
              >
                {MERCHANT_CATEGORIES.map((category) => (
                  <option key={category} value={category}>
                    {formatCategory(category)}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-slate-400 space-y-1">
              <span className="block">Country code</span>
              <input
                className={`${INPUT} uppercase`}
                value={form.country}
                onChange={(e) => update('country', e.target.value)}
                pattern="[A-Za-z]{2}"
                title="Two letters, such as US"
                required
              />
            </label>
            {NUMBER_FIELDS.map(({ name, label, ...limits }) => (
              <label key={name} className="text-slate-400 space-y-1">
                <span className="block">{label}</span>
                <input
                  type="number"
                  className={INPUT}
                  value={form[name]}
                  onChange={(e) => update(name, e.target.value)}
                  required
                  {...limits}
                />
              </label>
            ))}
          </div>
          <div className="flex justify-end pt-2">
            <button
              type="submit"
              disabled={loading}
              className="px-4 py-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white rounded-lg font-medium flex items-center space-x-1.5"
            >
              <span>Score Custom Transaction</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </form>
      )}

      {error && (
        <div className="mt-4">
          <ErrorNotice message={error} />
        </div>
      )}

      {latest && (
        <section
          aria-label="Latest decision"
          className="mt-4 p-4 rounded-xl bg-slate-950 border border-slate-800"
        >
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
            <div>
              <span className="text-[11px] font-mono text-slate-400">
                {latest.result.transaction_reference}
              </span>
              <div className="mt-1">
                <span
                  className={`text-xs px-2.5 py-0.5 rounded-full font-bold uppercase tracking-wider border ${ACTION_STYLES[latest.result.recommended_action]}`}
                >
                  {latest.result.recommended_action} ({latest.result.risk_level} RISK)
                </span>
                {latest.result.scoring_mode === 'rules_only' && (
                  <span className="ml-2 text-xs text-amber-300">scored by rules only</span>
                )}
              </div>
            </div>
            <div className="flex items-center space-x-4 text-right">
              <div>
                <div className="text-[11px] text-slate-400">RISK SCORE</div>
                <div className="text-xl font-bold font-mono text-white">
                  {formatPercent(latest.result.risk_score)}
                </div>
              </div>
              <div className="pl-3 border-l border-slate-800">
                <div className="text-[11px] text-slate-400">ROUND TRIP</div>
                <div className="text-sm font-bold text-emerald-400 font-mono">{latest.ms} ms</div>
              </div>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            <div>
              <span className="text-slate-400 font-medium block mb-1">Triggered rules</span>
              <div className="flex flex-wrap gap-1.5">
                {latest.result.triggered_rules.length === 0 && (
                  <span className="text-slate-400 italic">None</span>
                )}
                {latest.result.triggered_rules.map((rule) => (
                  <span
                    key={rule}
                    className="px-2 py-0.5 rounded bg-rose-500/10 text-rose-400 border border-rose-500/20 font-mono text-[11px]"
                  >
                    {rule}
                  </span>
                ))}
              </div>
            </div>
            <div>
              <span className="text-slate-400 font-medium block mb-1">Reason codes</span>
              <div className="flex flex-wrap gap-1.5">
                {latest.result.reason_codes.map((code) => (
                  <span
                    key={code}
                    className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono text-[11px]"
                  >
                    {code}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
