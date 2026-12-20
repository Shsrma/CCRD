import type { TransactionDetail } from '../types';
import { formatCategory, formatMoney, formatPercent, parseList } from '../lib/format';
import { Modal } from './Modal';

interface TransactionInspectorProps {
  transaction: TransactionDetail;
  onClose: () => void;
}

export function TransactionInspector({ transaction: tx, onClose }: TransactionInspectorProps) {
  const headline = [
    ['Amount', formatMoney(tx.amount, tx.currency)],
    ['Merchant category', formatCategory(tx.merchant_category)],
    ['Risk score', formatPercent(tx.risk_score)],
    ['Decision', tx.recommended_action ?? 'Not scored'],
  ];
  const details = [
    ['Scored at', new Date(`${tx.created_at.replace(/Z$/, '')}Z`).toLocaleString()],
    ['Country', tx.country],
    ['Transaction hour', tx.transaction_hour],
    [
      'Average amount',
      tx.average_transaction_amount === null
        ? null
        : formatMoney(tx.average_transaction_amount, tx.currency),
    ],
    ['Account age (days)', tx.customer_age_days],
    ['Transactions in the last hour', tx.transactions_last_hour],
    ['Failed attempts (24h)', tx.failed_transactions_last_day],
    ['Device trust score', tx.device_trust_score],
    ['Model version', tx.model_version],
  ];
  const lists = [
    ['Triggered rules', parseList(tx.triggered_rules)],
    ['Reason codes', parseList(tx.reason_codes)],
  ] as const;

  return (
    <Modal title={tx.transaction_reference ?? `Transaction #${tx.id}`} onClose={onClose}>
      <dl className="grid grid-cols-2 gap-2">
        {headline.map(([label, value]) => (
          <div key={label} className="p-2 bg-slate-950 rounded">
            <dt className="text-slate-400 text-[10px] uppercase">{label}</dt>
            <dd className="text-white text-sm font-bold capitalize">{value}</dd>
          </div>
        ))}
      </dl>
      <dl className="p-3 bg-slate-950 rounded border border-slate-800 space-y-1 text-[11px]">
        {details.map(([label, value]) => (
          <div key={label} className="flex justify-between gap-4">
            <dt className="text-slate-400">{label}</dt>
            <dd className="text-white">{value ?? '—'}</dd>
          </div>
        ))}
      </dl>
      {lists.map(([label, items]) => (
        <div key={label}>
          <h4 className="text-slate-400 mb-1">{label}</h4>
          {items.length === 0 ? (
            <span className="text-slate-500">None</span>
          ) : (
            <ul className="flex flex-wrap gap-1.5">
              {items.map((item) => (
                <li
                  key={item}
                  className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono text-[11px]"
                >
                  {item}
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
    </Modal>
  );
}
