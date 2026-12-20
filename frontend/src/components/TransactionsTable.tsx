import { AlertTriangle, ChevronLeft, ChevronRight, ShieldCheck, ShieldX } from 'lucide-react';
import type { ActionFilter, RecommendedAction, TransactionDetail, TransactionPage } from '../types';
import { formatCategory, formatMoney, formatPercent, parseList } from '../lib/format';

interface TransactionsTableProps {
  page: TransactionPage | null;
  onSelectTransaction: (tx: TransactionDetail) => void;
  filterAction: ActionFilter;
  onFilterChange: (action: ActionFilter) => void;
  onPageChange: (skip: number) => void;
}

const FILTERS: ActionFilter[] = ['ALL', 'APPROVE', 'REVIEW', 'DECLINE'];

const BAR_COLORS = { LOW: 'bg-emerald-500', MEDIUM: 'bg-amber-400', HIGH: 'bg-rose-500' };

const BADGES = {
  APPROVE: {
    Icon: ShieldCheck,
    style: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
  },
  REVIEW: { Icon: AlertTriangle, style: 'bg-amber-500/10 text-amber-400 border-amber-500/20' },
  DECLINE: { Icon: ShieldX, style: 'bg-rose-500/10 text-rose-400 border-rose-500/20' },
};

function ActionBadge({ action }: { action: RecommendedAction | null }) {
  if (!action) return <span className="text-slate-400">Not scored</span>;
  const { Icon, style } = BADGES[action];
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold border ${style}`}
    >
      <Icon className="h-3 w-3 mr-1" />
      {action}
    </span>
  );
}

export function TransactionsTable({
  page,
  onSelectTransaction,
  filterAction,
  onFilterChange,
  onPageChange,
}: TransactionsTableProps) {
  const transactions = page?.transactions ?? [];
  const { total = 0, skip = 0, limit = 1 } = page ?? {};

  return (
    <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl overflow-hidden shadow-lg">
      <div className="p-4 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-white tracking-tight">Scored Transactions</h3>
          <p className="text-xs text-slate-400">Your organization&apos;s records, newest first.</p>
        </div>

        <div className="flex items-center space-x-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs">
          {FILTERS.map((action) => (
            <button
              key={action}
              type="button"
              aria-pressed={filterAction === action}
              onClick={() => onFilterChange(action)}
              className={`px-2.5 py-1 rounded font-medium transition-colors ${
                filterAction === action
                  ? 'bg-slate-800 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {action}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs text-slate-300">
          <thead className="bg-slate-950/60 text-slate-400 uppercase tracking-wider font-semibold border-b border-slate-800">
            <tr>
              <th className="py-3 px-3">Reference</th>
              <th className="py-3 px-3">Amount</th>
              <th className="py-3 px-3">Category</th>
              <th className="py-3 px-3">Risk Score</th>
              <th className="py-3 px-3">Decision</th>
              <th className="py-3 px-3">Rules</th>
              <th className="py-3 px-3 text-right">Inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {transactions.length === 0 && (
              <tr>
                <td colSpan={7} className="py-8 text-center text-slate-400">
                  {page ? 'No matching transactions.' : 'No data loaded.'}
                </td>
              </tr>
            )}
            {transactions.map((tx) => {
              const rules = parseList(tx.triggered_rules);
              const name = tx.transaction_reference ?? `#${tx.id}`;
              return (
                <tr
                  key={tx.id}
                  onClick={() => onSelectTransaction(tx)}
                  className="hover:bg-slate-800/40 cursor-pointer transition-colors group"
                >
                  <td className="py-3 px-3 font-mono text-slate-300">
                    <span title={name} className="block max-w-36 truncate">
                      {name}
                    </span>
                  </td>
                  <td className="py-3 px-3 whitespace-nowrap">
                    <span className="font-semibold text-white">
                      {formatMoney(tx.amount, tx.currency)}
                    </span>{' '}
                    <span className="text-slate-400">{tx.currency}</span>
                  </td>
                  <td className="py-3 px-3 capitalize text-slate-300">
                    {formatCategory(tx.merchant_category)}
                  </td>
                  <td className="py-3 px-3">
                    <div className="flex items-center space-x-2">
                      <div className="w-14 bg-slate-800 rounded-full h-1.5 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${tx.risk_level ? BAR_COLORS[tx.risk_level] : ''}`}
                          style={{ width: `${(tx.risk_score ?? 0) * 100}%` }}
                        />
                      </div>
                      <span className="font-mono font-semibold text-white">
                        {formatPercent(tx.risk_score, 0)}
                      </span>
                    </div>
                  </td>
                  <td className="py-3 px-3">
                    <ActionBadge action={tx.recommended_action} />
                  </td>
                  <td className="py-3 px-3">
                    {rules.length > 0 ? (
                      <div className="flex items-center space-x-1">
                        <span
                          title={rules.join(', ')}
                          className="max-w-28 truncate px-1.5 py-0.5 rounded bg-rose-500/10 text-rose-400 border border-rose-500/20 text-[10px] font-mono"
                        >
                          {rules[0]}
                        </span>
                        {rules.length > 1 && (
                          <span className="text-[10px] text-slate-400">+{rules.length - 1}</span>
                        )}
                      </div>
                    ) : (
                      <span className="text-slate-400 text-[11px]">—</span>
                    )}
                  </td>
                  <td className="py-3 px-3 text-right">
                    <button
                      type="button"
                      aria-label={`Inspect ${name}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onSelectTransaction(tx);
                      }}
                    >
                      <ChevronRight className="h-4 w-4 inline text-slate-400 group-hover:text-white transition-colors" />
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="p-3 border-t border-slate-800 flex items-center justify-end space-x-3 text-xs text-slate-400">
        <span>
          {transactions.length === 0
            ? `0 of ${total.toLocaleString()}`
            : `${skip + 1}–${skip + transactions.length} of ${total.toLocaleString()}`}
        </span>
        <button
          type="button"
          aria-label="Previous page"
          disabled={skip === 0}
          onClick={() => onPageChange(Math.max(0, skip - limit))}
          className="p-1 rounded hover:bg-slate-800 disabled:opacity-30"
        >
          <ChevronLeft className="h-4 w-4" />
        </button>
        <button
          type="button"
          aria-label="Next page"
          disabled={skip + limit >= total}
          onClick={() => onPageChange(skip + limit)}
          className="p-1 rounded hover:bg-slate-800 disabled:opacity-30"
        >
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
