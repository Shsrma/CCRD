import type { ReactNode } from 'react';
import { Activity, AlertTriangle, ShieldCheck, ShieldX } from 'lucide-react';
import type { AnalyticsSummary, ModelMetadata } from '../types';
import { formatPercent } from '../lib/format';

interface MetricCardsProps {
  summary: AnalyticsSummary | null;
  thresholds: ModelMetadata['threshold_config'] | null;
  lastLatencyMs: number | null;
}

interface CardProps {
  title: string;
  icon: ReactNode;
  color: string;
  value: number | undefined;
  aside: string;
  note: string;
}

function Card({ title, icon, color, value, aside, note }: CardProps) {
  return (
    <section
      aria-label={title}
      className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-4 shadow-sm hover:border-slate-700/80 transition-all"
    >
      <div className="flex items-center justify-between text-slate-400 mb-2">
        <span className="text-xs font-medium uppercase tracking-wider">{title}</span>
        {icon}
      </div>
      <div className="flex items-baseline space-x-2">
        <span className={`text-2xl font-bold tracking-tight ${color}`}>
          {value === undefined ? '—' : value.toLocaleString()}
        </span>
        <span className="text-xs text-slate-400">{aside}</span>
      </div>
      <p className="text-xs text-slate-400 mt-2">{note}</p>
    </section>
  );
}

/** Totals over every transaction of the organization, as counted by the API. */
export function MetricCards({ summary, thresholds, lastLatencyMs }: MetricCardsProps) {
  const actions = summary?.actions;
  const share = (count: number | undefined) =>
    summary && summary.total > 0 && count !== undefined
      ? `(${formatPercent(count / summary.total)})`
      : '';
  const low = thresholds?.low_risk_upper_bound.toFixed(2) ?? '—';
  const high = thresholds?.medium_risk_upper_bound.toFixed(2) ?? '—';

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <Card
        title="Total Scored"
        icon={<Activity className="h-4 w-4 text-blue-400" />}
        color="text-white"
        value={summary?.total}
        aside="transactions"
        note={
          lastLatencyMs === null
            ? 'Score a transaction to see its latency'
            : `Last request took ${lastLatencyMs} ms, network included`
        }
      />
      <Card
        title="Approved (Low Risk)"
        icon={<ShieldCheck className="h-4 w-4 text-emerald-400" />}
        color="text-emerald-400"
        value={actions?.approve}
        aside={share(actions?.approve)}
        note={`Score below ${low}`}
      />
      <Card
        title="Flagged For Review"
        icon={<AlertTriangle className="h-4 w-4 text-amber-400" />}
        color="text-amber-400"
        value={actions?.review}
        aside={share(actions?.review)}
        note={`Score from ${low} to ${high}`}
      />
      <Card
        title="Declined (High Risk)"
        icon={<ShieldX className="h-4 w-4 text-rose-400" />}
        color="text-rose-400"
        value={actions?.decline}
        aside={share(actions?.decline)}
        note={`Score of ${high} or more`}
      />
    </div>
  );
}
