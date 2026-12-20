import { useState } from 'react';
import { AlertOctagon } from 'lucide-react';
import type { AlertItem, AlertStatus } from '../types';
import { api, errorMessage } from '../services/api';
import { formatPercent } from '../lib/format';
import { ErrorNotice } from './ErrorNotice';

interface AlertsQueueProps {
  alerts: AlertItem[];
  openCount: number | undefined;
  canUpdate: boolean;
  onAlertUpdated: () => void;
}

const ACTIONS: { status: AlertStatus; label: string; style: string }[] = [
  {
    status: 'investigating',
    label: 'Investigate',
    style: 'bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700',
  },
  {
    status: 'resolved',
    label: 'Confirm Fraud',
    style: 'bg-rose-600/80 hover:bg-rose-600 text-white',
  },
  {
    status: 'false_positive',
    label: 'False Positive',
    style: 'bg-emerald-600/80 hover:bg-emerald-600 text-white',
  },
];

export function AlertsQueue({ alerts, openCount, canUpdate, onAlertUpdated }: AlertsQueueProps) {
  const [busyId, setBusyId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleUpdate = async (id: number, status: AlertStatus) => {
    setBusyId(id);
    setError(null);
    try {
      await api.updateAlertStatus(id, status);
      onAlertUpdated();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl overflow-hidden shadow-lg">
      <div className="p-4 border-b border-slate-800 flex items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <AlertOctagon className="h-5 w-5 text-rose-400" />
          <div>
            <h3 className="text-sm font-semibold text-white tracking-tight">Fraud Alerts</h3>
            <p className="text-xs text-slate-400">Latest reviewed and declined transactions.</p>
          </div>
        </div>
        <span className="px-2.5 py-1 rounded-full bg-rose-500/10 text-rose-400 border border-rose-500/20 text-xs font-semibold whitespace-nowrap">
          {openCount ?? '—'} open
        </span>
      </div>

      {error && (
        <div className="p-3">
          <ErrorNotice message={error} />
        </div>
      )}

      <div className="divide-y divide-slate-800/60 max-h-[48rem] overflow-y-auto">
        {alerts.length === 0 ? (
          <div className="p-8 text-center text-slate-400 text-xs">No alerts.</div>
        ) : (
          alerts.map((alert) => (
            <div
              key={alert.id}
              data-testid={`alert-${alert.id}`}
              className="p-4 hover:bg-slate-800/30 transition-colors space-y-2 text-xs"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-semibold text-white break-all">
                  {alert.transaction_reference ?? `TX #${alert.transaction_id}`}
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider ${
                    alert.severity === 'HIGH'
                      ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                      : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                  }`}
                >
                  {alert.severity}
                </span>
                <strong className="text-slate-300 uppercase text-[11px]">
                  {alert.alert_status.replaceAll('_', ' ')}
                </strong>
              </div>
              <p className="text-slate-400">
                Score: <strong className="text-white">{formatPercent(alert.fraud_score)}</strong> •
                Threshold: {formatPercent(alert.threshold, 0)}
              </p>
              {canUpdate && (
                <div className="flex flex-wrap items-center gap-2">
                  {ACTIONS.map(({ status, label, style }) => (
                    <button
                      key={status}
                      type="button"
                      disabled={busyId !== null || alert.alert_status === status}
                      onClick={() => handleUpdate(alert.id, status)}
                      className={`px-2.5 py-1 rounded font-medium text-[11px] disabled:opacity-40 ${style}`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
