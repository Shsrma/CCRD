import { Database, Info, Shield } from 'lucide-react';
import type { ModelMetadata } from '../types';
import { formatMetric } from '../lib/format';
import { ErrorNotice } from './ErrorNotice';
import { Modal } from './Modal';

interface ModelInfoModalProps {
  modelInfo: ModelMetadata;
  onClose: () => void;
}

export function ModelInfoModal({ modelInfo, onClose }: ModelInfoModalProps) {
  const metrics = modelInfo.evaluation_metrics;
  const cards = [
    ['ROC-AUC', metrics?.roc_auc],
    ['PR-AUC', metrics?.pr_auc],
    ['F1-Score', metrics?.f1_score],
  ] as const;
  const details = [
    ['Model', modelInfo.model_type ?? 'None (rules only)'],
    ['Version', modelInfo.version],
    ['Trained', modelInfo.trained_at ? new Date(modelInfo.trained_at).toLocaleString() : '—'],
    ['Approve below', modelInfo.threshold_config.low_risk_upper_bound],
    ['Decline from', modelInfo.threshold_config.medium_risk_upper_bound],
  ] as const;

  return (
    <Modal
      title="Active Fraud Model & Decision Rules"
      icon={<Database className="h-5 w-5 text-blue-400" />}
      width="max-w-2xl"
      onClose={onClose}
    >
      {!modelInfo.is_operational && (
        <ErrorNotice
          message={`No model is loaded, so only the rules are scoring. ${modelInfo.unavailable_reason ?? ''}`}
        />
      )}

      <div>
        <div className="grid grid-cols-3 gap-3 text-center">
          {cards.map(([label, value]) => (
            <div key={label} className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
              <span className="text-[11px] text-slate-400 block uppercase">{label}</span>
              <span className="text-lg font-bold text-emerald-400 font-mono">
                {formatMetric(value)}
              </span>
            </div>
          ))}
        </div>
        <p className="text-[11px] text-slate-400 mt-2">
          {modelInfo.evaluation_context ?? 'No evaluation is available.'}
        </p>
      </div>

      <dl className="p-3 rounded-xl bg-slate-950/50 border border-slate-800/80 space-y-1">
        {details.map(([label, value]) => (
          <div key={label} className="flex justify-between gap-4">
            <dt className="text-slate-400">{label}:</dt>
            <dd className="text-white font-mono text-right">{value}</dd>
          </div>
        ))}
      </dl>

      <div>
        <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider mb-2 flex items-center space-x-1.5">
          <Shield className="h-4 w-4 text-amber-400" />
          <span>Deterministic Rules ({modelInfo.registered_rules.length})</span>
        </h4>
        <div className="space-y-2">
          {modelInfo.registered_rules.map((rule) => (
            <div
              key={rule.name}
              className={`p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/70 ${rule.enabled ? '' : 'opacity-50'}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono font-semibold text-blue-400">{rule.name}</span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                    rule.severity === 'HIGH'
                      ? 'bg-rose-500/20 text-rose-400'
                      : 'bg-amber-500/20 text-amber-400'
                  }`}
                >
                  {rule.enabled
                    ? `up to ${rule.severity}, +${(rule.score_boost * 100).toFixed(0)}%`
                    : 'DISABLED'}
                </span>
              </div>
              <p className="text-slate-400 text-[11px] mt-1">{rule.description}</p>
            </div>
          ))}
        </div>
      </div>

      <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-300 flex items-start space-x-2">
        <Info className="h-4 w-4 flex-shrink-0 mt-0.5 text-amber-400" />
        <p className="text-[11px] leading-relaxed">{modelInfo.synthetic_disclaimer}</p>
      </div>
    </Modal>
  );
}
