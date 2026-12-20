import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts';
import type { AnalyticsSummary } from '../types';

interface AnalyticsChartsProps {
  summary: AnalyticsSummary | null;
}

export function AnalyticsCharts({ summary }: AnalyticsChartsProps) {
  const buckets = summary?.score_buckets ?? [];
  const actionPieData = [
    { name: 'Approved', value: summary?.actions.approve ?? 0, color: '#10b981' },
    { name: 'Review', value: summary?.actions.review ?? 0, color: '#f59e0b' },
    { name: 'Declined', value: summary?.actions.decline ?? 0, color: '#f43f5e' },
  ].filter((d) => d.value > 0);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
      {/* Risk Score Distribution Histogram */}
      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-4 shadow-lg lg:col-span-2">
        <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider mb-1">
          Risk Score Distribution
        </h4>
        <p className="text-[11px] text-slate-400 mb-4">
          Number of scored transactions in each score band, over all transactions.
        </p>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={buckets} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <XAxis dataKey="range" stroke="#64748b" fontSize={11} />
              <YAxis stroke="#64748b" fontSize={11} allowDecimals={false} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                cursor={{ fill: 'rgba(255, 255, 255, 0.05)' }}
              />
              <Bar isAnimationActive={false} dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Decision Ratio Donut */}
      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-4 shadow-lg flex flex-col justify-between">
        <div>
          <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider mb-1">
            Decisions
          </h4>
          <p className="text-[11px] text-slate-400 mb-4">
            Share of each recommendation, over all transactions.
          </p>
        </div>
        <div className="h-52 w-full flex items-center justify-center">
          {actionPieData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  isAnimationActive={false}
                  data={actionPieData}
                  cx="50%"
                  cy="50%"
                  innerRadius={45}
                  outerRadius={70}
                  paddingAngle={4}
                  dataKey="value"
                >
                  {actionPieData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend
                  verticalAlign="bottom"
                  height={24}
                  wrapperStyle={{ fontSize: '11px', color: '#94a3b8' }}
                />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <span className="text-xs text-slate-400">No transactions yet</span>
          )}
        </div>
      </div>
    </div>
  );
}
