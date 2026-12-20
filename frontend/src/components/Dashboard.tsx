import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ActionFilter,
  AlertItem,
  AnalyticsSummary,
  ModelMetadata,
  Profile,
  TransactionDetail,
  TransactionPage,
} from '../types';
import { api, errorMessage } from '../services/api';
import { AlertsQueue } from './AlertsQueue';
import { AnalyticsCharts } from './AnalyticsCharts';
import { ApiKeyModal } from './ApiKeyModal';
import { ErrorNotice } from './ErrorNotice';
import { MetricCards } from './MetricCards';
import { ModelInfoModal } from './ModelInfoModal';
import { Navbar } from './Navbar';
import { Simulator } from './Simulator';
import { TransactionInspector } from './TransactionInspector';
import { TransactionsTable } from './TransactionsTable';

const PAGE_SIZE = 25;

interface DashboardProps {
  profile: Profile;
  onLogout: () => void;
}

export function Dashboard({ profile, onLogout }: DashboardProps) {
  const [page, setPage] = useState<TransactionPage | null>(null);
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelMetadata | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [query, setQuery] = useState<{ filter: ActionFilter; skip: number }>({
    filter: 'ALL',
    skip: 0,
  });
  const [selected, setSelected] = useState<TransactionDetail | null>(null);
  const [openModal, setOpenModal] = useState<'model' | 'keys' | null>(null);
  const [lastLatency, setLastLatency] = useState<number | null>(null);
  const latestRequest = useRef(0);

  const can = (permission: string) => profile.permissions.includes(permission);

  const refresh = useCallback(async () => {
    const requestId = ++latestRequest.current;
    // Every part is shown as soon as it can be, even when another one fails.
    const results = await Promise.allSettled([
      api.getTransactions(query.skip, PAGE_SIZE, query.filter),
      api.getSummary(),
      api.getAlerts(),
      api.getModelInfo(),
    ]);
    if (requestId !== latestRequest.current) return; // a newer refresh has started

    const [pageResult, summaryResult, alertsResult, modelResult] = results;
    if (pageResult.status === 'fulfilled') setPage(pageResult.value);
    if (summaryResult.status === 'fulfilled') setSummary(summaryResult.value);
    if (alertsResult.status === 'fulfilled') setAlerts(alertsResult.value);
    if (modelResult.status === 'fulfilled') setModelInfo(modelResult.value);
    const messages = results
      .filter((result) => result.status === 'rejected')
      .map((result) => errorMessage(result.reason));
    setError(messages.length > 0 ? [...new Set(messages)].join(' • ') : null);
  }, [query]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const closeModal = useCallback(() => setOpenModal(null), []);
  const closeInspector = useCallback(() => setSelected(null), []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col selection:bg-blue-500 selection:text-white">
      <Navbar
        profile={profile}
        modelInfo={modelInfo}
        canManageKeys={can('api_key:manage')}
        onOpenModelInfo={() => setOpenModal('model')}
        onOpenApiKeys={() => setOpenModal('keys')}
        onLogout={onLogout}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-8 py-6 space-y-6">
        <ErrorNotice message={error} onRetry={() => void refresh()} />

        <MetricCards
          summary={summary}
          thresholds={modelInfo?.threshold_config ?? null}
          lastLatencyMs={lastLatency}
        />

        {can('transaction:score') && (
          <Simulator
            onTransactionScored={(ms) => {
              setLastLatency(ms);
              void refresh();
            }}
          />
        )}

        <AnalyticsCharts summary={summary} />

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
          <div className="lg:col-span-2">
            <TransactionsTable
              page={page}
              onSelectTransaction={setSelected}
              filterAction={query.filter}
              onFilterChange={(filter) => setQuery({ filter, skip: 0 })}
              onPageChange={(skip) => setQuery({ ...query, skip })}
            />
          </div>
          <AlertsQueue
            alerts={alerts}
            openCount={summary?.open_alerts}
            canUpdate={can('alert:write')}
            onAlertUpdated={() => void refresh()}
          />
        </div>
      </main>

      <footer className="border-t border-slate-800/80 py-4 px-4 text-center text-xs text-slate-400">
        CCRD fraud scoring demonstration • synthetic data only
      </footer>

      {openModal === 'model' && modelInfo && (
        <ModelInfoModal modelInfo={modelInfo} onClose={closeModal} />
      )}
      {openModal === 'keys' && <ApiKeyModal onClose={closeModal} />}
      {selected && <TransactionInspector transaction={selected} onClose={closeInspector} />}
    </div>
  );
}
