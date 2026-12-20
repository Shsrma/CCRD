import { Database, ExternalLink, Key, LogOut, ShieldAlert, Sparkles } from 'lucide-react';
import type { ModelMetadata, Profile } from '../types';

interface NavbarProps {
  profile: Profile;
  modelInfo: ModelMetadata | null;
  canManageKeys: boolean;
  onOpenModelInfo: () => void;
  onOpenApiKeys: () => void;
  onLogout: () => void;
}

const BUTTON =
  'flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-50 border border-slate-800 text-xs font-medium text-slate-300 transition-colors';

export function Navbar({
  profile,
  modelInfo,
  canManageKeys,
  onOpenModelInfo,
  onOpenApiKeys,
  onLogout,
}: NavbarProps) {
  let status = { text: 'Model status unknown', dot: 'bg-slate-500' };
  if (modelInfo) {
    status = modelInfo.is_operational
      ? { text: `Model Online (v${modelInfo.version})`, dot: 'bg-emerald-500' }
      : { text: 'Rules only (no model)', dot: 'bg-amber-500' };
  }

  return (
    <header className="sticky top-0 z-40 bg-slate-950/80 backdrop-blur-md border-b border-slate-800/80 px-4 lg:px-8 py-3">
      <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center space-x-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <ShieldAlert className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-bold text-lg tracking-tight text-white">CCRD</span>
              <span className="text-xs px-2 py-0.5 rounded-full bg-blue-500/10 text-blue-400 font-semibold border border-blue-500/20">
                {profile.organization?.name ?? 'No organization'}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              {profile.user.username} • {profile.user.role.replaceAll('_', ' ')}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="hidden sm:flex items-center space-x-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-500/20 text-amber-300 text-xs font-medium">
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            <span>Synthetic Demonstration</span>
          </div>

          <div className="flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs">
            <span className={`rounded-full h-2 w-2 ${status.dot}`} />
            <span className="text-slate-300 font-medium">{status.text}</span>
          </div>

          <button
            type="button"
            onClick={onOpenModelInfo}
            disabled={!modelInfo}
            className={BUTTON}
            aria-label="Model info"
          >
            <Database className="h-3.5 w-3.5 text-slate-400" />
            <span className="hidden md:inline">Model Info</span>
          </button>

          {canManageKeys && (
            <button type="button" onClick={onOpenApiKeys} className={BUTTON} aria-label="API keys">
              <Key className="h-3.5 w-3.5 text-slate-400" />
              <span className="hidden md:inline">API Keys</span>
            </button>
          )}

          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="flex items-center space-x-1 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium transition-colors"
          >
            <span>Swagger API</span>
            <ExternalLink className="h-3 w-3" />
          </a>

          <button type="button" onClick={onLogout} className={BUTTON} aria-label="Sign out">
            <LogOut className="h-3.5 w-3.5 text-slate-400" />
            <span className="hidden md:inline">Sign out</span>
          </button>
        </div>
      </div>
    </header>
  );
}
