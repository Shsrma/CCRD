import { AlertTriangle } from 'lucide-react';

interface ErrorNoticeProps {
  message: string | null;
  onRetry?: () => void;
}

export function ErrorNotice({ message, onRetry }: ErrorNoticeProps) {
  if (!message) return null;
  return (
    <div
      role="alert"
      className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start space-x-2"
    >
      <AlertTriangle className="h-4 w-4 flex-shrink-0" />
      <span className="flex-1 break-words">{message}</span>
      {onRetry && (
        <button type="button" onClick={onRetry} className="font-semibold underline">
          Retry
        </button>
      )}
    </div>
  );
}
