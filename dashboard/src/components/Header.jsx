import React from 'react'
import { Database, Wifi, WifiOff } from 'lucide-react'

export default function Header({ connected, metrics }) {
  const summary = metrics?.summary || {}

  return (
    <header className="bg-gray-950/90 border-b border-indigo-900/30 backdrop-blur-sm">
      <div className="max-w-[1800px] mx-auto px-4 py-3 flex items-center justify-between">
        {/* Logo */}
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 bg-indigo-600 rounded-lg flex items-center justify-center">
            <Database className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-white tracking-tight">AtlasDBA</h1>
            <p className="text-xs text-gray-500">In-Process Cluster Simulator</p>
          </div>
          <span className="rounded-full border border-amber-800/50 bg-amber-950/40 px-2 py-1 text-[10px] font-semibold tracking-wide text-amber-300">
            SIMULATED
          </span>
        </div>

        {/* Status Bar */}
        <div className="flex items-center gap-6">
          {/* Quick Stats */}
          <div className="hidden md:flex items-center gap-4 text-xs">
            <Stat label="Vectors" value={formatNumber(summary.total_vectors)} />
            <Stat label="QPS" value={summary.total_qps?.toLocaleString() || '—'} />
            <Stat label="P99 Latency" value={summary.avg_latency_p99_ms ? `${summary.avg_latency_p99_ms.toFixed(0)}ms` : '—'} />
            <Stat label="Nodes" value={`${summary.healthy_nodes || 0}/${summary.total_nodes || 0}`} />
          </div>

          {/* Connection Status */}
          <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium ${
            connected
              ? 'bg-emerald-950/50 text-emerald-400 border border-emerald-800/50'
              : 'bg-red-950/50 text-red-400 border border-red-800/50'
          }`}>
            {connected ? (
              <>
                <span className="w-2 h-2 bg-emerald-400 rounded-full animate-pulse-dot" />
                <Wifi className="w-3 h-3" />
                Live
              </>
            ) : (
              <>
                <span className="w-2 h-2 bg-red-400 rounded-full" />
                <WifiOff className="w-3 h-3" />
                Disconnected
              </>
            )}
          </div>
        </div>
      </div>
    </header>
  )
}

function Stat({ label, value }) {
  return (
    <div className="text-center">
      <div className="text-gray-400">{label}</div>
      <div className="text-white font-semibold">{value}</div>
    </div>
  )
}

function formatNumber(num) {
  if (!num) return '—'
  if (num >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(1)}B`
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K`
  return num.toString()
}
