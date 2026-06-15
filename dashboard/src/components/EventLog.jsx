import React from 'react'
import { AlertCircle, CheckCircle, RefreshCw, Zap, Crown, Clock } from 'lucide-react'

export default function EventLog({ events }) {
  if (!events || events.length === 0) return null

  const iconMap = {
    leader_election: <Crown className="w-3 h-3 text-amber-400" />,
    node_killed: <AlertCircle className="w-3 h-3 text-red-400" />,
    node_recovery: <RefreshCw className="w-3 h-3 text-emerald-400" />,
    shard_rebalance: <Zap className="w-3 h-3 text-cyan-400" />,
    slow_query: <Clock className="w-3 h-3 text-amber-400" />,
    cluster_initialized: <CheckCircle className="w-3 h-3 text-indigo-400" />,
  }

  return (
    <div className="mt-6 bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
      <h3 className="text-sm font-medium text-gray-300 mb-3">Event Log (Live)</h3>
      <div className="space-y-1 max-h-48 overflow-y-auto">
        {events.slice().reverse().map((event, i) => (
          <div key={i} className="flex items-center gap-2 text-xs py-1 px-2 rounded hover:bg-gray-800/30">
            {iconMap[event.type] || <AlertCircle className="w-3 h-3 text-gray-500" />}
            <span className="text-gray-400 font-mono w-16 shrink-0">
              {event.timestamp ? new Date(event.timestamp * 1000).toLocaleTimeString() : ''}
            </span>
            <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
              event.type === 'leader_election' ? 'bg-amber-900/30 text-amber-400' :
              event.type === 'node_killed' ? 'bg-red-900/30 text-red-400' :
              event.type === 'node_recovery' ? 'bg-emerald-900/30 text-emerald-400' :
              'bg-gray-800 text-gray-400'
            }`}>
              {event.type}
            </span>
            <span className="text-gray-300 truncate">{event.message}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
