import React from 'react'
import { Server, Cpu, MemoryStick, HardDrive, ArrowUpDown, Crown } from 'lucide-react'

export default function NodeGrid({ cluster }) {
  const nodes = cluster?.nodes || {}

  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold text-white">Node Health Monitor</h2>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {Object.entries(nodes).map(([nodeId, node]) => (
          <NodeCard key={nodeId} node={node} />
        ))}
      </div>
    </div>
  )
}

function NodeCard({ node }) {
  const stateStyles = {
    leader: { bg: 'border-indigo-600/50 bg-indigo-950/30', badge: 'bg-indigo-600 text-white' },
    follower: { bg: 'border-emerald-800/30 bg-gray-900/50', badge: 'bg-emerald-800 text-emerald-200' },
    healthy: { bg: 'border-emerald-800/30 bg-gray-900/50', badge: 'bg-emerald-800 text-emerald-200' },
    dead: { bg: 'border-red-800/50 bg-red-950/20', badge: 'bg-red-800 text-red-200' },
    recovering: { bg: 'border-amber-800/50 bg-amber-950/20', badge: 'bg-amber-800 text-amber-200' },
    candidate: { bg: 'border-yellow-800/50 bg-yellow-950/20', badge: 'bg-yellow-800 text-yellow-200' },
    suspect: { bg: 'border-amber-800/50 bg-amber-950/20', badge: 'bg-amber-800 text-amber-200' },
  }

  const style = stateStyles[node.state] || stateStyles.follower

  return (
    <div className={`rounded-xl border p-4 ${style.bg}`}>
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <Server className="w-4 h-4 text-gray-400" />
          <span className="text-sm font-semibold text-white">{node.id}</span>
          {node.is_leader && <Crown className="w-3.5 h-3.5 text-amber-400" />}
        </div>
        <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${style.badge}`}>
          {node.state}
        </span>
      </div>

      {/* Region */}
      <div className="text-xs text-gray-500 mb-3">{node.region}</div>

      {/* Resource Bars */}
      <div className="space-y-2">
        <ResourceBar icon={<Cpu className="w-3 h-3" />} label="CPU" value={node.cpu_usage} max={100} unit="%" color="indigo" />
        <ResourceBar icon={<MemoryStick className="w-3 h-3" />} label="Memory" value={node.memory_usage} max={100} unit="%" color="cyan" />
        <ResourceBar icon={<HardDrive className="w-3 h-3" />} label="Disk" value={node.disk_usage} max={100} unit="%" color="violet" />
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-2 gap-2 mt-3 pt-3 border-t border-gray-800/50">
        <MiniStat label="QPS" value={node.queries_per_sec?.toFixed(0) || '0'} />
        <MiniStat label="P99" value={`${node.latency_p99?.toFixed(0) || 0}ms`} />
        <MiniStat label="Rep Lag" value={`${node.replication_lag_ms?.toFixed(1) || 0}ms`} />
        <MiniStat label="Raft Term" value={node.raft_term || 0} />
        <MiniStat label="Log Index" value={node.raft_log_index || 0} />
        <MiniStat label="Uptime" value={formatUptime(node.uptime_seconds)} />
      </div>
    </div>
  )
}

function ResourceBar({ icon, label, value, max, unit, color }) {
  const pct = Math.min((value / max) * 100, 100)
  const barColors = {
    indigo: 'bg-indigo-500',
    cyan: 'bg-cyan-500',
    violet: 'bg-violet-500',
  }

  return (
    <div className="flex items-center gap-2">
      <span className="text-gray-500">{icon}</span>
      <span className="text-xs text-gray-400 w-12">{label}</span>
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${barColors[color]}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="text-xs text-gray-400 w-10 text-right">
        {value?.toFixed(0)}{unit}
      </span>
    </div>
  )
}

function MiniStat({ label, value }) {
  return (
    <div>
      <div className="text-[10px] text-gray-500 uppercase">{label}</div>
      <div className="text-xs text-white font-medium">{value}</div>
    </div>
  )
}

function formatUptime(seconds) {
  if (!seconds) return '0s'
  if (seconds < 60) return `${seconds.toFixed(0)}s`
  if (seconds < 3600) return `${(seconds / 60).toFixed(0)}m`
  return `${(seconds / 3600).toFixed(1)}h`
}
