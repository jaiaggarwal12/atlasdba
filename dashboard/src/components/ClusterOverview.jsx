import React from 'react'
import { Server, HardDrive, Activity, Globe, Zap, Clock } from 'lucide-react'

export default function ClusterOverview({ metrics, cluster }) {
  const summary = metrics?.summary || {}
  const nodes = cluster?.nodes || {}
  const regions = cluster?.regions || {}
  const shards = cluster?.shards || {}

  return (
    <div className="space-y-6">
      {/* Key Metrics Cards */}
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
        <MetricCard
          icon={<Server className="w-4 h-4" />}
          label="Active Nodes"
          value={`${summary.healthy_nodes || 0}/${summary.total_nodes || 0}`}
          color="indigo"
        />
        <MetricCard
          icon={<HardDrive className="w-4 h-4" />}
          label="Total Vectors"
          value={formatLarge(summary.total_vectors)}
          color="cyan"
        />
        <MetricCard
          icon={<Zap className="w-4 h-4" />}
          label="Queries/sec"
          value={summary.total_qps?.toFixed(0) || '0'}
          color="emerald"
        />
        <MetricCard
          icon={<Activity className="w-4 h-4" />}
          label="P50 Latency"
          value={`${summary.avg_latency_p50_ms?.toFixed(1) || 0}ms`}
          color="amber"
        />
        <MetricCard
          icon={<Clock className="w-4 h-4" />}
          label="P99 Latency"
          value={`${summary.avg_latency_p99_ms?.toFixed(1) || 0}ms`}
          color="rose"
        />
        <MetricCard
          icon={<Globe className="w-4 h-4" />}
          label="Regions"
          value={Object.keys(regions).length || 3}
          color="violet"
        />
      </div>

      {/* Cluster Topology */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-6">
        <h2 className="text-lg font-semibold text-white mb-4">Simulated Cluster Topology</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {Object.entries(regions).map(([region, nodeIds]) => (
            <RegionCard
              key={region}
              region={region}
              nodeIds={nodeIds}
              nodes={nodes}
              shards={shards}
            />
          ))}
        </div>
      </div>

      {/* Shard Distribution */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-6">
        <h2 className="text-lg font-semibold text-white mb-4">Shard Distribution</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-2">
          {Object.values(shards).map(shard => (
            <div
              key={shard.id}
              className="bg-gray-800/50 border border-gray-700/50 rounded-lg p-3 text-center"
            >
              <div className="text-xs text-gray-400">Shard {shard.id}</div>
              <div className="text-sm font-semibold text-white mt-1">
                {formatLarge(shard.vector_count)}
              </div>
              <div className="text-xs text-gray-500 mt-1">{shard.size_mb?.toFixed(0)}MB</div>
              <div className={`mt-2 w-2 h-2 rounded-full mx-auto ${
                shard.status === 'active' ? 'bg-emerald-400' : 'bg-red-400'
              }`} />
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

function MetricCard({ icon, label, value, color }) {
  const colors = {
    indigo: 'border-indigo-800/40 bg-indigo-950/20',
    cyan: 'border-cyan-800/40 bg-cyan-950/20',
    emerald: 'border-emerald-800/40 bg-emerald-950/20',
    amber: 'border-amber-800/40 bg-amber-950/20',
    rose: 'border-rose-800/40 bg-rose-950/20',
    violet: 'border-violet-800/40 bg-violet-950/20',
  }
  const textColors = {
    indigo: 'text-indigo-400',
    cyan: 'text-cyan-400',
    emerald: 'text-emerald-400',
    amber: 'text-amber-400',
    rose: 'text-rose-400',
    violet: 'text-violet-400',
  }

  return (
    <div className={`rounded-xl border p-4 ${colors[color]}`}>
      <div className={`flex items-center gap-2 mb-2 ${textColors[color]}`}>
        {icon}
        <span className="text-xs text-gray-400">{label}</span>
      </div>
      <div className="text-xl font-bold text-white">{value}</div>
    </div>
  )
}

function RegionCard({ region, nodeIds, nodes, shards }) {
  const regionShards = Object.values(shards).filter(s => s.region === region)
  const leader = nodeIds.find(nid => nodes[nid]?.is_leader)

  return (
    <div className="bg-gray-800/30 border border-gray-700/40 rounded-lg p-4">
      <div className="flex items-center justify-between mb-3">
        <div>
          <div className="text-sm font-semibold text-white flex items-center gap-2">
            <Globe className="w-3.5 h-3.5 text-indigo-400" />
            {region}
          </div>
          <div className="text-xs text-gray-500 mt-0.5">
            {regionShards.length} shards · Leader: {leader || 'none'}
          </div>
        </div>
      </div>
      <div className="space-y-2">
        {nodeIds.map(nid => {
          const node = nodes[nid] || {}
          const stateColor = {
            leader: 'bg-indigo-500',
            healthy: 'bg-emerald-500',
            follower: 'bg-emerald-500',
            dead: 'bg-red-500',
            recovering: 'bg-amber-500',
            suspect: 'bg-amber-500',
            candidate: 'bg-yellow-500',
          }
          return (
            <div key={nid} className="flex items-center justify-between text-xs bg-gray-900/50 rounded px-2 py-1.5">
              <div className="flex items-center gap-2">
                <span className={`w-2 h-2 rounded-full ${stateColor[node.state] || 'bg-gray-500'}`} />
                <span className="text-gray-300">{nid}</span>
              </div>
              <div className="flex items-center gap-3 text-gray-500">
                <span>CPU {node.cpu_usage?.toFixed(0) || 0}%</span>
                <span>MEM {node.memory_usage?.toFixed(0) || 0}%</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function formatLarge(num) {
  if (!num) return '0'
  if (num >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(2)}B`
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K`
  return num.toString()
}
