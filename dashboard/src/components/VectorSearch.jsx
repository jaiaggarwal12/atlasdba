import React, { useState } from 'react'
import { Search, Zap, Database, Clock } from 'lucide-react'

export default function VectorSearch({ apiBase }) {
  const [results, setResults] = useState(null)
  const [benchmark, setBenchmark] = useState(null)
  const [loading, setLoading] = useState(false)
  const [stats, setStats] = useState(null)

  const runSearch = async () => {
    setLoading(true)
    try {
      const res = await fetch(`${apiBase}/api/vectors/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ top_k: 10, dimension: 128 }),
      })
      if (res.ok) setResults(await res.json())
    } catch (e) {}
    setLoading(false)
  }

  const runBatchInsert = async () => {
    setLoading(true)
    try {
      const res = await fetch(`${apiBase}/api/vectors/batch-insert?count=200`, { method: 'POST' })
      if (res.ok) {
        const data = await res.json()
        setStats(prev => ({ ...prev, lastInsert: data }))
      }
    } catch (e) {}
    setLoading(false)
  }

  const runBenchmark = async () => {
    setLoading(true)
    try {
      const res = await fetch(`${apiBase}/api/benchmark/search?num_queries=100`, { method: 'POST' })
      if (res.ok) setBenchmark(await res.json())
    } catch (e) {}
    setLoading(false)
  }

  const fetchStats = async () => {
    try {
      const res = await fetch(`${apiBase}/api/vectors/stats`)
      if (res.ok) setStats(await res.json())
    } catch (e) {}
  }

  React.useEffect(() => { fetchStats() }, [apiBase])

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-white">Vector Search Engine</h2>
        <div className="flex gap-2">
          <button
            onClick={runSearch}
            disabled={loading}
            className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Search className="w-3 h-3" /> Random Search
          </button>
          <button
            onClick={runBatchInsert}
            disabled={loading}
            className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Database className="w-3 h-3" /> Batch Insert (200)
          </button>
          <button
            onClick={runBenchmark}
            disabled={loading}
            className="px-3 py-1.5 bg-amber-600 hover:bg-amber-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Zap className="w-3 h-3" /> Run Benchmark
          </button>
        </div>
      </div>

      {/* Index Stats */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard label="Total Vectors" value={stats.total_vectors?.toLocaleString() || '—'} />
          <StatCard label="Shards" value={stats.num_shards || '—'} />
          <StatCard label="Total Searches" value={stats.total_searches?.toLocaleString() || '—'} />
          <StatCard label="Dimensions" value={stats.dimensions || '—'} />
        </div>
      )}

      {/* Benchmark Results */}
      {benchmark && (
        <div className="bg-gray-900/50 border border-amber-900/30 rounded-xl p-4">
          <h3 className="text-sm font-medium text-amber-400 mb-3 flex items-center gap-2">
            <Zap className="w-4 h-4" /> Benchmark Results ({benchmark.num_queries} queries)
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
            <BenchStat label="P50 Latency" value={`${benchmark.latency_p50_ms}ms`} />
            <BenchStat label="P95 Latency" value={`${benchmark.latency_p95_ms}ms`} />
            <BenchStat label="P99 Latency" value={`${benchmark.latency_p99_ms}ms`} />
            <BenchStat label="Avg Latency" value={`${benchmark.avg_latency_ms}ms`} />
            <BenchStat label="Recall@10" value={`${(benchmark.recall_at_10 * 100).toFixed(1)}%`} />
            <BenchStat label="QPS" value={benchmark.qps?.toFixed(0)} />
          </div>
        </div>
      )}

      {/* Search Results */}
      {results && (
        <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
          <h3 className="text-sm font-medium text-gray-300 mb-2 flex items-center gap-2">
            <Search className="w-4 h-4 text-indigo-400" />
            Search Results ({results.results?.length} matches)
            <span className="text-xs text-gray-500 ml-auto flex items-center gap-1">
              <Clock className="w-3 h-3" />
              {results.metadata?.total_latency_ms}ms across {results.metadata?.shards_searched} shards
            </span>
          </h3>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-gray-500 border-b border-gray-800">
                  <th className="text-left py-2 px-2">#</th>
                  <th className="text-left py-2 px-2">Shard</th>
                  <th className="text-left py-2 px-2">Node</th>
                  <th className="text-left py-2 px-2">Distance</th>
                  <th className="text-left py-2 px-2">Category</th>
                  <th className="text-left py-2 px-2">Source</th>
                </tr>
              </thead>
              <tbody>
                {results.results?.map((r, i) => (
                  <tr key={i} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                    <td className="py-1.5 px-2 text-gray-400">{i + 1}</td>
                    <td className="py-1.5 px-2 text-indigo-400">Shard {r.shard_id}</td>
                    <td className="py-1.5 px-2 text-white">{r.node_id}</td>
                    <td className="py-1.5 px-2 text-emerald-400 font-mono">{r.distance?.toFixed(4)}</td>
                    <td className="py-1.5 px-2">
                      <span className="px-1.5 py-0.5 bg-gray-700/50 rounded text-gray-300">
                        {r.metadata?.category || '—'}
                      </span>
                    </td>
                    <td className="py-1.5 px-2 text-gray-400">{r.metadata?.source || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Shard Latencies */}
          {results.metadata?.shard_latencies && (
            <div className="mt-3 pt-3 border-t border-gray-800">
              <div className="text-xs text-gray-500 mb-2">Per-Shard Latency</div>
              <div className="flex flex-wrap gap-1">
                {Object.entries(results.metadata.shard_latencies).map(([shard, lat]) => (
                  <span key={shard} className="text-[10px] px-2 py-0.5 bg-gray-800/50 rounded text-gray-400">
                    S{shard}: {lat}ms
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function StatCard({ label, value }) {
  return (
    <div className="bg-gray-900/50 border border-gray-700/30 rounded-lg p-3 text-center">
      <div className="text-xs text-gray-500">{label}</div>
      <div className="text-lg font-bold text-white mt-1">{value}</div>
    </div>
  )
}

function BenchStat({ label, value }) {
  return (
    <div className="text-center">
      <div className="text-[10px] text-gray-500 uppercase">{label}</div>
      <div className="text-sm font-bold text-white">{value}</div>
    </div>
  )
}
