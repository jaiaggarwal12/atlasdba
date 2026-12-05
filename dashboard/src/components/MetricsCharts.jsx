import React from 'react'
import {
  LineChart, Line, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend
} from 'recharts'

export default function MetricsCharts({ metrics }) {
  if (!metrics) {
    return <div className="text-gray-500 text-center py-10">Waiting for metrics data...</div>
  }

  const cpuData = formatTimeSeriesMulti(metrics.cpu_history, 'values')
  const qpsData = formatTimeSeriesMulti(metrics.qps_history, 'values')
  const latencyData = formatTimeSeriesMulti(metrics.latency_history, 'values')
  const throughputData = (metrics.throughput_history || []).map(d => ({
    time: formatTime(d.timestamp),
    'Vectors/s': Math.round(d.vectors_per_sec || 0),
    'Queries/s': Math.round(d.queries_per_sec || 0),
  }))
  const replicationData = formatTimeSeriesMulti(metrics.replication_lag_history, 'values')

  return (
    <div className="space-y-6">
      <h2 className="text-lg font-semibold text-white">Simulated Node Metrics</h2>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* CPU Usage */}
        <ChartCard title="CPU Usage (%)">
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={cpuData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e1e4a" />
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} />
              <YAxis domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1a1a3e', border: '1px solid #2d2d5e', borderRadius: 8 }} />
              {getNodeKeys(cpuData).slice(0, 4).map((key, i) => (
                <Area key={key} type="monotone" dataKey={key} stroke={COLORS[i % COLORS.length]} fill={COLORS[i % COLORS.length]} fillOpacity={0.1} strokeWidth={1.5} dot={false} />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>

        {/* QPS */}
        <ChartCard title="Queries Per Second">
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={qpsData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e1e4a" />
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} />
              <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1a1a3e', border: '1px solid #2d2d5e', borderRadius: 8 }} />
              {getNodeKeys(qpsData).slice(0, 4).map((key, i) => (
                <Line key={key} type="monotone" dataKey={key} stroke={COLORS[i % COLORS.length]} strokeWidth={1.5} dot={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        {/* Latency P99 */}
        <ChartCard title="P99 Latency (ms)">
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={latencyData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e1e4a" />
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} />
              <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1a1a3e', border: '1px solid #2d2d5e', borderRadius: 8 }} />
              {getNodeKeys(latencyData).slice(0, 4).map((key, i) => (
                <Line key={key} type="monotone" dataKey={key} stroke={COLORS[i % COLORS.length]} strokeWidth={1.5} dot={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        {/* Throughput */}
        <ChartCard title="Throughput">
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={throughputData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e1e4a" />
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} />
              <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1a1a3e', border: '1px solid #2d2d5e', borderRadius: 8 }} />
              <Area type="monotone" dataKey="Queries/s" stroke="#6366f1" fill="#6366f1" fillOpacity={0.2} strokeWidth={2} dot={false} />
              <Area type="monotone" dataKey="Vectors/s" stroke="#22d3ee" fill="#22d3ee" fillOpacity={0.1} strokeWidth={1.5} dot={false} />
              <Legend />
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>

        {/* Replication Lag */}
        <ChartCard title="Replication Lag (ms)" fullWidth>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={replicationData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e1e4a" />
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} />
              <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1a1a3e', border: '1px solid #2d2d5e', borderRadius: 8 }} />
              {getNodeKeys(replicationData).slice(0, 6).map((key, i) => (
                <Area key={key} type="monotone" dataKey={key} stroke={COLORS[i % COLORS.length]} fill={COLORS[i % COLORS.length]} fillOpacity={0.05} strokeWidth={1.5} dot={false} />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>
    </div>
  )
}

function ChartCard({ title, children, fullWidth }) {
  return (
    <div className={`bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4 ${fullWidth ? 'lg:col-span-2' : ''}`}>
      <h3 className="text-sm font-medium text-gray-300 mb-3">{title}</h3>
      {children}
    </div>
  )
}

const COLORS = ['#6366f1', '#22d3ee', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6', '#f97316']

function formatTime(ts) {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  return `${d.getMinutes().toString().padStart(2, '0')}:${d.getSeconds().toString().padStart(2, '0')}`
}

function formatTimeSeriesMulti(history, key) {
  if (!history || !history.length) return []
  return history.map(point => {
    const row = { time: formatTime(point.timestamp) }
    const values = point[key] || {}
    Object.entries(values).forEach(([nodeId, val]) => {
      row[nodeId] = typeof val === 'number' ? Math.round(val * 100) / 100 : val
    })
    return row
  })
}

function getNodeKeys(data) {
  if (!data || !data.length) return []
  return Object.keys(data[0]).filter(k => k !== 'time')
}
