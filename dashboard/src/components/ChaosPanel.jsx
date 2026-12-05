import React, { useState } from 'react'
import { Skull, Heart, Unplug, Plug, AlertTriangle, RefreshCw } from 'lucide-react'

export default function ChaosPanel({ cluster, apiBase }) {
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)

  const nodes = cluster?.nodes || {}

  const executeAction = async (endpoint, description) => {
    setLoading(true)
    try {
      const res = await fetch(`${apiBase}/api/${endpoint}`, { method: 'POST' })
      const data = await res.json()
      setResults(prev => [{ description, data, timestamp: Date.now() }, ...prev].slice(0, 20))
    } catch (e) {
      setResults(prev => [{ description, error: e.message, timestamp: Date.now() }, ...prev].slice(0, 20))
    }
    setLoading(false)
  }

  const killNode = (nodeId) => {
    executeAction(`chaos/kill`, `Kill ${nodeId}`)
      .catch(() => {})
    // Use body
    fetch(`${apiBase}/api/chaos/kill`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ node_id: nodeId, action: 'kill' }),
    }).then(r => r.json()).then(data => {
      setResults(prev => [{ description: `Kill ${nodeId}`, data, timestamp: Date.now() }, ...prev].slice(0, 20))
    })
  }

  const recoverNode = (nodeId) => {
    fetch(`${apiBase}/api/chaos/kill`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ node_id: nodeId, action: 'recover' }),
    }).then(r => r.json()).then(data => {
      setResults(prev => [{ description: `Recover ${nodeId}`, data, timestamp: Date.now() }, ...prev].slice(0, 20))
    })
  }

  const partitionNode = (nodeId) => {
    fetch(`${apiBase}/api/chaos/kill`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ node_id: nodeId, action: 'partition' }),
    }).then(r => r.json()).then(data => {
      setResults(prev => [{ description: `Partition ${nodeId}`, data, timestamp: Date.now() }, ...prev].slice(0, 20))
    })
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-white flex items-center gap-2">
          <AlertTriangle className="w-5 h-5 text-amber-400" />
          Failure Simulation
        </h2>
        <div className="flex gap-2">
          <button
            onClick={() => executeAction('chaos/kill-leader', 'Kill Random Leader')}
            disabled={loading}
            className="px-3 py-1.5 bg-red-600 hover:bg-red-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Skull className="w-3 h-3" /> Kill Leader
          </button>
          <button
            onClick={() => executeAction('chaos/network-partition', 'Network Partition')}
            disabled={loading}
            className="px-3 py-1.5 bg-amber-600 hover:bg-amber-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Unplug className="w-3 h-3" /> Partition
          </button>
          <button
            onClick={() => executeAction('chaos/heal-all', 'Heal All')}
            disabled={loading}
            className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50 flex items-center gap-1.5"
          >
            <Heart className="w-3 h-3" /> Heal All
          </button>
        </div>
      </div>

      {/* Node Control Grid */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Node Control Panel</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {Object.entries(nodes).map(([nodeId, node]) => (
            <div key={nodeId} className="bg-gray-800/30 border border-gray-700/30 rounded-lg p-3">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <span className={`w-2 h-2 rounded-full ${
                    node.state === 'dead' ? 'bg-red-500' :
                    node.state === 'leader' ? 'bg-indigo-500' :
                    'bg-emerald-500'
                  }`} />
                  <span className="text-sm text-white font-medium">{nodeId}</span>
                </div>
                <span className="text-xs text-gray-500">{node.state}</span>
              </div>
              <div className="flex gap-1.5">
                {node.state !== 'dead' ? (
                  <>
                    <button
                      onClick={() => killNode(nodeId)}
                      className="flex-1 px-2 py-1 bg-red-900/30 border border-red-800/30 text-red-400 text-xs rounded hover:bg-red-900/50 transition flex items-center justify-center gap-1"
                    >
                      <Skull className="w-3 h-3" /> Kill
                    </button>
                    <button
                      onClick={() => partitionNode(nodeId)}
                      className="flex-1 px-2 py-1 bg-amber-900/30 border border-amber-800/30 text-amber-400 text-xs rounded hover:bg-amber-900/50 transition flex items-center justify-center gap-1"
                    >
                      <Unplug className="w-3 h-3" /> Partition
                    </button>
                  </>
                ) : (
                  <button
                    onClick={() => recoverNode(nodeId)}
                    className="flex-1 px-2 py-1 bg-emerald-900/30 border border-emerald-800/30 text-emerald-400 text-xs rounded hover:bg-emerald-900/50 transition flex items-center justify-center gap-1"
                  >
                    <RefreshCw className="w-3 h-3" /> Recover
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Results Log */}
      {results.length > 0 && (
        <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Chaos Results</h3>
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {results.map((r, i) => (
              <div key={i} className="text-xs bg-gray-800/30 rounded-lg px-3 py-2">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-white font-medium">{r.description}</span>
                  <span className="text-gray-600">
                    {new Date(r.timestamp).toLocaleTimeString()}
                  </span>
                </div>
                <pre className="text-gray-400 text-[10px] overflow-x-auto">
                  {JSON.stringify(r.data || r.error, null, 2)}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
