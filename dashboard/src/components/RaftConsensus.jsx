import React, { useState, useEffect } from 'react'
import { Crown, GitBranch, CheckCircle, XCircle, ArrowRight } from 'lucide-react'

export default function RaftConsensus({ apiBase }) {
  const [raftState, setRaftState] = useState(null)
  const [loading, setLoading] = useState(false)

  const fetchState = async () => {
    try {
      const res = await fetch(`${apiBase}/api/raft/state`)
      if (res.ok) setRaftState(await res.json())
    } catch (e) {}
  }

  useEffect(() => {
    fetchState()
    const interval = setInterval(fetchState, 2000)
    return () => clearInterval(interval)
  }, [apiBase])

  const triggerElection = async () => {
    setLoading(true)
    try {
      const nodes = Object.keys(raftState?.nodes || {})
      const candidate = nodes.find(n => n !== raftState?.leader_id) || 'node-2'
      await fetch(`${apiBase}/api/raft/election?candidate_id=${candidate}`, { method: 'POST' })
      await fetchState()
    } catch (e) {}
    setLoading(false)
  }

  const appendEntry = async () => {
    setLoading(true)
    try {
      await fetch(`${apiBase}/api/raft/append?command=WRITE`, { method: 'POST' })
      await fetchState()
    } catch (e) {}
    setLoading(false)
  }

  if (!raftState) return <div className="text-gray-500 text-center py-10">Loading Raft state...</div>

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-white">Raft Consensus Engine</h2>
        <div className="flex gap-2">
          <button
            onClick={triggerElection}
            disabled={loading}
            className="px-3 py-1.5 bg-amber-600 hover:bg-amber-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50"
          >
            Trigger Election
          </button>
          <button
            onClick={appendEntry}
            disabled={loading}
            className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs rounded-lg font-medium transition disabled:opacity-50"
          >
            Append Entry
          </button>
        </div>
      </div>

      {/* Cluster Term & Leader */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4 text-center">
          <div className="text-xs text-gray-400 mb-1">Current Term</div>
          <div className="text-3xl font-bold text-indigo-400">{raftState.cluster_term}</div>
        </div>
        <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4 text-center">
          <div className="text-xs text-gray-400 mb-1">Current Leader</div>
          <div className="text-xl font-bold text-emerald-400 flex items-center justify-center gap-2">
            <Crown className="w-5 h-5 text-amber-400" />
            {raftState.leader_id || 'None'}
          </div>
        </div>
        <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4 text-center">
          <div className="text-xs text-gray-400 mb-1">Partitioned Nodes</div>
          <div className="text-xl font-bold text-red-400">
            {raftState.partitioned_nodes?.length || 0}
          </div>
        </div>
      </div>

      {/* Node States */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Node States</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {Object.entries(raftState.nodes || {}).map(([nodeId, node]) => (
            <div key={nodeId} className={`rounded-lg p-3 border ${
              node.state === 'leader'
                ? 'border-indigo-600/50 bg-indigo-950/20'
                : node.state === 'candidate'
                ? 'border-amber-600/50 bg-amber-950/20'
                : 'border-gray-700/30 bg-gray-800/30'
            }`}>
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-medium text-white">{nodeId}</span>
                <span className={`text-xs px-2 py-0.5 rounded-full ${
                  node.state === 'leader' ? 'bg-indigo-700 text-indigo-200' :
                  node.state === 'candidate' ? 'bg-amber-700 text-amber-200' :
                  'bg-gray-700 text-gray-300'
                }`}>
                  {node.state}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1 text-xs">
                <span className="text-gray-500">Term:</span>
                <span className="text-white">{node.current_term}</span>
                <span className="text-gray-500">Log:</span>
                <span className="text-white">{node.log_length} entries</span>
                <span className="text-gray-500">Committed:</span>
                <span className="text-white">{node.commit_index}</span>
                <span className="text-gray-500">Voted For:</span>
                <span className="text-white">{node.voted_for || '—'}</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Election History */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Election History</h3>
        <div className="space-y-2 max-h-48 overflow-y-auto">
          {(raftState.election_history || []).slice().reverse().map((election, i) => (
            <div key={i} className="flex items-center gap-3 text-xs bg-gray-800/30 rounded-lg px-3 py-2">
              <Crown className="w-3 h-3 text-amber-400 shrink-0" />
              <span className="text-indigo-400 font-medium">Term {election.term}</span>
              <ArrowRight className="w-3 h-3 text-gray-600" />
              <span className="text-white">{election.leader}</span>
              <span className="text-gray-500 ml-auto">{election.votes} votes</span>
            </div>
          ))}
        </div>
      </div>

      {/* Raft Log */}
      <div className="bg-gray-900/50 border border-indigo-900/20 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Recent Log Entries</h3>
        <div className="space-y-1 max-h-48 overflow-y-auto">
          {(raftState.recent_logs || []).slice().reverse().map((entry, i) => (
            <div key={i} className="flex items-center gap-3 text-xs bg-gray-800/30 rounded px-3 py-1.5">
              {entry.committed ? (
                <CheckCircle className="w-3 h-3 text-emerald-400 shrink-0" />
              ) : (
                <XCircle className="w-3 h-3 text-red-400 shrink-0" />
              )}
              <span className="text-gray-400">#{entry.index}</span>
              <span className="text-white font-mono">{entry.command}</span>
              <span className="text-gray-500 ml-auto">acks: {entry.acks}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
