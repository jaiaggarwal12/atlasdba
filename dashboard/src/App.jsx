import React, { useState, useEffect, useCallback } from 'react'
import Header from './components/Header'
import ClusterOverview from './components/ClusterOverview'
import NodeGrid from './components/NodeGrid'
import MetricsCharts from './components/MetricsCharts'
import RaftConsensus from './components/RaftConsensus'
import VectorSearch from './components/VectorSearch'
import ChaosPanel from './components/ChaosPanel'
import EventLog from './components/EventLog'
import useWebSocket from './hooks/useWebSocket'

const API_BASE = import.meta.env.PROD
  ? (window.location.origin)
  : 'http://localhost:8000'

export const ApiContext = React.createContext(API_BASE)

export default function App() {
  const [activeTab, setActiveTab] = useState('overview')
  const { metrics, cluster, connected } = useWebSocket(API_BASE)

  return (
    <ApiContext.Provider value={API_BASE}>
      <div className="min-h-screen grid-bg">
        <Header connected={connected} metrics={metrics} />

        {/* Tab Navigation */}
        <nav className="border-b border-indigo-900/30 bg-gray-950/80 backdrop-blur-sm sticky top-0 z-40">
          <div className="max-w-[1800px] mx-auto px-4">
            <div className="flex gap-1 overflow-x-auto">
              {[
                { id: 'overview', label: 'Cluster Overview' },
                { id: 'nodes', label: 'Node Health' },
                { id: 'metrics', label: 'Metrics' },
                { id: 'raft', label: 'Raft Consensus' },
                { id: 'search', label: 'Vector Search' },
                { id: 'chaos', label: 'Chaos Testing' },
              ].map(tab => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`px-4 py-3 text-sm font-medium whitespace-nowrap transition-all border-b-2 ${
                    activeTab === tab.id
                      ? 'border-indigo-500 text-indigo-400'
                      : 'border-transparent text-gray-400 hover:text-gray-200 hover:border-gray-600'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
        </nav>

        {/* Main Content */}
        <main className="max-w-[1800px] mx-auto p-4">
          {activeTab === 'overview' && (
            <ClusterOverview metrics={metrics} cluster={cluster} />
          )}
          {activeTab === 'nodes' && (
            <NodeGrid cluster={cluster} />
          )}
          {activeTab === 'metrics' && (
            <MetricsCharts metrics={metrics} />
          )}
          {activeTab === 'raft' && (
            <RaftConsensus apiBase={API_BASE} />
          )}
          {activeTab === 'search' && (
            <VectorSearch apiBase={API_BASE} />
          )}
          {activeTab === 'chaos' && (
            <ChaosPanel cluster={cluster} apiBase={API_BASE} />
          )}

          {/* Event Log - always visible */}
          <EventLog events={cluster?.events || []} />
        </main>
      </div>
    </ApiContext.Provider>
  )
}
