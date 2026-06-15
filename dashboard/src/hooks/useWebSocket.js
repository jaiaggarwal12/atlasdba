import { useState, useEffect, useRef, useCallback } from 'react'

/**
 * WebSocket hook for real-time metrics and cluster state.
 * Falls back to REST polling if WebSocket is unavailable.
 */
export default function useWebSocket(apiBase) {
  const [metrics, setMetrics] = useState(null)
  const [cluster, setCluster] = useState(null)
  const [connected, setConnected] = useState(false)
  const metricsWs = useRef(null)
  const clusterWs = useRef(null)
  const reconnectTimer = useRef(null)
  const pollTimer = useRef(null)

  const wsBase = apiBase.replace('http', 'ws')

  const connectWebSockets = useCallback(() => {
    // Metrics WebSocket
    try {
      metricsWs.current = new WebSocket(`${wsBase}/ws/metrics`)
      metricsWs.current.onopen = () => setConnected(true)
      metricsWs.current.onmessage = (e) => {
        try {
          setMetrics(JSON.parse(e.data))
        } catch (err) {
          console.error('Failed to parse metrics:', err)
        }
      }
      metricsWs.current.onclose = () => {
        setConnected(false)
        // Fallback to polling
        startPolling()
        // Try reconnect after 5s
        reconnectTimer.current = setTimeout(connectWebSockets, 5000)
      }
      metricsWs.current.onerror = () => {
        metricsWs.current?.close()
      }
    } catch (e) {
      startPolling()
    }

    // Cluster WebSocket
    try {
      clusterWs.current = new WebSocket(`${wsBase}/ws/cluster`)
      clusterWs.current.onmessage = (e) => {
        try {
          setCluster(JSON.parse(e.data))
        } catch (err) {
          console.error('Failed to parse cluster:', err)
        }
      }
    } catch (e) {
      // Will use polling fallback
    }
  }, [wsBase])

  const startPolling = useCallback(() => {
    if (pollTimer.current) return

    const poll = async () => {
      try {
        const [metricsRes, clusterRes] = await Promise.all([
          fetch(`${apiBase}/api/metrics/current`),
          fetch(`${apiBase}/api/cluster/state`),
        ])
        if (metricsRes.ok) {
          setMetrics(await metricsRes.json())
          setConnected(true)
        }
        if (clusterRes.ok) {
          setCluster(await clusterRes.json())
        }
      } catch (e) {
        setConnected(false)
      }
    }

    poll()
    pollTimer.current = setInterval(poll, 2000)
  }, [apiBase])

  useEffect(() => {
    connectWebSockets()

    return () => {
      metricsWs.current?.close()
      clusterWs.current?.close()
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      if (pollTimer.current) clearInterval(pollTimer.current)
    }
  }, [connectWebSockets])

  return { metrics, cluster, connected }
}
