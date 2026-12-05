"""
Raft Consensus Engine - Simulates the Raft protocol for leader election and log replication
Based on the Raft paper by Ongaro & Ousterhout
"""
import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


class RaftState(str, Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass
class LogEntry:
    term: int
    index: int
    command: str
    data: dict = field(default_factory=dict)
    committed: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class RaftNode:
    id: str
    state: RaftState = RaftState.FOLLOWER
    current_term: int = 0
    voted_for: Optional[str] = None
    log: List[LogEntry] = field(default_factory=list)
    commit_index: int = 0
    last_applied: int = 0
    # Leader state
    next_index: Dict[str, int] = field(default_factory=dict)
    match_index: Dict[str, int] = field(default_factory=dict)
    # Timing
    election_timeout: float = 0
    last_heartbeat: float = field(default_factory=time.time)
    votes_received: int = 0

    def to_dict(self):
        return {
            "id": self.id,
            "state": self.state.value,
            "current_term": self.current_term,
            "voted_for": self.voted_for,
            "log_length": len(self.log),
            "commit_index": self.commit_index,
            "last_applied": self.last_applied,
            "votes_received": self.votes_received,
            "last_heartbeat": self.last_heartbeat,
        }


class RaftCluster:
    """
    Simulates a Raft consensus cluster.
    Models leader election, log entries, and acknowledgments in memory.
    """

    def __init__(self, node_ids: List[str]):
        self.nodes: Dict[str, RaftNode] = {}
        self.leader_id: Optional[str] = None
        self.election_history: List[dict] = []
        self.log_entries: List[dict] = []
        self.partition_set: set = set()  # Nodes that are partitioned

        for nid in node_ids:
            node = RaftNode(id=nid)
            node.election_timeout = random.uniform(1.5, 3.0)
            self.nodes[nid] = node

        # Elect initial leader
        if node_ids:
            self._elect_leader(node_ids[0])

    def _elect_leader(self, node_id: str):
        """Force elect a leader"""
        node = self.nodes[node_id]
        node.current_term += 1
        node.state = RaftState.LEADER
        node.voted_for = node_id
        node.votes_received = len(self.nodes)

        # Demote old leader
        if self.leader_id and self.leader_id != node_id:
            self.nodes[self.leader_id].state = RaftState.FOLLOWER

        self.leader_id = node_id

        # Initialize leader state
        for nid in self.nodes:
            if nid != node_id:
                self.nodes[nid].state = RaftState.FOLLOWER
                node.next_index[nid] = len(node.log)
                node.match_index[nid] = 0

        self.election_history.append({
            "term": node.current_term,
            "leader": node_id,
            "timestamp": time.time(),
            "votes": len(self.nodes),
        })

    def request_vote(self, candidate_id: str) -> dict:
        """Simulate RequestVote RPC"""
        candidate = self.nodes.get(candidate_id)
        if not candidate:
            return {"error": "Unknown candidate"}

        candidate.current_term += 1
        candidate.state = RaftState.CANDIDATE
        candidate.voted_for = candidate_id
        candidate.votes_received = 1  # Vote for self

        votes_granted = 1
        for nid, node in self.nodes.items():
            if nid == candidate_id:
                continue
            if nid in self.partition_set:
                continue
            # Grant vote if candidate term is higher
            if candidate.current_term > node.current_term:
                node.voted_for = candidate_id
                node.current_term = candidate.current_term
                votes_granted += 1

        candidate.votes_received = votes_granted
        majority = len(self.nodes) // 2 + 1

        if votes_granted >= majority:
            self._elect_leader(candidate_id)
            return {
                "success": True,
                "term": candidate.current_term,
                "votes": votes_granted,
                "majority": majority,
                "new_leader": candidate_id,
            }
        else:
            candidate.state = RaftState.FOLLOWER
            return {
                "success": False,
                "term": candidate.current_term,
                "votes": votes_granted,
                "majority": majority,
            }

    def append_entries(self, command: str, data: dict = None) -> dict:
        """Simulate AppendEntries RPC (log replication)"""
        if not self.leader_id:
            return {"error": "No leader elected"}

        leader = self.nodes[self.leader_id]
        entry = LogEntry(
            term=leader.current_term,
            index=len(leader.log),
            command=command,
            data=data or {},
        )
        leader.log.append(entry)

        # Replicate to followers
        acks = 1  # Leader counts
        for nid, node in self.nodes.items():
            if nid == self.leader_id:
                continue
            if nid in self.partition_set:
                continue
            # Simulate successful replication
            node.log.append(entry)
            acks += 1
            leader.match_index[nid] = len(node.log) - 1

        majority = len(self.nodes) // 2 + 1
        committed = acks >= majority

        if committed:
            entry.committed = True
            leader.commit_index = entry.index

        log_record = {
            "term": entry.term,
            "index": entry.index,
            "command": command,
            "acks": acks,
            "committed": committed,
            "timestamp": time.time(),
        }
        self.log_entries.append(log_record)
        if len(self.log_entries) > 50:
            self.log_entries = self.log_entries[-50:]

        return log_record

    def partition_node(self, node_id: str) -> dict:
        """Simulate network partition"""
        if node_id not in self.nodes:
            return {"error": "Unknown node"}

        self.partition_set.add(node_id)
        node = self.nodes[node_id]

        # If partitioned node is leader, trigger election
        if node_id == self.leader_id:
            node.state = RaftState.FOLLOWER
            # Pick new leader from majority
            candidates = [nid for nid in self.nodes if nid not in self.partition_set]
            if candidates:
                self._elect_leader(candidates[0])

        return {
            "status": "partitioned",
            "node_id": node_id,
            "was_leader": node_id == self.leader_id,
            "new_leader": self.leader_id,
        }

    def heal_partition(self, node_id: str) -> dict:
        """Heal network partition"""
        if node_id in self.partition_set:
            self.partition_set.remove(node_id)
            # Sync node with leader
            if self.leader_id:
                leader = self.nodes[self.leader_id]
                node = self.nodes[node_id]
                node.current_term = leader.current_term
                node.log = leader.log.copy()
                node.commit_index = leader.commit_index
                node.state = RaftState.FOLLOWER
            return {"status": "healed", "node_id": node_id}
        return {"error": "Node not partitioned"}

    def get_state(self) -> dict:
        return {
            "leader_id": self.leader_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "partitioned_nodes": list(self.partition_set),
            "election_history": self.election_history[-10:],
            "recent_logs": self.log_entries[-20:],
            "cluster_term": max(n.current_term for n in self.nodes.values()) if self.nodes else 0,
        }
