# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""Wire types of the EPC V2 control plane.

The Front Router (connex.front_router) and its client (connex.epc_client)
both use these: route state, event types, transport capabilities, the
logical endpoint ID, route entries and events. They live here so that the
client does not import the server and the two cannot drift apart.

``RouteEntry`` is the router's authoritative record; the client decodes the
same record from the full or the compact wire form (``RouteEntry.from_dict``)
and reads ``group_size`` from either.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

logger = logging.getLogger(__name__)


def env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back to ``default``."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, raw)
        return default


class RouteState(IntEnum):
    """State of a route entry."""
    UNKNOWN = 0
    ACTIVE = 1
    DRAINING = 2
    MIGRATING = 3
    UNHEALTHY = 4
    

class EventType(IntEnum):
    """Types of control plane events."""
    ENDPOINT_REGISTERED = 0
    ENDPOINT_DEREGISTERED = 1
    ENDPOINT_UNHEALTHY = 2
    EPOCH_BUMPED = 3
    PREPARE_MIGRATION = 4
    SHADOW_READY = 5
    CUTOVER_START = 6
    CUTOVER_COMPLETE = 7
    MIGRATION_FAILED = 8
    ROUTE_UPDATED = 9


class TransportCapability(IntEnum):
    """Transport capabilities of an endpoint."""
    ZEROMQ = 0
    UCX_TCP = 1
    UCX_RDMA = 2
    GPU_DIRECT = 3
    MOONCAKE_TE = 4


@dataclass
class LogicalEndpointID:
    """Logical Endpoint Identifier - stable identity across migrations."""
    model_name: str
    stage_idx: int
    shard_idx: int = 0
    replica_idx: int = 0
    
    def to_key(self) -> str:
        return f"{self.model_name}:{self.stage_idx}:{self.shard_idx}:{self.replica_idx}"
    
    @classmethod
    def from_key(cls, key: str) -> LogicalEndpointID:
        parts = key.split(":")
        return cls(
            model_name=parts[0],
            stage_idx=int(parts[1]),
            shard_idx=int(parts[2]) if len(parts) > 2 else 0,
            replica_idx=int(parts[3]) if len(parts) > 3 else 0,
        )
    
    def to_dict(self) -> dict[str, Any]:
        # Same dict as dataclasses.asdict (field order included), without its
        # recursive deep copy: this runs for every route of a reply.
        return {"model_name": self.model_name, "stage_idx": self.stage_idx,
                "shard_idx": self.shard_idx, "replica_idx": self.replica_idx}
    
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LogicalEndpointID:
        return cls(**d)


_UNSET = object()


def _json_number(x: Any) -> str:
    """Encode a number exactly as json.dumps would (repr for finite floats)."""
    if type(x) is float and x - x == 0.0:
        return float.__repr__(x)
    return json.dumps(x)



@dataclass
class RouteEntry:
    """A route entry in the global route table."""
    lid: LogicalEndpointID
    addresses: list[str]
    capabilities: list[TransportCapability]
    epoch: int
    state: RouteState = RouteState.ACTIVE
    last_heartbeat: float = field(default_factory=time.time)
    registered_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "lid": self.lid.to_dict(),
            "addresses": self.addresses,
            "capabilities": [int(c) for c in self.capabilities],
            "epoch": self.epoch,
            "state": int(self.state),
            "last_heartbeat": self.last_heartbeat,
            "registered_at": self.registered_at,
            "metadata": self.metadata,
        }
    
    def to_compact_dict(self) -> dict[str, Any]:
        """Only the fields data-plane clients need (no timestamps/metadata)."""
        d = {
            "lid": self.lid.to_dict(),
            "addresses": list(self.addresses),
            "capabilities": [int(c) for c in self.capabilities],
            "epoch": self.epoch,
            "state": int(self.state),
        }
        if self.group_size > 1:
            d["group_size"] = self.group_size
        return d

    # -- cached JSON fragments -------------------------------------------
    # A register reply carries the model's whole route table, and encoding
    # thousands of routes from scratch (to_dict + json.dumps) took tens of
    # milliseconds on the single API thread that also serves heartbeats.
    # Each route keeps its encoded form and drops it when a field it encodes
    # is assigned (__setattr__ below); the owning RouteManager is told too, so
    # it can drop its cached per-model table. This relies on fields being
    # rebound, never edited in place: write route.metadata = {...}, not
    # route.metadata[k] = v (all code in this module does).
    # last_heartbeat changes on every heartbeat and is not in the compact
    # form, so assigning it invalidates nothing; the full form is cached as
    # the text before and after it and the timestamp is formatted per use.

    def __setattr__(self, name: str, value: Any):
        d = self.__dict__
        changed = False
        if name in _ROUTE_ENCODED_FIELDS:
            old = d.get(name, _UNSET)
            # equal values of another type (1 vs 1.0) encode differently
            changed = old is not value and (type(old) is not type(value) or old != value)
        object.__setattr__(self, name, value)
        if changed:
            # Re-registration rebinds addresses/epoch/state to equal values;
            # only a real change drops the cached forms.
            d.pop("_wire", None)
            d.pop("_wire_full", None)
            cb = d.get("_on_change")
            if cb is not None:
                cb(self)

    def _wire_cache(self) -> tuple:
        c = self.__dict__.get("_wire")
        if c is None:
            d = self.to_dict()
            head = {k: d[k] for k in ("lid", "addresses", "capabilities", "epoch", "state")}
            # json.dumps(dict) text up to the last_heartbeat value and after it;
            # head + number + tail is byte-identical to json.dumps(to_dict()).
            full_head = json.dumps(head)[:-1] + ', "last_heartbeat": '
            full_tail = (', "registered_at": ' + _json_number(d["registered_at"])
                         + ', "metadata": ' + json.dumps(d["metadata"]) + "}")
            c = (full_head, full_tail, json.dumps(self.to_compact_dict()))
            self.__dict__["_wire"] = c
        return c

    def to_json(self) -> str:
        """json.dumps(self.to_dict()), from cached fragments.

        The finished text is kept with the heartbeat time it was made for, so
        routes that have not heartbeated since the last reply cost a lookup.
        """
        hb = self.last_heartbeat
        f = self.__dict__.get("_wire_full")
        if f is not None and f[0] is hb:
            return f[1]
        c = self._wire_cache()
        text = c[0] + _json_number(hb) + c[1]
        self.__dict__["_wire_full"] = (hb, text)
        return text

    def to_compact_json(self) -> str:
        """json.dumps(self.to_compact_dict()), cached."""
        return self._wire_cache()[2]

    @property
    def group_size(self) -> int:
        """Shards in this endpoint's group (1: not grouped). A group, e.g. the
        tensor-parallel ranks of one instance, is one endpoint: it is usable
        only with all shards active and fails or leaves as a whole."""
        return int(self.metadata.get("group_size", 1) or 1)
    
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RouteEntry:
        return cls(
            lid=LogicalEndpointID.from_dict(d["lid"]),
            addresses=d["addresses"],
            capabilities=[TransportCapability(c) for c in d["capabilities"]],
            epoch=d["epoch"],
            state=RouteState(d.get("state", RouteState.ACTIVE)),
            last_heartbeat=d.get("last_heartbeat", time.time()),
            registered_at=d.get("registered_at", time.time()),
            metadata=_route_metadata(d),
        )


def _route_metadata(d: dict[str, Any]) -> dict[str, Any]:
    """A route dict's metadata, with the compact form's top-level
    ``group_size`` (which carries no metadata) folded in."""
    meta = d.get("metadata", {})
    gsize = d.get("group_size")
    if gsize and int(gsize) != int((meta or {}).get("group_size", 1) or 1):
        meta = {**(meta or {}), "group_size": int(gsize)}
    return meta


# Fields that appear in a route's encoded forms (all but last_heartbeat).
_ROUTE_ENCODED_FIELDS = frozenset(
    f for f in RouteEntry.__dataclass_fields__ if f != "last_heartbeat")


@dataclass
class Event:
    """Control plane event for distribution."""
    type: EventType
    epoch: int
    payload: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    source_lid: str | None = None
    # Monotonic per-router publish sequence number (assigned by EventBus).
    # Additive wire field: old clients ignore it, new clients use it to
    # detect missed PUB/SUB messages and fall back to a full refresh.
    seq: int | None = None
    # Client-side only, never serialized: set by EPCV2Client when its local
    # route cache already reflects this event (applied incrementally or
    # covered by a refresh), so built-in handlers can skip the legacy full
    # refresh_routes().
    cache_synced: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        d = {
            "type": int(self.type),
            "epoch": self.epoch,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "source_lid": self.source_lid,
        }
        if self.seq is not None:
            d["seq"] = self.seq
        return d
    
    def serialize(self) -> bytes:
        return json.dumps(self.to_dict()).encode("utf-8")
    
    @classmethod
    def deserialize(cls, data: bytes) -> Event:
        d = json.loads(data.decode("utf-8"))
        return cls(
            type=EventType(d["type"]),
            epoch=d["epoch"],
            payload=d["payload"],
            timestamp=d.get("timestamp", time.time()),
            source_lid=d.get("source_lid"),
            seq=d.get("seq"),
        )

