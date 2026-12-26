# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""Host network helpers shared by the PD, RL and PP data planes.

* :func:`rdma_present`, :func:`ucx_net_devices_for_ip`: whether an RDMA
  device is usable here, and which UCX_NET_DEVICES to pin for an address;
* :func:`local_ip`: the address an endpoint advertises, from environment
  variables, then discovery probes, then a fallback. Callers differ in which
  variables and probes they use (see :data:`PROBE_*` and the callers in
  connex.pp.transports, connex.adapters.vllm.pp.link, connex.rl.transport);
* :func:`normalize_backend`: the spelling aliases of data-plane backend
  names (CONNEX_PP_BACKEND, CONNEX_PD_BACKEND).

Nothing here imports torch, vLLM or connex_rs at module level.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Callable, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# RDMA devices and UCX_NET_DEVICES
# ---------------------------------------------------------------------------


def rdma_present(sysfs: str = "/sys/class/infiniband", dev: str = "/dev/infiniband") -> bool:
    """An RDMA device is usable: listed in sysfs (visible in containers
    too) and its uverbs node is present and accessible (needs the device
    passed into the container)."""
    try:
        if not any(not d.startswith(".") for d in os.listdir(sysfs)):
            return False
        return any(d.startswith("uverbs") and os.access(os.path.join(dev, d), os.R_OK | os.W_OK)
                   for d in os.listdir(dev))
    except OSError:
        return False


def if_ipv4(ifname: str) -> str | None:
    """The IPv4 address of interface ``ifname`` (SIOCGIFADDR), or None."""
    import fcntl
    import socket
    import struct as _st

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            r = fcntl.ioctl(s.fileno(), 0x8915,  # SIOCGIFADDR
                            _st.pack("256s", ifname[:15].encode()))
        return socket.inet_ntoa(r[20:24])
    except OSError:
        return None


def iface_of(ip: str) -> str | None:
    """The network interface that carries ``ip`` ("lo" for loopback)."""
    import socket

    try:
        if ipaddress.ip_address(ip).is_loopback:
            return "lo"
    except ValueError:
        return None
    try:
        names = [n for _, n in socket.if_nameindex()]
    except OSError:
        return None
    return next((n for n in names if if_ipv4(n) == ip), None)


def ucx_net_devices_for_ip(ip: str, sysfs: str = "/sys/class/infiniband",
                           iface_of=iface_of) -> str | None:
    """UCX_NET_DEVICES for an endpoint listening on ``ip``: "<rdma dev>:1,<netdev>"
    for the RDMA device whose network interface has address ``ip``; with a
    single RDMA device and ``ip`` on another interface (loopback, a pod or
    bridge network), that device plus the interface carrying ``ip``. None
    without RDMA or when ``ip`` is on no local interface. The interface that
    carries ``ip`` must be listed: UCX's connection manager only uses listed
    devices, and without it every connect fails with "Destination is
    unreachable"."""
    try:
        devs = sorted(os.listdir(sysfs))
    except OSError:
        return None
    for d in devs:
        try:
            nets = sorted(os.listdir(os.path.join(sysfs, d, "device", "net")))
        except OSError:
            nets = []
        for n in nets:
            if if_ipv4(n) == ip:
                return f"{d}:1,{n}"
    if len(devs) == 1:
        own = iface_of(ip)
        if own:
            return f"{devs[0]}:1,{own}"
    return None


# ---------------------------------------------------------------------------
# Local IP discovery
# ---------------------------------------------------------------------------

Probe = Callable[[], str | None]


def probe_net1() -> str | None:
    """IPv4 of interface net1 (the Multus secondary network), via netifaces."""
    try:
        import netifaces

        if "net1" in netifaces.interfaces():
            addrs = netifaces.ifaddresses("net1")
            if netifaces.AF_INET in addrs:
                return addrs[netifaces.AF_INET][0]["addr"]
    except Exception:  # noqa: BLE001
        return None
    return None


def probe_ib() -> str | None:
    """First IPv4 address on an InfiniBand (ib*) interface, from `ip addr`."""
    import subprocess

    try:
        out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True,
                             timeout=2, check=False).stdout
        for line in out.splitlines():
            f = line.split()
            if len(f) > 3 and f[1].startswith("ib"):
                return f[3].split("/")[0]
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def probe_hostname() -> str | None:
    """The address the host name resolves to."""
    import socket

    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return None


def probe_vllm() -> str | None:
    """vLLM's own choice (vllm.utils.network_utils.get_ip; honours VLLM_HOST_IP)."""
    try:
        from vllm.utils.network_utils import get_ip

        return get_ip()
    except Exception:  # noqa: BLE001
        return None


# The per-caller discovery orders. They differ on purpose (each matches the
# environment its caller was deployed in) and are kept as they were.
# PP fork path (connex.pp.transports): env, net1, else the front router host.
ENV_PP = ("CONNEX_HOST_IP", "VLLM_HOST_IP")
PROBE_PP: Sequence[Probe] = (probe_net1,)
# Upstream vLLM PP adapter (connex.adapters.vllm.pp.link): env, vLLM, loopback.
ENV_VLLM_PP = ("CONNEX_RS_LOCAL_IP", "CONNEX_HOST_IP", "VLLM_HOST_IP")
PROBE_VLLM_PP: Sequence[Probe] = (probe_vllm,)
# RL weight sync (connex.rl.transport): env, ib*, host name, loopback.
ENV_RL = ("CONNEX_ADVERTISE_IP",)
PROBE_RL: Sequence[Probe] = (probe_ib, probe_hostname)


def local_ip(env: Iterable[str] = (), probes: Iterable[Probe] = (),
             default: str | None = "127.0.0.1") -> str | None:
    """The first non-empty of the environment variables ``env`` (in order),
    else the first probe that returns an address, else ``default``."""
    for name in env:
        v = os.environ.get(name)
        if v:
            return v
    for p in probes:
        v = p()
        if v:
            return v
    return default


# ---------------------------------------------------------------------------
# Backend names
# ---------------------------------------------------------------------------

# Spellings of the connex-rs backend accepted by every backend variable.
CONNEXRS_ALIASES: Mapping[str, str] = {
    "connexrs": "connex-rs", "connex_rs": "connex-rs", "rs": "connex-rs"}
# Extra spellings of the ZeroMQ-only backend (CONNEX_PP_BACKEND only; PD has
# no ZeroMQ data plane).
ZMQ_ALIASES: Mapping[str, str] = {"none": "zmq", "zeromq": "zmq"}


def normalize_backend(name: str | None, default: str = "auto",
                      aliases: Mapping[str, str] = CONNEXRS_ALIASES) -> str:
    """``name`` stripped, lower-cased and de-aliased; empty -> ``default``."""
    b = (name or default).strip().lower()
    return aliases.get(b, b)
