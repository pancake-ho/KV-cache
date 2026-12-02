"""Build the veth link inside the private namespaces opened by the Slurm script."""

import os
import subprocess

from . import config, launcher


def _run(*command):
    subprocess.run(command, check=True)


def _shape_kv_uplink(device):
    tc = ("ip", "netns", "exec", config.UD_NAMESPACE, "tc")
    # Band 2 is the default. Only TCP to the KV receiver's port is rate-limited.
    _run(*tc, "qdisc", "replace", "dev", device, "root", "handle", "1:", "prio",
         "bands", "2", "priomap", *(["1"] * 16))
    for band, handle, rate in (("1", "10:", ("rate", config.KV_REUSE_RATE)), ("2", "20:", ())):
        _run(*tc, "qdisc", "replace", "dev", device, "parent", f"1:{band}", "handle", handle,
             "netem", "delay", config.NETEM_DELAY, *rate)
    _run(*tc, "filter", "add", "dev", device, "parent", "1:", "protocol", "ip", "prio", "1",
         "u32", "match", "ip", "protocol", "6", "0xff",
         "match", "ip", "dst", f"{config.ES_IP}/32",
         "match", "ip", "dport", str(config.KV_REUSE_PORT), "0xffff", "flowid", "1:1")


def run():
    uplink_rate = os.environ.get("KV_UPLINK_RATE")
    if uplink_rate not in (None, "50mbit", "100mbit", "300mbit"):
        raise ValueError("Expected KV_UPLINK_RATE of 50mbit, 100mbit, or 300mbit")
    if config.PAPER_UPLOAD_REUSE and uplink_rate is not None:
        raise ValueError("The integrated profile configures its own KV upload limit")
    endpoints = (
        (config.ES_NAMESPACE, "ves", config.ES_IP),
        (config.UD_NAMESPACE, "vud", config.UD_IP),
    )

    _run("mount", "-t", "tmpfs", "tmpfs", "/run")
    _run("mkdir", "-p", "/run/netns")
    for namespace, _, _ in endpoints:
        _run("ip", "netns", "add", namespace)
    _run("ip", "link", "add", "ves", "type", "veth", "peer", "name", "vud")

    for namespace, device, address in endpoints:
        rate = config.NETEM_RATE
        if uplink_rate is not None:
            rate = uplink_rate if namespace == config.UD_NAMESPACE else None
        rate_args = [] if rate is None else ["rate", rate]
        _run("ip", "link", "set", device, "netns", namespace)
        _run(
            "ip", "-n", namespace, "addr", "add",
            f"{address}/{config.VETH_PREFIX_LENGTH}", "dev", device,
        )
        _run("ip", "-n", namespace, "link", "set", device, "up")
        _run("ip", "-n", namespace, "link", "set", "lo", "up")
        if config.PAPER_UPLOAD_REUSE and namespace == config.UD_NAMESPACE:
            _shape_kv_uplink(device)
            continue
        _run(
            "ip", "netns", "exec", namespace, "tc", "qdisc", "replace",
            "dev", device, "root", "netem", "delay", config.NETEM_DELAY,
            *rate_args,
        )

    if uplink_rate is None:
        launcher.main()
    else:
        from . import kv_uplink
        kv_uplink.main()
