"""Receive one packed or raw KV object per upload and stage it on the ES GPU."""

import json
from pathlib import Path
import socket
import sys
from time import perf_counter

from .. import config
from ..protocol import HEADER, MAX_BYTES
from ..tx.transport import send_frame
from .transport import read_into, receive_frame

CONTROL_LIMIT = 64 << 10


def read_control(peer):
    prefix = bytearray(HEADER.size)
    read_into(peer, prefix)
    (size,) = HEADER.unpack(prefix)
    if size > CONTROL_LIMIT:
        raise ValueError(f"Invalid KV upload control frame size {size}")
    payload = bytearray(size)
    read_into(peer, payload)
    return json.loads(payload)


def send_control(peer, message):
    data = json.dumps(message).encode()
    send_frame(peer, [data], len(data))


def serve(peer, device):
    import torch

    while (header := read_control(peer)) is not None:
        sizes = header["chunk_bytes"]
        if not sizes or any(type(n) is not int or n < 1 for n in sizes) or sum(sizes) > MAX_BYTES:
            raise ValueError("Invalid KV payload layout")
        buffers = [bytearray(n) for n in sizes]
        send_control(peer, {"ready": True})
        started = perf_counter()
        receive_frame(peer, buffers, sum(sizes))
        receive_ms = (perf_counter() - started) * 1000
        # Let the sender measure delivery independently of ES GPU staging.
        send_control(peer, {"received_bytes": sum(sizes), "receive_ms": receive_ms})
        started = perf_counter()
        staged = [torch.frombuffer(buffer, dtype=torch.uint8).to(device) for buffer in buffers]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        gpu_stage_ms = (perf_counter() - started) * 1000
        send_control(peer, {"staged_bytes": sum(t.numel() for t in staged), "gpu_stage_ms": gpu_stage_ms})
        del buffers, staged


def main(output):
    import torch

    if not output.is_dir():
        raise ValueError(f"Output directory missing: {output}")
    device = torch.device("cuda:0")
    torch.empty(1, device=device)
    with socket.create_server((config.ES_IP, config.PORT)) as listener:
        listener.settimeout(600)
        peer, address = listener.accept()
        with peer:
            if address[0] != config.UD_IP:
                raise ValueError(f"Unexpected UD peer {address[0]}")
            peer.settimeout(config.SOCKET_TIMEOUT)
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            serve(peer, device)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
