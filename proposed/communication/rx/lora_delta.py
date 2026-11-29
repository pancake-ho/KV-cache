"""UD process. Own the FP32 LoRA weights and return QKV deltas."""
import socket
import sys

from ...src.models.split_lora import KEY, QKV, read_qkv_fixture
from ...validation.config import MULTI_USER_ADAPTERS
from .. import config
from ..protocol import MAX_BYTES, QKV_REQUEST
from ..tx.transport import connect_to_es, send_frame
from .transport import read_into, receive_frame


def run(adapter, port):
    with connect_to_es(config.ES_IP, config.UD_IP, port) as peer:
        peer.settimeout(config.SOCKET_TIMEOUT)
        peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        serve(peer, adapter)


def serve(peer, adapter):
    import torch
    from torch.nn.functional import linear

    torch.set_num_threads(2)
    model, _, directory = MULTI_USER_ADAPTERS[adapter]
    cfg, checkpoint, fingerprint = read_qkv_fixture(directory, model)
    scale = cfg["lora_alpha"] / cfg["r"]
    weights = {KEY.search(key).groups(): tensor.float() for key, tensor in checkpoint.items()}
    del checkpoint
    fingerprint_bytes = bytes.fromhex(fingerprint)
    send_frame(peer, [fingerprint_bytes], len(fingerprint_bytes))
    with torch.inference_mode():
        while True:
            peer.settimeout(None)
            first = peer.recv(1)
            if not first:
                break
            peer.settimeout(config.SOCKET_TIMEOUT)
            header = bytearray(first) + bytearray(QKV_REQUEST.size - 1)
            read_into(peer, memoryview(header)[1:])
            layer, tokens, width = QKV_REQUEST.unpack(header)
            matrices = [(weights[str(layer), p, "A"], weights[str(layer), p, "B"])
                        for p in QKV]
            hidden_size = tokens * width * 2
            delta_size = tokens * sum(b.shape[0] for _, b in matrices) * 4
            if (any(a.shape[1] != width for a, _ in matrices)
                    or not 0 < hidden_size <= MAX_BYTES or not 0 < delta_size <= MAX_BYTES):
                raise ValueError("Invalid LoRA activation shape")
            buffer = bytearray(hidden_size)
            receive_frame(peer, [buffer], hidden_size)
            hidden = torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(tokens, width).float()
            chunks = [(linear(linear(hidden, a), b) * scale).contiguous().view(torch.uint8).numpy()
                      for a, b in matrices]
            send_frame(peer, chunks, delta_size)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
