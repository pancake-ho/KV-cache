"""ES endpoint for a synchronous QKV LoRA delta exchange."""
from ..protocol import MAX_BYTES, QKV_REQUEST
from ..rx.transport import receive_frame
from .transport import send_frame


class LoRADeltaClient:
    def __init__(self, peer, expected_sha256):
        self.peer = peer
        self.events = []
        fingerprint = bytearray(32)
        receive_frame(peer, [fingerprint], len(fingerprint))
        self.adapter_sha256 = fingerprint.hex()
        if self.adapter_sha256 != expected_sha256:
            raise ValueError("UD QKV fixture fingerprint mismatch")

    def exchange(self, layer, hidden, widths):
        import torch

        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.dtype != torch.bfloat16:
            raise ValueError("Expected batch-one BF16 activations")
        _, tokens, width = hidden.shape
        sizes = [tokens * out_width * 4 for out_width in widths]
        if not 0 < tokens * width * 2 <= MAX_BYTES or not 0 < sum(sizes) <= MAX_BYTES:
            raise ValueError("LoRA frame size out of bounds")
        host = hidden.detach().cpu().contiguous().view(torch.uint8).numpy()
        buffers = [bytearray(size) for size in sizes]
        self.peer.sendall(QKV_REQUEST.pack(layer, tokens, width))
        send_frame(self.peer, [host], host.nbytes)
        receive_frame(self.peer, buffers, sum(sizes))
        self.events.append((layer, host.nbytes, sum(sizes)))
        return tuple(torch.frombuffer(buf, dtype=torch.float32).reshape(1, tokens, w)
                     for buf, w in zip(buffers, widths, strict=True))
