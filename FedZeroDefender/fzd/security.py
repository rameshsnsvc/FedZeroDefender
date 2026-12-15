"""In-process research transport. Only the audit role holds a Paillier secret."""

import numpy as np
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from hashlib import sha256
import secrets, math
from dataclasses import dataclass
from scipy.special import gammaln, logsumexp


def epsilon(q, steps, z, rounds, delta=1e-5, stats=200, hist_noise=np.inf):
    # Integer-order Poisson sampled Gaussian RDP; classical RDP to DP bound.
    values = []
    for a in range(2, 129):
        i = np.arange(a + 1, dtype=float)
        if q >= 1:
            rdp = a / (2 * z * z)
        else:
            weights = (
                gammaln(a + 1)
                - gammaln(i + 1)
                - gammaln(a - i + 1)
                + i * np.log(q)
                + (a - i) * np.log1p(-q)
            )
            rdp = logsumexp(weights + (i * i - i) / (2 * z * z)) / (a - 1)
        values.append(
            steps * rdp
            + a / (2 * hist_noise**2)
            + rounds * a / (2 * stats**2)
            - np.log(delta) / (a - 1)
        )
    return float(min(values))


S = 65536
OFFSET = 2**19
MASK = 2**40 - 1


def encode(x):
    v = np.rint(np.asarray(x, dtype=float) * S) + OFFSET
    if not np.all((v >= 0) & (v < 2**20)):
        raise ValueError("Fixed point overflow")
    return [
        sum(int(t) << (40 * j) for j, t in enumerate(v[i : i + 51]))
        for i in range(0, len(x), 51)
    ]


def decode(numbers, n, total=1):
    return np.array(
        [
            (((a >> (40 * j)) & MASK) / total - OFFSET) / S
            for a in numbers
            for j in range(51)
        ][:n],
        dtype=np.float64,
    )


@dataclass
class Packet:
    client: int
    round: int
    nonce: bytes
    payload: list
    signature: bytes

    def digest(self):
        h = sha256(
            self.client.to_bytes(4, "big") + self.round.to_bytes(8, "big") + self.nonce
        )
        for a in self.payload:
            h.update(int(a).to_bytes(512, "big"))
        return h.digest()


class Client:
    def __init__(self, i):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.i = i

    def upload(self, pub, t, x):
        packet = Packet(
            self.i,
            t,
            secrets.token_bytes(16),
            [pub.raw_encrypt(a) for a in encode(x)],
            b"",
        )
        packet.signature = self.key.sign(packet.digest(), ec.ECDSA(hashes.SHA256()))
        return packet


class Verifier:
    def __init__(self, registry):
        self.registry = registry
        self.seen = set()
        self.nonces = set()

    def verify(self, p, t):
        k = (p.client, t)
        if (
            p.round != t
            or k in self.seen
            or p.nonce in self.nonces
            or p.client not in self.registry
        ):
            raise ValueError("Invalid or duplicate submission")
        self.registry[p.client].verify(
            p.signature, p.digest(), ec.ECDSA(hashes.SHA256())
        )
        self.seen.add(k)
        self.nonces.add(p.nonce)


class Audit(Verifier):
    def __init__(self, registry):
        super().__init__(registry)
        from phe import paillier

        self.public, self._private = paillier.generate_paillier_keypair(n_length=2048)

    def read(self, values, n, total=1):
        if len(values) != math.ceil(n / 51):
            raise ValueError("Wrong payload length")
        return decode([self._private.raw_decrypt(x) for x in values], n, total)


class Server(Verifier):
    def combine(self, pub, packets, weights):
        w = np.rint(np.asarray(weights) * S).astype(int)
        if min(w) < 0 or not 0 < sum(w) < 2**17 or len(w) != len(packets):
            raise ValueError("Invalid weights")

        def column(col):
            v = 1
            for a, b in zip(col, w):
                if b:
                    v = v * pow(int(a), int(b), pub.nsquare) % pub.nsquare
            return v

        return [
            column(col) for col in zip(*(p.payload for p in packets), strict=True)
        ], int(sum(w))


def setup(k):
    clients = [Client(i) for i in range(k)]
    keys = {i: a.key.public_key() for i, a in enumerate(clients)}
    return clients, Server(keys), Audit(keys)
