#!/usr/bin/env python3
"""
EP8+DPA Disaggregation Simulation — Full 8×8 Cross-Subnet RDMA Validation.

Simulates the connection topology of InferenceX 2P1D EP8+DPA:
- 8 prefill DP ranks on node A (8 GPUs, 8 different NICs/subnets)
- 8 decode DP ranks on node B (8 GPUs, 8 different NICs/subnets)
- 64 QP connections: each prefill rank connects to ALL decode ranks
- Each connection exercises SearchBySubnet for cross-subnet NIC selection
- Burst transfer pattern: send N_LAYERS chunks to all 8 peers, wait, repeat

Compared to stress_test.py (diagonal 1:1 connections), this test validates:
  1. All 8 prefill NICs (not just GPU 0's NIC)
  2. Full 64-QP mesh (not just 8 diagonal QPs)
  3. Concurrent transfers across all 8 subnets
  4. Session pre-warming with N_LAYERS × 8 peers
  5. Burst write pattern matching real KV cache transfer

Usage: launched by test_ep8dpa_sim.sh wrapper, or manually:
  Node A (prefill):
    WORLD_SIZE=2 RANK=0 MASTER_ADDR=<IP_A> MASTER_PORT=29500 \
    GLOO_SOCKET_IFNAME=<iface> \
    python3 -m tests.python.io.ep8dpa_sim --host <IP_A> [options]

  Node B (decode):
    WORLD_SIZE=2 RANK=1 MASTER_ADDR=<IP_A> MASTER_PORT=29500 \
    GLOO_SOCKET_IFNAME=<iface> \
    python3 -m tests.python.io.ep8dpa_sim --host <IP_B> [options]
"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from tests.python.utils import get_free_port, TorchDistContext
from mori.io import (
    IOEngineConfig,
    BackendType,
    IOEngine,
    EngineDesc,
    MemoryDesc,
    RdmaBackendConfig,
    set_log_level,
)


def send_bytes(b: bytes, dst: int):
    t = torch.ByteTensor(list(b))
    length_tensor = torch.IntTensor([t.numel()])
    dist.send(length_tensor, dst=dst)
    dist.send(t, dst=dst)


def recv_bytes(src: int) -> bytes:
    length_tensor = torch.IntTensor([0])
    dist.recv(length_tensor, src=src)
    length = length_tensor.item()
    t = torch.ByteTensor(length)
    dist.recv(t, src=src)
    return bytes(t.tolist())


class EP8DPASim:
    def __init__(self, host, port, local_rank, node_rank, num_dev,
                 num_layers, layer_size, num_rounds, log_level):
        self.host = host
        self.port = port
        self.local_rank = local_rank
        self.node_rank = node_rank
        self.num_dev = num_dev
        self.num_layers = num_layers
        self.layer_size = layer_size
        self.num_rounds = num_rounds

        self.is_prefill = (node_rank == 0)
        self.global_rank = local_rank + node_rank * num_dev
        self.world_size = 2 * num_dev
        self.role_tag = f"{'P' if self.is_prefill else 'D'}-{self.local_rank}"

        self.device = torch.device("cuda", local_rank)
        set_log_level(log_level)

    def _peer_ranks(self):
        if self.is_prefill:
            return list(range(self.num_dev, 2 * self.num_dev))
        return list(range(0, self.num_dev))

    def initialize(self):
        io_cfg = IOEngineConfig(host=self.host, port=self.port)
        self.engine = IOEngine(key=self.role_tag, config=io_cfg)

        rdma_cfg = RdmaBackendConfig(
            qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1,
        )
        self.engine.create_backend(BackendType.RDMA, rdma_cfg)

        my_desc_bytes = self.engine.get_engine_desc().pack()
        peers = self._peer_ranks()

        # Engine descriptor exchange: send first, then recv (prefill→decode order)
        if self.is_prefill:
            for p in peers:
                send_bytes(my_desc_bytes, p)
            for p in peers:
                desc = EngineDesc.unpack(recv_bytes(p))
                self.engine.register_remote_engine(desc)
        else:
            for p in peers:
                desc = EngineDesc.unpack(recv_bytes(p))
                self.engine.register_remote_engine(desc)
            for p in peers:
                send_bytes(my_desc_bytes, p)

        # Allocate GPU buffer: num_layers × layer_size bytes (float8 = 1 byte/elem)
        total_elems = self.num_layers * self.layer_size
        self.tensor = torch.randn(total_elems).to(
            self.device, dtype=torch.float8_e4m3fnuz
        )

        # Register one MemoryDesc per layer
        self.layer_mems = []
        for l in range(self.num_layers):
            off = l * self.layer_size
            layer_t = self.tensor[off : off + self.layer_size]
            mem = self.engine.register_torch_tensor(layer_t)
            self.layer_mems.append(mem)

        # Memory descriptor exchange: decode sends to all prefill, prefill receives
        if self.is_prefill:
            self.peer_layer_mems = {}
            for p in peers:
                descs = []
                for l in range(self.num_layers):
                    descs.append(MemoryDesc.unpack(recv_bytes(p)))
                self.peer_layer_mems[p] = descs
            for p in peers:
                for l in range(self.num_layers):
                    send_bytes(self.layer_mems[l].pack(), p)
        else:
            for p in peers:
                for l in range(self.num_layers):
                    send_bytes(self.layer_mems[l].pack(), p)
            self.peer_layer_mems = {}
            for p in peers:
                descs = []
                for l in range(self.num_layers):
                    descs.append(MemoryDesc.unpack(recv_bytes(p)))
                self.peer_layer_mems[p] = descs

        # Session pre-warming (prefill only — matches mori_patches.py prewarm)
        if self.is_prefill:
            self.sessions = {}
            for p in peers:
                for l in range(self.num_layers):
                    sess = self.engine.create_session(
                        self.layer_mems[l], self.peer_layer_mems[p][l]
                    )
                    self.sessions[(p, l)] = sess

            n_sess = len(self.sessions)
            n_qps = len(peers)
            print(
                f"  {self.role_tag}: {n_sess} sessions pre-warmed "
                f"({n_qps} peers × {self.num_layers} layers, "
                f"{self.layer_size} B/layer)"
            )

    def run_burst(self):
        """One EP8+DPA-style burst: prefill sends all layers to all decode peers."""
        if not self.is_prefill:
            return 0, 0, 0.0

        peers = self._peer_ranks()
        statuses = []
        bytes_total = 0

        t0 = time.time()
        for p in peers:
            for l in range(self.num_layers):
                uid = self.engine.allocate_transfer_uid()
                st = self.sessions[(p, l)].write(0, 0, self.layer_size, uid)
                statuses.append(st)
                bytes_total += self.layer_size

        ok = fail = 0
        for st in statuses:
            while st.InProgress():
                time.sleep(0.00005)
            if st.Succeeded():
                ok += 1
            else:
                fail += 1

        return ok, fail, time.time() - t0

    def run(self):
        with TorchDistContext(
            rank=self.global_rank,
            world_size=self.world_size,
            master_addr=None,
            master_port=None,
            device_id=self.local_rank,
            backend="gloo",
        ):
            self.initialize()
            dist.barrier()

            if self.is_prefill:
                ok, fail, elapsed = self.run_burst()
                print(
                    f"  {self.role_tag}: warmup burst "
                    f"{ok} ok / {fail} fail in {elapsed:.3f}s"
                )

            dist.barrier()

            if self.is_prefill:
                total_ok = total_fail = 0
                total_bytes = 0
                t_start = time.time()

                for rnd in range(self.num_rounds):
                    ok, fail, elapsed = self.run_burst()
                    total_ok += ok
                    total_fail += fail
                    total_bytes += ok * self.layer_size

                total_time = time.time() - t_start
                bw_gbps = (total_bytes * 8) / 1e9 / max(1e-9, total_time)
                bw_GBps = total_bytes / 1e9 / max(1e-9, total_time)

                writes_per_burst = len(self._peer_ranks()) * self.num_layers
                burst_mb = writes_per_burst * self.layer_size / 1e6

                print(
                    f"\n  {self.role_tag} RESULT: "
                    f"{total_ok} ok / {total_fail} fail | "
                    f"{bw_gbps:.1f} Gb/s ({bw_GBps:.2f} GB/s) | "
                    f"{self.num_rounds} rounds × {writes_per_burst} writes "
                    f"({burst_mb:.1f} MB/burst) in {total_time:.2f}s"
                )
                self.exit_code = 0 if total_fail == 0 else 2
            else:
                # Decode: engine stays alive while prefill warms up + transfers.
                # With 8 peers × N layers = 8N sessions, pre-warming takes ~2 min.
                wait_sec = max(120, self.num_rounds * 5 + 60)
                print(f"  {self.role_tag}: decode waiting {wait_sec}s for prefill transfers")
                time.sleep(wait_sec)
                self.exit_code = 0

            dist.barrier()


def launch(local_rank, node_rank, args):
    port = get_free_port()
    sim = EP8DPASim(
        host=args.host,
        port=port,
        local_rank=local_rank,
        node_rank=node_rank,
        num_dev=args.num_dev,
        num_layers=args.layers,
        layer_size=args.layer_size,
        num_rounds=args.rounds,
        log_level=args.log_level,
    )
    sim.run()
    print(f"EXIT_CODE:{sim.exit_code}")


def main():
    p = argparse.ArgumentParser(
        description="EP8+DPA disagg simulation (8×8 cross-subnet RDMA)"
    )
    p.add_argument("--host", required=True, help="MoRI IO engine host IP")
    p.add_argument("--num-dev", type=int, default=8, help="GPUs per node")
    p.add_argument(
        "--layers", type=int, default=8,
        help="Simulated KV layers per rank (real EP8+DPA: 61)",
    )
    p.add_argument(
        "--layer-size", type=int, default=65536,
        help="Bytes per layer transfer (real EP8+DPA: ~28MB, use 64K for quick test)",
    )
    p.add_argument("--rounds", type=int, default=10, help="Number of burst rounds")
    p.add_argument("--log-level", default="info")
    args = p.parse_args()

    node_rank = int(os.environ["RANK"])
    num_node = int(os.environ["WORLD_SIZE"])
    assert num_node == 2, "Requires exactly 2 nodes (WORLD_SIZE=2)"

    print(
        f"EP8+DPA Sim: node_rank={node_rank} "
        f"{'PREFILL' if node_rank == 0 else 'DECODE'} "
        f"num_dev={args.num_dev} layers={args.layers} "
        f"layer_size={args.layer_size} rounds={args.rounds}"
    )

    torch.multiprocessing.spawn(
        launch, args=(node_rank, args), nprocs=args.num_dev, join=True,
    )


if __name__ == "__main__":
    main()
