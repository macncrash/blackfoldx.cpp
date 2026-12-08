# Blackfold Router ↔ Worker Transport (`bf_transport`)

**Topology:** 1–2 external OpenAI-compatible router hosts (`blackfold-router`) + Blackwell GPU workers (`blackfold-worker`, GB10 / RTX PRO 6000) on the **same L2 LAN segment** (10GbE / 100GbE ConnectX-7).

---

## 1. Latency Budget Reality Check

On GB10 (`149–186 tok/s`), each token takes **5.4–6.7 ms** and a DFlash2 verify round takes **25–40 ms**. On RTX PRO 6000 (~1,000 tok/s potential), each token is **~1 ms** — the only regime where LAN hop microseconds become first-order.

| Component (same L2 LAN, persistent connection) | Tuned | Untuned / Stacked | Share of 6.7 ms (GB10) | Share of 1.0 ms (PRO 6000) |
|---|---:|---:|---:|---:|
| Raw TCP RTT | 15–40 µs | 50–200 µs | 0.2–3% | 2–20% |
| Nagle + delayed ACK | **0 µs** (`TCP_NODELAY`) | **up to 40,000 µs** | **kills tok/s** | **kills tok/s** |
| JSON + SSE delta (~120 B) | 5–20 µs | 30–150 µs | < 2% | 3–15% |
| Double HTTP proxy hop (`router → proxy → engine`) | **eliminated** | 80–400 µs | 1–6% | 8–40% |
| 600 KB prompt (159K `u32` IDs) @ 100GbE | **0.1–0.3 ms** wire | 1–5 ms JSON parse | TTFT | TTFT |
| Tokenize 159K prompt on CPU | 15–80 ms | — | TTFT | TTFT |

### What Actually Causes a Visible Router-vs-Direct Gap
Once `TCP_NODELAY` is set and streaming is pushed without buffering, a LAN hop moves GB10 tok/s by **< 1–3%**. Any larger gap comes from:
1. **Corked / buffered streaming** (Nagle, proxy chunk buffering, or non-streaming waits inserting up to 40 ms/token).
2. **Double HTTP/JSON framing** (`router → HTTP/JSON → worker proxy → HTTP/JSON → engine`).
3. **Cache-thrashing routing** (no session/KV affinity → turn 2+ hits another worker and pays a full re-prefill).
4. **Synchronous control loops across the wire** (draft/verify/sample must stay 100% in-process on the GPU worker).

**Rule #0 — Measure before escalating transport:** Timestamp `t_token_ready` (GPU ring pop), `t_send` (worker socket write), and `t_client_read` (router SSE flush). If both deltas are `< 100 µs`, the network is no longer the bottleneck.

---

## 2. Transport Alternatives: Honest Engineering Comparison

| Dimension | **(a) Persistent Binary TCP** | **(b) ZeroMQ (`ROUTER`/`DEALER`)** | **(c) UDP Multicast Even/Odd** | **(d) `AF_XDP` / `DPDK` / `RoCEv2`** |
|---|---|---|---|---|
| Per-token LAN latency | **15–40 µs** | 30–80 µs (I/O thread + copy) | Reply is unicast anyway | **2–8 µs** |
| Deadlines, `CANCEL`, `TICK` | Built into 32B header | Must still build from scratch | Must also build reliability | RC is reliable; still no `CANCEL` |
| 600 KB (159K) prompt | Single paced stream (~0.2 ms) | Same TCP underneath | **70–400 datagrams; 1 drop kills prefill** | Overkill for 1 MB prompt |
| `N = 2` workers | **Unicast to `session_hash % N`** | Unicast | Wakes non-owner GPU host & doubles traffic | — |
| Shared live DGX Spark | **Zero host risk** | Zero host risk | Switch IGMP / firewall config | **DPDK (`vfio-pci`) hijacks NIC & drops SSH!** |

### Architectural Verdicts
- **Chosen default (Phase 0/1): Tuned Persistent Binary TCP (`TCP_NODELAY`, `TCP_QUICKACK`, `SO_BUSY_POLL`, `epoll` / future `io_uring`)** behind a pluggable `bf::Transport` interface. Zero external dependencies, sub-40 µs LAN RTT, zero risk to shared DGX Spark management NICs.
- **Even/Odd Hash Routing — YES for routing, NO for broadcast:** Compute `owner = (n == 1) ? 0 : (session_hash % n)` in **~10 ns inside the router**, then **unicast** to the owner over its persistent TCP socket. You get 100% of the stateless O(1) sticky KV-cache affinity without duplicating 600 KB prompts or waking non-owner GPU hosts.
- **ZeroMQ — Skip on hot path (optional adapter only):** As already proved in `omlxplusplus.rs/docs/transport-redesign-plan.md`, ZMQ doesn't solve per-request deadlines, worker cancellation, or prefill liveness, and adds a thread hop + copy.
- **DPDK — Reject for management/OpenAI hop:** Binding ConnectX-7 to `vfio-pci` removes the port from Linux (breaking SSH and violating clean test-box restore).
- **RoCEv2 (`ibverbs` / NCCL / UCX) — Reserve for `TP=2+` GPU collectives:** Runs on the dedicated ConnectX-7 QSFP rails (see `sparkwire` topology) for inter-GPU all-reduce/all-gather, cleanly separated from `bf::Transport`.

---

## 3. `bf_transport` Wire Protocol (v1)

Fixed **32-byte little-endian header** followed by `payload_len` bytes (hard cap `16 MiB`).

| Offset | Size | Field | Description |
|---:|---:|---|---|
| 0 | 4 | `magic` | `0x42464C44` (`"BFLD"`) |
| 4 | 1 | `version` | `1` |
| 5 | 1 | `opcode` | `1=REQ`, `2=TOKEN`, `3=EOS`, `4=CANCEL`, `5=HEARTBEAT`, `6=ERR`, `7=TICK` |
| 6 | 2 | `flags` | Bitmask: `1=EOS`, `2=CANCEL`, `4=HEARTBEAT`, `8=DELTA`, `16=TEXT`, `32=REASONING` |
| 8 | 8 | `req_id` | Monotonic per-connection request ID for multiplexing |
| 16 | 4 | `session_hash` | 32-bit FNV-1a / XXH3 hash of session or prefix key (`0` = none) |
| 20 | 4 | `seq` | Per-request monotonic sequence number (token index / chunk index) |
| 24 | 4 | `deadline_ms` | Relative deadline budget in ms (`0` = none) |
| 28 | 4 | `payload_len` | Payload byte length (`<= 16 MiB`) |

### Frame Semantics & Liveness Rules (Ported from `omlxplusplus.rs` Postmortems)
- **`REQ`:** Payload is packed `u32` token IDs (or raw UTF-8 prompt when `flags & TEXT` is set). If `flags & DELTA` is set, payload contains **only the new suffix tokens** appended to the worker's warm resident KV/GDN session.
- **`TOKEN`:** Payload is `u32 token_id` + optional `u64 t_token_ready_ns` (or compact UTF-8 delta bytes in M0 before shared vocab table lands on the router).
- **`TICK`:** Empty frame emitted every `~1 s` during long prefill so the router distinguishes "prefilling 159K tokens" from "hung worker."
- **`CANCEL`:** Sent by router immediately when client disconnects or idle deadline (`200 ms` during decode) expires. Worker sets mapped pinned `cancel_flag`, exiting the GPU graph loop cleanly at the next verify boundary.
- **`HEARTBEAT`:** Worker → router telemetry carrying **true decode tok/s** (never chunk counts!) and active slot count for future multi-worker failover.
- **Torn-write retirement:** Any partial write / write timeout **immediately closes and retires the connection** (never reuse a socket that may have half-written a frame).

### Tokenization & Scaling Seam
- **Tokenization:** OpenAI clients send JSON text → router parses JSON once and forwards `REQ (TEXT)` to the worker (which owns the exact `tokenizer.json` and chat template to guarantee bit-exact parity). Native benchmark clients speak `bf_transport` directly with `u32` token IDs + `DELTA` turns.
- **`N=1` → `N=2+` → `TP=2+`:**
  - `N=1`: Router always unicasts to worker `0`.
  - `N=2+` (data-parallel): Router unicasts to `session_hash % N` with overload fallback based on real `HEARTBEAT` decode tok/s.
  - `TP=2+`: A Tensor-Parallel pair registers with the router as **one logical worker (`rank 0`)**; ranks communicate activations exclusively via `bf::Collective` (NCCL/UCX over ConnectX-7 RoCEv2), never over `bf_transport`.
