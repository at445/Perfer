# DMA alignment benchmark

DMA-only minimal fixtures that isolate the three orthogonal DMA cost-model
parameters, one per case, against RTL ground truth from the chipyard Verilator
probes (`chipyard/perfer-study/probe/`).

Every fixture is a **single DMA op or a small DMA-only chain** — no matmul, no
TLB-miss traffic. This is the "functional split" benchmark: each case pins one
CostModel parameter so a mismatch is attributable to exactly one mechanism.

## Measurement contract

- RTL probes run **warm** (same-page, `tlb_req=0`): a preceding flush + touch
  warms the shared TLB, so the recorded cycles are pure DMA (fixed + transfer +
  contention), with **no TLB miss**. The one exception is `tlb_cross/`, which
  deliberately exercises a cold load + a same/different-page store.
- Warm groups are replayed **without `--prior`** (identity prior,
  `tlb_miss_cycles=0`); `tlb_cross/` replays **with** the family prior so the
  TLB dedup path is exercised.
- `total_cycles` is the single asserted metric per fixture.

## Cases

| Case | Isolates | RTL golden (cycles) |
|---|---|---|
| `size_sweep/dma_{16,32,64,128,256}` | dma_read fixed_latency + bytes_per_cycle + burst granularity | 33 / 36 / 36 / 40 / 49 |
| `store_sweep/dma_{16,32,64,128,256}` | dma_write fixed_latency + bytes_per_cycle + burst granularity | 30 / 31 / 33 / 37 / 51 |
| `pipeline/chain_{2,4,8,16}` | max_outstanding (pipeline amortization) | 68 / 105 / 178 / 322 |
| `concurrent/load_store` | dram_read/write_bus independence | 62 |
| `order/load_store`, `order/store_load` | sequential read→write / write→read (bus turnaround) | 92 / 92 |
| `tlb_cross/same_page`, `tlb_cross/diff_page` | cross-load/store TLB dedup (shared TLB) | 154 / 164 |

## Data provenance

Golden values are from `chipyard/perfer-study/results/`:
`dma_size_sweep.txt`, `dma_store_size.txt`, `dma_pipeline.txt`,
`dma_concurrent.txt`, `dma_order.txt`, `dma_tlb_cross.txt`.

> ⚠️ Caveat: the `pipeline` and `concurrent` probes use `gemmini_mvin` (with
> `config_st`) and a `read_cycles`-fenced measurement window, while
> `dma_size` uses `gemmini_extended_mvin`. Their single-op baselines differ by
> ~20 cycles (pipeline n=1 = 69 vs size 256 B = 49), so cross-case cycle counts
> are not directly comparable; each case is aligned against **its own** RTL
> golden. Re-measuring with a unified window is a follow-up.

## Run

```bash
bash test/acceptance/9_DMA_aligned/compare.sh
```

## Measured result (2026-12-09)

| Case | RTL golden | Perfer | Error |
|---|---|---|---|
| size_sweep/dma_16 | 33 | 37 | +12.12% |
| size_sweep/dma_32 | 36 | 37 | +2.78% |
| size_sweep/dma_64 | 36 | 37 | +2.78% |
| size_sweep/dma_128 | 40 | 41 | +2.50% |
| size_sweep/dma_256 | 49 | 49 | +0.00% |
| store_sweep/dma_16 | 30 | 33 | +10.00% |
| store_sweep/dma_32 | 31 | 33 | +6.45% |
| store_sweep/dma_64 | 33 | 33 | +0.00% |
| store_sweep/dma_128 | 37 | 37 | +0.00% |
| store_sweep/dma_256 | 51 | 45 | -11.76% |
| pipeline/chain_2 | 68 | 65 | -4.41% |
| pipeline/chain_4 | 105 | 97 | -7.62% |
| pipeline/chain_8 | 178 | 161 | -9.55% |
| pipeline/chain_16 | 322 | 289 | -10.25% |
| concurrent/load_store | 62 | 49 | -20.97% |
| order/load_store | 92 | 94 | +2.17% |
| order/store_load | 92 | 94 | +2.17% |
| tlb_cross/same_page | 154 | 135 | -12.34% |
| tlb_cross/diff_page | 164 | 176 | +7.32% |

## Seven attributable mismatches

1. **Burst granularity over-pads small transfers** (`size_sweep`/`store_sweep`
   16/32/64 B). `DmaCostModel` quotes the bus side as `ceil(bytes/64) * 4`, so
   a 16 B transfer pays a full 64 B burst (4 bus cycles) while RTL is
   byte-exact (16 B → 1, 32 B → 2, 64 B → 4). 256 B is exact. The
   `bytes_per_burst` model is a 64 B ceiling the RTL StreamReader/StreamWriter
   does not actually enforce at small sizes (verified on both directions:
   `rdma_act` and `wdma_act` both equal `bytes/16`).

2. **Store issue latency is 29, not 33** (corrected). The `store_sweep` probe
   shows a warm mvout costs 30/31/33/37 for 16/32/64/128 B — a fixed cost of
   ~29 plus a byte-exact transfer. Store is ~3 cycles *cheaper* to issue than
   load (StreamWriter vs StreamReader startup). `dma_write.fixed_latency_cycles`
   is now 29; the earlier assumption that store ≈ load was a conflation of a
   cold-TLB store (first write to a page, ~77-79 cycles) with a warm load.

3. **16-row store has an extra ~6 cycles of acc-read arbitration**
   (`store_sweep` 256 B). `dma_256` replays at 45 = 29 + 16, but RTL is 51 —
   the 16-row mvout reads 16 accumulator rows whose bank-port arbitration is
   not fully overlapped with the StreamWriter drain. Same root cause family as
   (5): independent-resource overlap is over-estimated. Only visible at the
   full 256 B (16 rows); 1-8 rows are exact.

4. **fixed_latency amortizes too far** (`pipeline` chain_n). Perfer pays the
   33-cycle fixed cost once and serializes only the 16-cycle transfer
   (chain_16 = 33 + 16×16 = 289), but RTL per-op settles at ~19-20 cycles
   (chain_16 = 322), i.e. ~3-4 residual cycles per op beyond the pure transfer.
   `max_outstanding` amortization is not as complete as the model assumes.

5. **Read/write concurrency is over-parallelized** (`concurrent`). After the
   `dram_bus` split into `dram_read_bus`/`dram_write_bus`, a concurrent load +
   store collapses to `max(load, store) = 49`, but RTL is 62 — the two TileLink
   masters still see some DRAM-layer contention that the independent-bus model
   drops.

6. **No bus turnaround on sequential read↔write** (`order`, +2.17%). Perfer
   serializes a load→store chain at 94 = 49 + 45, and RTL is 92 (both
   directions: `load_then_store` = `store_then_load` = 92). The 2-cycle
   residual is the load fixed_latency off-by-one (33 vs 32), not a turnaround
   penalty — the StreamReader/StreamWriter direction switch is free at the
   DRAM layer. The +2% is the same `fixed_latency` bias as the single-op
   `size_sweep` cases.

7. **Cold vs conflict TLB miss are conflated** (`tlb_cross`). The dedup logic
   itself is correct (same-page store does not re-pay the miss; different-page
   does), but the absolute cycles drift because `tlb_miss_cycles = 41` is the
   *cold* miss (empty TLB, full page walk). A *conflict* miss — store target
   page absent while the TLB already holds the load's page — costs only ~10
   cycles in RTL (164 − 154). Perfer charges the full 41 for the store miss
   (diff_page +7.3%) and also misses the ~15-cycle per-client L0 register-filter
   cold start on the store side (same_page −12.3%): the L0 filter is
   **per-client** in RTL (`FrontendTLB.scala`: one `last_translated_*` register
   per load/store client), while Perfer dedups globally by `tlbKey`.

## TLB cross-model notes

- TLB translation happens **only** on `dma_load`/`dma_store` (the DRAM side of
  the DMA plane). `matmul` is pure on-chip (spad → array → acc) and has no TLB.
- The shared FrontendTLB (`use_shared_tlb=true`) is deduplicated by page; the
  L0 register filter is per-client. Perfer's `tlbKey` (page → base_addr/page →
  memref pointer) models the shared-TLB dedup but not the per-client L0 cold
  start, and uses a single `tlb_miss_cycles` for both cold and conflict misses.
- The `tlbKey` pointer fallback (`val:0x...` from the DRAM memref's opaque
  pointer) breaks cross-direction dedup: a load whose source `A` and a store
  whose target `C` are *different memrefs* on the same page get different keys
  and fail to dedup. Use explicit `page` (or `base_addr`) on both ops when they
  share a page.

