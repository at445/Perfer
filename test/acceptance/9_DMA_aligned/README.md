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
  contention), with **no TLB miss**.
- Perfer is therefore replayed **without `--prior`** (identity prior,
  `tlb_miss_cycles=0`): the TLB amortization path is intentionally off here.
  TLB is a separate, later alignment axis.
- `total_cycles` is the single asserted metric per fixture.

## Cases

| Case | Isolates | RTL golden (cycles) |
|---|---|---|
| `size_sweep/dma_{16,32,64,128,256}` | fixed_latency + bytes_per_cycle + burst granularity | 33 / 36 / 36 / 40 / 49 |
| `pipeline/chain_{2,4,8,16}` | max_outstanding (pipeline amortization) | 68 / 105 / 178 / 322 |
| `concurrent/load_store` | dram_read/write_bus independence | 62 |

## Data provenance

Golden values are from `chipyard/perfer-study/results/`:
`dma_size_sweep.txt`, `dma_pipeline.txt`, `dma_concurrent.txt`.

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
| pipeline/chain_2 | 68 | 65 | -4.41% |
| pipeline/chain_4 | 105 | 97 | -7.62% |
| pipeline/chain_8 | 178 | 161 | -9.55% |
| pipeline/chain_16 | 322 | 289 | -10.25% |
| concurrent/load_store | 62 | 49 | -20.97% |

## Three attributable mismatches

1. **Burst granularity over-pads small transfers** (`size_sweep` 16/32/64 B).
   `DmaCostModel` quotes the bus side as `ceil(bytes/64) * 4`, so a 16 B load
   pays a full 64 B burst (4 bus cycles) while RTL is byte-exact (16 B → 1,
   32 B → 2, 64 B → 4). 256 B is exact (49 = 49). The `bytes_per_burst` model
   is a 64 B ceiling the RTL StreamReader does not actually enforce at small
   sizes.

2. **fixed_latency amortizes too far** (`pipeline` chain_n). Perfer pays the
   33-cycle fixed cost once and serializes only the 16-cycle transfer
   (chain_16 = 33 + 16×16 = 289), but RTL per-op settles at ~19-20 cycles
   (chain_16 = 322), i.e. ~3-4 residual cycles per op beyond the pure transfer.
   `max_outstanding` amortization is not as complete as the model assumes.

3. **Read/write concurrency is over-parallelized** (`concurrent`). After the
   `dram_bus` split into `dram_read_bus`/`dram_write_bus`, a concurrent load +
   store collapses to `max(load, store) = 49`, but RTL is 62 — the two TileLink
   masters still see some DRAM-layer contention that the independent-bus model
   drops.

