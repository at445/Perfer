# Standalone baremetal build for the Perfer A4 (preload-with-operand) probe.
TOP      := $(abspath ..)
COMMON   := $(TOP)/riscv-tests/benchmarks/common
CC       := riscv64-unknown-elf-gcc

CFLAGS := -DPREALLOCATE=1 -mcmodel=medany -static -std=gnu99 -O2 \
	-ffast-math -fno-common -fno-builtin-printf \
	-fno-tree-loop-distribute-patterns \
	-march=rv64gc -mabi=lp64d -Wa,-march=rv64gc \
	-nostdlib -nostartfiles -T $(COMMON)/test.ld -DBAREMETAL=1 \
	-I$(TOP) -I$(TOP)/riscv-tests -I$(TOP)/riscv-tests/env -I$(COMMON)

STUB   := perfer_malloc_stub.c
CSRC   := $(COMMON)/syscalls.c
ASRC   := $(COMMON)/crt.S

.PHONY: all
all: perfer_probe_a5_preload_bias.riscv perfer_probe_a5_preload_bias_fenced.riscv

perfer_probe_a5_preload_bias.riscv: perfer_probe_a5_preload_bias.c $(STUB) $(CSRC) $(ASRC)
	$(CC) $(CFLAGS) $^ -lm -lgcc -o $@

perfer_probe_a5_preload_bias_fenced.riscv: perfer_probe_a5_preload_bias.c $(STUB) $(CSRC) $(ASRC)
	$(CC) $(CFLAGS) -DFENCED=1 $^ -lm -lgcc -o $@

.PHONY: clean
clean:
	rm -f perfer_probe_a5_preload_bias.riscv perfer_probe_a5_preload_bias_fenced.riscv
