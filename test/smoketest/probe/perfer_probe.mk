# Standalone baremetal build for the Perfer calibration probe.
# Avoids the autoconf/configure machinery of the full gemmini-rocc-tests.
# Requires riscv64-unknown-elf-gcc on PATH (we symlink xpack's riscv-none-elf-*).

TOP      := $(abspath ..)
COMMON   := $(TOP)/riscv-tests/benchmarks/common
CC       := riscv64-unknown-elf-gcc

CFLAGS := -DPREALLOCATE=1 -mcmodel=medany -static -std=gnu99 -O2 \
	-ffast-math -fno-common -fno-builtin-printf \
	-fno-tree-loop-distribute-patterns \
	-march=rv64gc -mabi=lp64d -Wa,-march=rv64gc \
	-nostdlib -nostartfiles -T $(COMMON)/test.ld -DBAREMETAL=1 \
	-I$(TOP) -I$(TOP)/riscv-tests -I$(TOP)/riscv-tests/env -I$(COMMON)

CSRC := $(COMMON)/syscalls.c
ASRC := $(COMMON)/crt.S

.PHONY: all
all: perfer_probe.riscv perfer_probe_fenced.riscv

perfer_probe.riscv: perfer_probe.c perfer_malloc_stub.c $(CSRC) $(ASRC)
	$(CC) $(CFLAGS) $^ -lm -lgcc -o $@

perfer_probe_fenced.riscv: perfer_probe.c perfer_malloc_stub.c $(CSRC) $(ASRC)
	$(CC) $(CFLAGS) -DFENCED=1 $^ -lm -lgcc -o $@

.PHONY: clean
clean:
	rm -f perfer_probe.riscv perfer_probe_fenced.riscv
