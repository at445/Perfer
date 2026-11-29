// Minimal bump-allocator malloc stub for baremetal linking.
// xpack gcc 15's emutls (for syscalls.c's __thread printf buffer) pulls in
// malloc; the gemmini baremetal syscalls.c does not provide one. A static
// bump allocator is sufficient for a single-threaded probe that never frees.
#include <stddef.h>
#include <stdint.h>

extern char _end;  // provided by test.ld (end of .bss)
static char *heap_ptr = 0;

void *malloc(size_t n) {
  if (heap_ptr == 0) heap_ptr = &_end;
  // 16-byte align
  n = (n + 15) & ~(size_t)15;
  char *p = heap_ptr;
  heap_ptr += n;
  return (void *)p;
}

void free(void *p) { (void)p; }
void *calloc(size_t n, size_t sz) { return malloc(n * sz); }
void *realloc(void *p, size_t n) { (void)p; return malloc(n); }
