/* Experimental native execution core for Xpider.
 *
 * This is a skeleton, not an Xbox CPU: it executes a deliberately small
 * integer subset over a caller-supplied flat memory buffer. The C ABI is the
 * contract the Python runtime will speak once the core grows.
 */
#ifndef XPIDER_CORE_H
#define XPIDER_CORE_H

#include <stddef.h>
#include <stdint.h>

typedef struct xpider_cpu xpider_cpu;

xpider_cpu *xpider_create(uint8_t *memory, size_t size);
void xpider_destroy(xpider_cpu *cpu);
void xpider_set_rip(xpider_cpu *cpu, uint64_t rip);
uint64_t xpider_get_rip(const xpider_cpu *cpu);
void xpider_set_reg(xpider_cpu *cpu, unsigned index, uint64_t value);
uint64_t xpider_get_reg(const xpider_cpu *cpu, unsigned index);
uint64_t xpider_get_tsc(const xpider_cpu *cpu);
int xpider_halted(const xpider_cpu *cpu);
unsigned xpider_flags(const xpider_cpu *cpu);
/* Returns the instructions executed, or -1 for an unsupported opcode. */
long xpider_run(xpider_cpu *cpu, long max_steps);

#define XPIDER_FLAG_CF 1u
#define XPIDER_FLAG_PF 2u
#define XPIDER_FLAG_ZF 4u
#define XPIDER_FLAG_SF 8u
#define XPIDER_FLAG_OF 16u

#endif
