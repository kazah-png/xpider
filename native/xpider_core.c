#include "xpider_core.h"

#include <stdlib.h>

struct xpider_cpu {
    uint8_t *memory;
    size_t size;
    uint64_t regs[16];
    uint64_t rip;
    uint64_t tsc;
    unsigned flags;
    int halted;
};

xpider_cpu *xpider_create(uint8_t *memory, size_t size) {
    xpider_cpu *cpu;
    if (memory == NULL || size == 0) return NULL;
    cpu = (xpider_cpu *)calloc(1, sizeof(*cpu));
    if (cpu == NULL) return NULL;
    cpu->memory = memory;
    cpu->size = size;
    return cpu;
}

void xpider_destroy(xpider_cpu *cpu) { free(cpu); }
void xpider_set_rip(xpider_cpu *cpu, uint64_t rip) { cpu->rip = rip; }
uint64_t xpider_get_rip(const xpider_cpu *cpu) { return cpu->rip; }
void xpider_set_reg(xpider_cpu *cpu, unsigned index, uint64_t value) {
    if (index < 16) cpu->regs[index] = value;
}
uint64_t xpider_get_reg(const xpider_cpu *cpu, unsigned index) {
    return index < 16 ? cpu->regs[index] : 0;
}
uint64_t xpider_get_tsc(const xpider_cpu *cpu) { return cpu->tsc; }
int xpider_halted(const xpider_cpu *cpu) { return cpu->halted; }
unsigned xpider_flags(const xpider_cpu *cpu) { return cpu->flags; }

static void set_result_flags(xpider_cpu *cpu, uint64_t result, unsigned width) {
    uint64_t mask = width == 64 ? ~(uint64_t)0 : 0xFFFFFFFFu;
    uint64_t sign = (uint64_t)1 << (width - 1);
    unsigned parity = 0, bit;
    result &= mask;
    if (result == 0) cpu->flags |= XPIDER_FLAG_ZF;
    else cpu->flags &= ~XPIDER_FLAG_ZF;
    if (result & sign) cpu->flags |= XPIDER_FLAG_SF;
    else cpu->flags &= ~XPIDER_FLAG_SF;
    for (bit = 0; bit < 8; bit++) parity ^= (unsigned)((result >> bit) & 1);
    if (!parity) cpu->flags |= XPIDER_FLAG_PF;
    else cpu->flags &= ~XPIDER_FLAG_PF;
}

static int condition_met(const xpider_cpu *cpu, unsigned code) {
    int cf = (cpu->flags & XPIDER_FLAG_CF) != 0;
    int pf = (cpu->flags & XPIDER_FLAG_PF) != 0;
    int zf = (cpu->flags & XPIDER_FLAG_ZF) != 0;
    int sf = (cpu->flags & XPIDER_FLAG_SF) != 0;
    int of = (cpu->flags & XPIDER_FLAG_OF) != 0;
    switch (code & 0xF) {
    case 0x0: return of;
    case 0x1: return !of;
    case 0x2: return cf;
    case 0x3: return !cf;
    case 0x4: return zf;
    case 0x5: return !zf;
    case 0x6: return cf || zf;
    case 0x7: return !cf && !zf;
    case 0x8: return sf;
    case 0x9: return !sf;
    case 0xA: return pf;
    case 0xB: return !pf;
    case 0xC: return sf != of;
    case 0xD: return sf == of;
    case 0xE: return zf || sf != of;
    default: return !zf && sf == of;
    }
}

static int fetch(xpider_cpu *cpu, uint8_t *out) {
    if (cpu->rip >= cpu->size) return 0;
    *out = cpu->memory[cpu->rip];
    cpu->rip += 1;
    return 1;
}

long xpider_run(xpider_cpu *cpu, long max_steps) {
    long steps = 0;
    while (!cpu->halted && steps < max_steps) {
        uint8_t opcode, modrm, immediate;
        unsigned width = 32, size, reg, extension;
        uint64_t mask, left, right, result;
        if (!fetch(cpu, &opcode)) return -1;
        if (opcode == 0x48) {
            width = 64;
            if (!fetch(cpu, &opcode)) return -1;
        }
        if (opcode == 0x90) {
            /* nop */
        } else if (opcode == 0xF4) {
            cpu->halted = 1;
        } else if (opcode >= 0xB8 && opcode <= 0xBF) {
            size = width == 64 ? 8 : 4;
            if (cpu->rip + size > cpu->size) return -1;
            result = 0;
            for (reg = 0; reg < size; reg++)
                result |= (uint64_t)cpu->memory[cpu->rip + reg] << (8 * reg);
            cpu->rip += size;
            cpu->regs[opcode & 7] = width == 64 ? result : (result & 0xFFFFFFFFu);
        } else if (opcode == 0xEB) {
            if (!fetch(cpu, &immediate)) return -1;
            cpu->rip = (uint64_t)((int64_t)cpu->rip + (int8_t)immediate);
        } else if (opcode >= 0x70 && opcode <= 0x7F) {
            if (!fetch(cpu, &immediate)) return -1;
            if (condition_met(cpu, opcode & 0xF))
                cpu->rip = (uint64_t)((int64_t)cpu->rip + (int8_t)immediate);
        } else if (opcode == 0xFF) {
            if (!fetch(cpu, &modrm)) return -1;
            if ((modrm >> 6) != 3) return -1;
            extension = (modrm >> 3) & 7;
            reg = modrm & 7;
            if (extension > 1) return -1;
            mask = width == 64 ? ~(uint64_t)0 : 0xFFFFFFFFu;
            left = cpu->regs[reg] & mask;
            result = extension == 0 ? (left + 1) & mask : (left - 1) & mask;
            cpu->regs[reg] = width == 64 ? result : (result & 0xFFFFFFFFu);
            cpu->flags &= ~XPIDER_FLAG_OF;
            set_result_flags(cpu, result, width);
        } else if (opcode == 0x83) {
            if (!fetch(cpu, &modrm) || !fetch(cpu, &immediate)) return -1;
            if ((modrm >> 6) != 3) return -1;
            extension = (modrm >> 3) & 7;
            reg = modrm & 7;
            if (extension != 0 && extension != 5 && extension != 7) return -1;
            mask = width == 64 ? ~(uint64_t)0 : 0xFFFFFFFFu;
            left = cpu->regs[reg] & mask;
            right = (uint64_t)(int64_t)(int8_t)immediate & mask;
            if (extension == 0) {
                result = (left + right) & mask;
                if (result < left) cpu->flags |= XPIDER_FLAG_CF;
                else cpu->flags &= ~XPIDER_FLAG_CF;
            } else {
                result = (left - right) & mask;
                if (left < right) cpu->flags |= XPIDER_FLAG_CF;
                else cpu->flags &= ~XPIDER_FLAG_CF;
            }
            cpu->flags &= ~XPIDER_FLAG_OF;
            if (extension != 7)
                cpu->regs[reg] = width == 64 ? result : (result & 0xFFFFFFFFu);
            set_result_flags(cpu, result, width);
        } else {
            return -1;
        }
        cpu->tsc += 1;
        steps += 1;
    }
    return steps;
}
