#include "xpider_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* One guest region backed by its own host buffer. Regions are independent, so
 * the image, the stack and the heap can sit anywhere in the guest address
 * space without the core assuming they are contiguous. */
struct segment {
    uint64_t start;
    uint64_t end;
    unsigned permissions;
    uint8_t *host;
};

struct xpider_cpu {
    uint64_t regs[16];
    uint64_t xmm[16][2];
    uint64_t ymm[16][2];
    uint64_t rip;
    uint64_t tsc;
    unsigned flags;
    int df;
    int halted;
    int fault;
    uint64_t fault_address;
    uint64_t fault_rip;
    uint64_t last_instruction;
    int nsegments;
    int cached;
    int code_written;
    uint64_t data_writes;
    struct segment segments[XPIDER_MAX_SEGMENTS];
    xpider_window window;
};

static uint64_t width_mask(unsigned width) {
    return width >= 64 ? ~(uint64_t)0 : (((uint64_t)1 << width) - 1);
}

/* The value an operand of ``width`` bits represents when read as signed. */
static int64_t signed_of(uint64_t value, unsigned width) {
    uint64_t sign = (uint64_t)1 << (width - 1);
    if (value & sign) return (int64_t)(value | ~width_mask(width));
    return (int64_t)value;
}

static void reset_cached(xpider_cpu *cpu) { cpu->cached = -1; }

xpider_cpu *xpider_create_empty(void) {
    xpider_cpu *cpu = (xpider_cpu *)calloc(1, sizeof(*cpu));
    if (cpu == NULL) return NULL;
    reset_cached(cpu);
    return cpu;
}

int xpider_map_span(xpider_cpu *cpu, uint64_t start, uint64_t end,
                    uint8_t *host, size_t length, unsigned permissions) {
    struct segment *segment;
    if (cpu == NULL || host == NULL || permissions == 0) return 0;
    if (end <= start) return 0;
    if (end - start != (uint64_t)length) return 0;
    if (cpu->nsegments >= XPIDER_MAX_SEGMENTS) return 0;
    segment = &cpu->segments[cpu->nsegments];
    segment->start = start;
    segment->end = end;
    segment->permissions = permissions;
    segment->host = host;
    cpu->nsegments += 1;
    reset_cached(cpu);
    /* A new span can cover addresses the window used to describe. */
    cpu->window.valid = 0;
    return 1;
}

xpider_cpu *xpider_create(uint8_t *memory, size_t size) {
    return xpider_create_at(memory, size, 0);
}

xpider_cpu *xpider_create_at(uint8_t *memory, size_t size, uint64_t base) {
    xpider_cpu *cpu;
    if (memory == NULL || size == 0) return NULL;
    cpu = xpider_create_empty();
    if (cpu == NULL) return NULL;
    if (!xpider_map_span(cpu, base, base + (uint64_t)size, memory, size,
                         XPIDER_PERM_READ | XPIDER_PERM_WRITE | XPIDER_PERM_EXEC)) {
        free(cpu);
        return NULL;
    }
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
void xpider_set_flags(xpider_cpu *cpu, unsigned flags) { cpu->flags = flags; }

/* The register file and the flags word, for the code generator. A block reads
 * and writes these directly, so nothing else may cache them across a call. */
uint64_t *xpider_register_file(xpider_cpu *cpu) {
    return cpu == NULL ? NULL : cpu->regs;
}
unsigned *xpider_flags_word(xpider_cpu *cpu) {
    return cpu == NULL ? NULL : &cpu->flags;
}

/* String instructions walk backwards when DF is set. The flag only changes
 * through CLD/STD, which the interpreter owns, so the runner passes it here. */
void xpider_set_df(xpider_cpu *cpu, int df) { cpu->df = df != 0; }
void xpider_set_xmm(xpider_cpu *cpu, unsigned index, uint64_t low,
                    uint64_t high) {
    if (index >= 16) return;
    cpu->xmm[index][0] = low;
    cpu->xmm[index][1] = high;
}
void xpider_get_xmm(const xpider_cpu *cpu, unsigned index, uint64_t *low,
                    uint64_t *high) {
    if (index >= 16) return;
    *low = cpu->xmm[index][0];
    *high = cpu->xmm[index][1];
}
void xpider_load_xmm(xpider_cpu *cpu, const uint64_t *values) {
    int index, half;
    for (index = 0; index < 16; index++)
        for (half = 0; half < 2; half++)
            cpu->xmm[index][half] = values[index * 2 + half];
}
void xpider_save_xmm(const xpider_cpu *cpu, uint64_t *values) {
    int index, half;
    for (index = 0; index < 16; index++)
        for (half = 0; half < 2; half++)
            values[index * 2 + half] = cpu->xmm[index][half];
}
void xpider_set_ymm(xpider_cpu *cpu, unsigned index, uint64_t low,
                    uint64_t high) {
    if (index >= 16) return;
    cpu->ymm[index][0] = low;
    cpu->ymm[index][1] = high;
}
void xpider_get_ymm(const xpider_cpu *cpu, unsigned index, uint64_t *low,
                    uint64_t *high) {
    if (index >= 16) return;
    *low = cpu->ymm[index][0];
    *high = cpu->ymm[index][1];
}
void xpider_load_ymm(xpider_cpu *cpu, const uint64_t *values) {
    int index, half;
    for (index = 0; index < 16; index++)
        for (half = 0; half < 2; half++)
            cpu->ymm[index][half] = values[index * 2 + half];
}
void xpider_save_ymm(const xpider_cpu *cpu, uint64_t *values) {
    int index, half;
    for (index = 0; index < 16; index++)
        for (half = 0; half < 2; half++)
            values[index * 2 + half] = cpu->ymm[index][half];
}
void xpider_load_state(xpider_cpu *cpu, const uint64_t *registers, uint64_t rip,
                       uint64_t tsc, unsigned flags) {
    int index;
    for (index = 0; index < 16; index++) cpu->regs[index] = registers[index];
    cpu->rip = rip;
    cpu->tsc = tsc;
    cpu->flags = flags;
}
void xpider_save_state(const xpider_cpu *cpu, uint64_t *registers, uint64_t *rip,
                       uint64_t *tsc, unsigned *flags) {
    int index;
    for (index = 0; index < 16; index++) registers[index] = cpu->regs[index];
    *rip = cpu->rip;
    *tsc = cpu->tsc;
    *flags = cpu->flags;
}
int xpider_is_halted(const xpider_cpu *cpu) { return cpu->halted; }
void xpider_clear_halted(xpider_cpu *cpu) { cpu->halted = 0; }
uint64_t xpider_get_tsc(const xpider_cpu *cpu) { return cpu->tsc; }
void xpider_set_tsc(xpider_cpu *cpu, uint64_t tsc) { cpu->tsc = tsc; }
int xpider_halted(const xpider_cpu *cpu) { return cpu->halted; }
unsigned xpider_flags(const xpider_cpu *cpu) { return cpu->flags; }
int xpider_fault(const xpider_cpu *cpu) { return cpu->fault; }
uint64_t xpider_fault_address(const xpider_cpu *cpu) { return cpu->fault_address; }
uint64_t xpider_last_instruction(const xpider_cpu *cpu) { return cpu->last_instruction; }
uint64_t xpider_fault_rip(const xpider_cpu *cpu) { return cpu->fault_rip; }

/* drop_window drops the block fast path's view; the next checked access
 * rebuilds it. */
void xpider_reset_fault(xpider_cpu *cpu) {
    cpu->fault = XPIDER_FAULT_NONE;
    cpu->fault_address = 0;
    cpu->fault_rip = 0;
}

/* The segment holding [address, address+length) with the needed rights, or
 * NULL. A one-entry cache keeps the current code or data region cheap. */
static struct segment *find_segment(xpider_cpu *cpu, uint64_t address,
                                    size_t length, unsigned need) {
    struct segment *segment;
    int index;
    if (cpu->cached >= 0) {
        segment = &cpu->segments[cpu->cached];
        if (address >= segment->start && address < segment->end
                && segment->end - address >= (uint64_t)length
                && (segment->permissions & need) == need)
            return segment;
    }
    for (index = 0; index < cpu->nsegments; index++) {
        segment = &cpu->segments[index];
        if (address < segment->start || address >= segment->end) continue;
        if (segment->end - address < (uint64_t)length) continue;
        if ((segment->permissions & need) != need) continue;
        cpu->cached = index;
        return segment;
    }
    return NULL;
}

/* The window is what a compiled block reads to decide whether it can do an
 * access itself. Only data accesses touch it: an instruction fetch must not
 * displace the region a guest's loads and stores are using. */
static void update_window(xpider_cpu *cpu, const struct segment *segment) {
    if (segment == NULL) {
        cpu->window.valid = 0;
        return;
    }
    cpu->window.start = segment->start;
    cpu->window.end = segment->end;
    cpu->window.host = segment->host;
    cpu->window.permissions = segment->permissions;
    cpu->window.valid = 1;
}

size_t xpider_window_offset(void) { return offsetof(xpider_cpu, window); }
size_t xpider_writes_offset(void) { return offsetof(xpider_cpu, data_writes); }

/* How many stores have landed in guest memory since the last call. A block
 * that writes raises the same counter from its own inlined path, so a caller
 * that mirrors memory can skip comparing it when nothing has been written. */
uint64_t xpider_take_writes(xpider_cpu *cpu) {
    uint64_t writes;
    if (cpu == NULL) return 0;
    writes = cpu->data_writes;
    cpu->data_writes = 0;
    return writes;
}

uint64_t *xpider_rip_pointer(xpider_cpu *cpu) {
    return cpu == NULL ? NULL : &cpu->rip;
}

/* Returns 1 once if a store has landed in an executable segment since the last
 * call, and clears it. The code generator drops its blocks when it sees this. */
int xpider_take_code_written(xpider_cpu *cpu) {
    int written;
    if (cpu == NULL) return 0;
    written = cpu->code_written;
    cpu->code_written = 0;
    return written;
}

static void raise_fault(xpider_cpu *cpu, int code, uint64_t address) {
    cpu->fault = code;
    cpu->fault_address = address;
    cpu->fault_rip = cpu->rip;
}

static int fetch8(xpider_cpu *cpu, uint8_t *out) {
    struct segment *segment = find_segment(cpu, cpu->rip, 1, XPIDER_PERM_EXEC);
    if (segment == NULL) {
        raise_fault(cpu, XPIDER_FAULT_FETCH, cpu->rip);
        return 0;
    }
    *out = segment->host[cpu->rip - segment->start];
    cpu->rip += 1;
    return 1;
}

static int fetch_n(xpider_cpu *cpu, unsigned count, uint64_t *out) {
    unsigned index;
    uint8_t byte;
    uint64_t value = 0;
    for (index = 0; index < count; index++) {
        if (!fetch8(cpu, &byte)) return 0;
        value |= (uint64_t)byte << (8 * index);
    }
    *out = value;
    return 1;
}

static int fetch_signed(xpider_cpu *cpu, unsigned count, int64_t *out) {
    uint64_t raw;
    if (!fetch_n(cpu, count, &raw)) return 0;
    if (count == 1) *out = (int8_t)raw;
    else if (count == 2) *out = (int16_t)raw;
    else if (count == 4) *out = (int32_t)(uint32_t)raw;
    else *out = (int64_t)raw;
    return 1;
}

static int load_n(xpider_cpu *cpu, uint64_t address, unsigned count, uint64_t *out) {
    struct segment *segment = find_segment(cpu, address, (size_t)count,
                                           XPIDER_PERM_READ);
    const uint8_t *host;
    unsigned index;
    uint64_t value = 0;
    if (segment == NULL) {
        update_window(cpu, NULL);
        raise_fault(cpu, XPIDER_FAULT_READ, address);
        return 0;
    }
    update_window(cpu, segment);
    host = segment->host + (address - segment->start);
    for (index = 0; index < count; index++)
        value |= (uint64_t)host[index] << (8 * index);
    *out = value;
    return 1;
}

static int store_n(xpider_cpu *cpu, uint64_t address, unsigned count, uint64_t value) {
    struct segment *segment = find_segment(cpu, address, (size_t)count,
                                           XPIDER_PERM_WRITE);
    uint8_t *host;
    unsigned index;
    if (segment == NULL) {
        update_window(cpu, NULL);
        raise_fault(cpu, XPIDER_FAULT_WRITE, address);
        return 0;
    }
    update_window(cpu, segment);
    /* A write into a segment that holds code is what makes a compiled block
     * stale, and it is recorded here because every such store is routed
     * through this function: the block's inlined path refuses to store into a
     * segment with the execute right. */
    if ((segment->permissions & XPIDER_PERM_EXEC) != 0) cpu->code_written = 1;
    cpu->data_writes += 1;
    host = segment->host + (address - segment->start);
    for (index = 0; index < count; index++)
        host[index] = (uint8_t)(value >> (8 * index));
    return 1;
}

int xpider_memory_read(xpider_cpu *cpu, uint64_t address, unsigned width,
                       uint64_t *out) {
    if (cpu == NULL || out == NULL) return 0;
    if (width != 8 && width != 16 && width != 32 && width != 64) return 0;
    return load_n(cpu, address, width / 8, out);
}

int xpider_memory_write(xpider_cpu *cpu, uint64_t address, unsigned width,
                        uint64_t value) {
    if (cpu == NULL) return 0;
    if (width != 8 && width != 16 && width != 32 && width != 64) return 0;
    return store_n(cpu, address, width / 8, value);
}


/* Integer registers. A 32-bit result zero-extends; 8- and 16-bit writes only
 * replace the addressed byte or word. */
static void write_reg(xpider_cpu *cpu, int index, uint64_t value, unsigned width) {
    if (width >= 64) cpu->regs[index] = value;
    else if (width == 32) cpu->regs[index] = value & 0xFFFFFFFFu;
    else if (width == 16)
        cpu->regs[index] = (cpu->regs[index] & ~(uint64_t)0xFFFF) | (value & 0xFFFF);
    else cpu->regs[index] = (cpu->regs[index] & ~(uint64_t)0xFF) | (value & 0xFF);
}

static unsigned read_byte_reg(const xpider_cpu *cpu, int index, unsigned rex) {
    if (rex == 0 && index >= 4 && index <= 7)
        return (unsigned)((cpu->regs[index - 4] >> 8) & 0xFF);
    return (unsigned)(cpu->regs[index] & 0xFF);
}

static void write_byte_reg(xpider_cpu *cpu, int index, unsigned rex, unsigned value) {
    value &= 0xFF;
    if (rex == 0 && index >= 4 && index <= 7)
        cpu->regs[index - 4] = (cpu->regs[index - 4] & ~(uint64_t)0xFF00)
                               | ((uint64_t)value << 8);
    else
        cpu->regs[index] = (cpu->regs[index] & ~(uint64_t)0xFF) | (uint64_t)value;
}

static void set_flag(xpider_cpu *cpu, unsigned mask, int on) {
    if (on) cpu->flags |= mask;
    else cpu->flags &= ~mask;
}

static int get_flag(const xpider_cpu *cpu, unsigned mask) {
    return (cpu->flags & mask) != 0;
}

static void set_result_flags(xpider_cpu *cpu, uint64_t result, unsigned width) {
    unsigned bit, parity = 0;
    result &= width_mask(width);
    set_flag(cpu, XPIDER_FLAG_ZF, result == 0);
    set_flag(cpu, XPIDER_FLAG_SF, (result & ((uint64_t)1 << (width - 1))) != 0);
    for (bit = 0; bit < 8; bit++) parity ^= (unsigned)((result >> bit) & 1);
    set_flag(cpu, XPIDER_FLAG_PF, parity == 0);
}

#define ARITH_ADD 0
#define ARITH_OR 1
#define ARITH_AND 2
#define ARITH_SUB 3
#define ARITH_XOR 4
#define ARITH_CMP 5
#define ARITH_TEST 6

/* The interpreter's flag model, reproduced exactly: CF is the unsigned carry
 * or borrow, OF the signed overflow, ZF/SF/PF describe the truncated result. */
static uint64_t arith(xpider_cpu *cpu, int kind, uint64_t left, uint64_t right,
                      unsigned width) {
    uint64_t mask = width_mask(width);
    uint64_t sign = (uint64_t)1 << (width - 1);
    uint64_t result;
    left &= mask;
    right &= mask;
    if (kind == ARITH_ADD) {
        result = (left + right) & mask;
        set_flag(cpu, XPIDER_FLAG_CF, result < left);
        set_flag(cpu, XPIDER_FLAG_OF,
                 ((~(left ^ right) & (left ^ result)) & sign) != 0);
    } else if (kind == ARITH_SUB || kind == ARITH_CMP) {
        result = (left - right) & mask;
        set_flag(cpu, XPIDER_FLAG_CF, left < right);
        set_flag(cpu, XPIDER_FLAG_OF,
                 (((left ^ right) & (left ^ result)) & sign) != 0);
    } else {
        if (kind == ARITH_AND || kind == ARITH_TEST) result = left & right;
        else if (kind == ARITH_OR) result = left | right;
        else result = left ^ right;
        result &= mask;
        set_flag(cpu, XPIDER_FLAG_CF, 0);
        set_flag(cpu, XPIDER_FLAG_OF, 0);
    }
    set_result_flags(cpu, result, width);
    return result;
}

/* Read and write through the checked data path. Leave executable writes
 * to the interpreter; an emitted block may contain already-decoded bytes. */
static int update_arith_memory(xpider_cpu *cpu, uint64_t address,
                               unsigned width, uint64_t right, int kind,
                               int preserve_carry) {
    uint64_t left, result;
    unsigned original_flags;
    if (cpu == NULL || (width != 32 && width != 64)) return 0;
    if (!load_n(cpu, address, width / 8, &left)) return 0;
    if ((cpu->window.permissions & XPIDER_PERM_EXEC) != 0) {
        raise_fault(cpu, XPIDER_FAULT_UNSUPPORTED, address);
        return 0;
    }
    original_flags = cpu->flags;
    result = arith(cpu, kind, left, right, width);
    if (store_n(cpu, address, width / 8, result)) {
        if (preserve_carry) set_flag(cpu, XPIDER_FLAG_CF, original_flags & XPIDER_FLAG_CF);
        return 1;
    }
    cpu->flags = original_flags;
    return 0;
}

int xpider_add_memory_immediate(xpider_cpu *cpu, uint64_t address,
                                unsigned width, uint64_t immediate) {
    return update_arith_memory(cpu, address, width, immediate, ARITH_ADD, 0);
}

int xpider_incdec_memory(xpider_cpu *cpu, uint64_t address,
                         unsigned width, uint64_t decrement) {
    return update_arith_memory(cpu, address, width, 1,
                               decrement ? ARITH_SUB : ARITH_ADD, 1);
}

#define SHIFT_SHL 4
#define SHIFT_SHR 5
#define SHIFT_SAR 7

static uint64_t shift_value(xpider_cpu *cpu, int kind, uint64_t value,
                            unsigned count, unsigned width) {
    uint64_t mask = width_mask(width);
    uint64_t sign = (uint64_t)1 << (width - 1);
    uint64_t result;
    int carry;
    value &= mask;
    if (count >= width) {
        /* The runtime documents its own answer for an over-long shift. */
        result = (kind == SHIFT_SAR && (value & sign) != 0) ? mask : 0;
        set_result_flags(cpu, result, width);
        return result;
    }
    if (kind == SHIFT_SHL) {
        carry = (int)((value >> (width - count)) & 1);
        result = (value << count) & mask;
        if (count == 1)
            set_flag(cpu, XPIDER_FLAG_OF, ((result & sign) != 0) != (carry != 0));
    } else if (kind == SHIFT_SHR) {
        carry = (int)((value >> (count - 1)) & 1);
        result = value >> count;
        if (count == 1) set_flag(cpu, XPIDER_FLAG_OF, (value & sign) != 0);
    } else {
        int64_t signed_value;
        carry = (int)((value >> (count - 1)) & 1);
        if (value & sign) signed_value = (int64_t)(value | ~mask);
        else signed_value = (int64_t)value;
        result = (uint64_t)(signed_value >> count) & mask;
        if (count == 1) set_flag(cpu, XPIDER_FLAG_OF, 0);
    }
    set_flag(cpu, XPIDER_FLAG_CF, carry);
    set_result_flags(cpu, result, width);
    return result;
}

static int condition_met(const xpider_cpu *cpu, unsigned code) {
    int cf = get_flag(cpu, XPIDER_FLAG_CF);
    int pf = get_flag(cpu, XPIDER_FLAG_PF);
    int zf = get_flag(cpu, XPIDER_FLAG_ZF);
    int sf = get_flag(cpu, XPIDER_FLAG_SF);
    int of = get_flag(cpu, XPIDER_FLAG_OF);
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

/* INC/DEC keep the carry flag, unlike ADD/SUB. */

/* ROL (kind 0) and ROR (kind 1). Only CF changes, plus OF for a count of one;
 * ZF, SF and PF keep their previous values, as the interpreter documents. */
static uint64_t rotate_value(xpider_cpu *cpu, int kind, uint64_t value,
                             unsigned count, unsigned width) {
    uint64_t mask = width_mask(width);
    uint64_t sign = (uint64_t)1 << (width - 1);
    uint64_t result;
    int carry;
    value &= mask;
    count %= width;
    if (kind == 0) {
        result = count ? (((value << count) | (value >> (width - count))) & mask)
                       : value;
        carry = (int)(result & 1);
        if (count == 1)
            set_flag(cpu, XPIDER_FLAG_OF,
                     ((result & sign) != 0) ^ (carry != 0));
    } else {
        result = count ? (((value >> count) | (value << (width - count))) & mask)
                       : value;
        carry = (result & sign) != 0;
        if (count == 1)
            set_flag(cpu, XPIDER_FLAG_OF,
                     ((result & sign) != 0) ^ ((result & (sign >> 1)) != 0));
    }
    set_flag(cpu, XPIDER_FLAG_CF, carry != 0);
    return result;
}

static uint64_t inc_dec(xpider_cpu *cpu, uint64_t value, unsigned width, int increment) {
    unsigned carry = cpu->flags & XPIDER_FLAG_CF;
    uint64_t result = arith(cpu, increment ? ARITH_ADD : ARITH_SUB, value, 1, width);
    set_flag(cpu, XPIDER_FLAG_CF, carry != 0);
    return result;
}

/* Full 64x64 to 128-bit unsigned product without platform intrinsics. */
static void mul_u64(uint64_t left, uint64_t right, uint64_t *high, uint64_t *low) {
    uint64_t a0 = left & 0xFFFFFFFFu, a1 = left >> 32;
    uint64_t b0 = right & 0xFFFFFFFFu, b1 = right >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t middle = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    *low = (p00 & 0xFFFFFFFFu) | (middle << 32);
    *high = p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
}

static uint64_t imul_product(xpider_cpu *cpu, uint64_t left_raw, uint64_t right_raw,
                             unsigned width) {
    uint64_t mask = width_mask(width);
    uint64_t sign = (uint64_t)1 << (width - 1);
    uint64_t high, low;
    int64_t left = (int64_t)(left_raw & mask);
    int64_t right = (int64_t)(right_raw & mask);
    int overflow;
    if (width < 64) {
        if ((uint64_t)left & sign) left -= (int64_t)(sign << 1);
        if ((uint64_t)right & sign) right -= (int64_t)(sign << 1);
    }
    mul_u64((uint64_t)left, (uint64_t)right, &high, &low);
    if (width < 64) {
        int64_t product = left * right;
        int64_t limit = (int64_t)sign;
        overflow = !(product >= -limit && product <= limit - 1);
    } else {
        int negative = (left < 0) != (right < 0);
        if (!negative) overflow = !(high == 0 && (low >> 63) == 0);
        else overflow = !(high == ~(uint64_t)0 && (low >> 63) == 1);
    }
    set_flag(cpu, XPIDER_FLAG_CF, overflow);
    set_flag(cpu, XPIDER_FLAG_OF, overflow);
    return low & mask;
}

/* Product of two operands widened to twice their width: the high and low
 * halves of the result the one-operand MUL/IMUL forms leave in RDX:RAX. */
static void widen_product(uint64_t left, uint64_t right, uint64_t *high,
                          uint64_t *low, unsigned width) {
    if (width >= 64) {
        mul_u64(left, right, high, low);
        return;
    }
    {
        uint64_t mask = width_mask(width);
        uint64_t product = (left & mask) * (right & mask);
        *high = (product >> width) & mask;
        *low = product & mask;
    }
}

/* Unsigned division of a 128-bit dividend by a 64-bit divisor. Returns 0 when
 * the quotient would not fit in 64 bits. Shift and subtract, which is slow but
 * portable and only ever runs for one instruction. */
static int divmod128(uint64_t high, uint64_t low, uint64_t divisor,
                     uint64_t *quotient, uint64_t *remainder) {
    uint64_t q = 0, r = 0;
    int bit;
    if (divisor == 0) return 0;
    if (high >= divisor) return 0;
    for (bit = 127; bit >= 0; bit--) {
        uint64_t next = bit >= 64 ? ((high >> (bit - 64)) & 1) : ((low >> bit) & 1);
        int carry = (int)((r >> 63) & 1);
        r = (r << 1) | next;
        if (carry || r >= divisor) {
            r -= divisor;
            if (bit < 64) q |= (uint64_t)1 << bit;
        }
    }
    *quotient = q;
    *remainder = r;
    return 1;
}

#define OP_REG 0
#define OP_MEM 1
#define OP_RIP 2

struct operand {
    int kind;
    int reg;
    int base;
    int index;
    unsigned scale;
    int64_t displacement;
};

/* Decode a ModRM byte plus its SIB and displacement, exactly as the Python
 * recompiler does, including RIP-relative addressing. Returns 0 on a fault. */
static int decode_modrm(xpider_cpu *cpu, unsigned rex, int *reg_out,
                        struct operand *op) {
    uint8_t modrm, sib;
    unsigned mod, rm_bits, index_bits, base_bits;
    int64_t displacement = 0, extra;
    if (!fetch8(cpu, &modrm)) return 0;
    mod = (unsigned)(modrm >> 6);
    *reg_out = (int)((modrm >> 3) & 7) | ((rex & 4) ? 8 : 0);
    rm_bits = (unsigned)(modrm & 7);
    op->base = -1;
    op->index = -1;
    op->scale = 1;
    op->displacement = 0;
    if (mod == 3) {
        op->kind = OP_REG;
        op->reg = (int)rm_bits | ((rex & 1) ? 8 : 0);
        return 1;
    }
    op->kind = OP_MEM;
    if (rm_bits == 4) {
        if (!fetch8(cpu, &sib)) return 0;
        op->scale = (unsigned)1 << (sib >> 6);
        index_bits = (unsigned)((sib >> 3) & 7);
        base_bits = (unsigned)(sib & 7);
        if (index_bits != 4 || (rex & 2))
            op->index = (int)index_bits | ((rex & 2) ? 8 : 0);
        if (mod == 0 && base_bits == 5) {
            if (!fetch_signed(cpu, 4, &displacement)) return 0;
        } else {
            op->base = (int)base_bits | ((rex & 1) ? 8 : 0);
        }
    } else if (mod == 0 && rm_bits == 5) {
        if (!fetch_signed(cpu, 4, &displacement)) return 0;
        op->kind = OP_RIP;
        op->displacement = displacement;
        return 1;
    } else {
        op->base = (int)rm_bits | ((rex & 1) ? 8 : 0);
    }
    if (mod == 1) {
        if (!fetch_signed(cpu, 1, &extra)) return 0;
        displacement += extra;
    } else if (mod == 2) {
        if (!fetch_signed(cpu, 4, &extra)) return 0;
        displacement += extra;
    }
    op->displacement = displacement;
    return 1;
}

static uint64_t address_of(const xpider_cpu *cpu, const struct operand *op,
                           uint64_t next_rip) {
    uint64_t address;
    if (op->kind == OP_RIP) return next_rip + (uint64_t)op->displacement;
    address = (uint64_t)op->displacement;
    if (op->base >= 0) address += cpu->regs[op->base];
    if (op->index >= 0) address += cpu->regs[op->index] * (uint64_t)op->scale;
    return address;
}

static int read_operand(xpider_cpu *cpu, const struct operand *op, unsigned width,
                        uint64_t next_rip, uint64_t *out) {
    if (op->kind == OP_REG) {
        *out = cpu->regs[op->reg] & width_mask(width);
        return 1;
    }
    return load_n(cpu, address_of(cpu, op, next_rip), width / 8, out);
}

static int write_operand(xpider_cpu *cpu, const struct operand *op, unsigned width,
                         uint64_t next_rip, uint64_t value) {
    if (op->kind == OP_REG) {
        write_reg(cpu, op->reg, value, width);
        return 1;
    }
    return store_n(cpu, address_of(cpu, op, next_rip), width / 8, value);
}

/* Validate a memory destination before any flag changes, like the CPU does. */
static int guard_operand(xpider_cpu *cpu, const struct operand *op, unsigned width,
                         uint64_t next_rip) {
    if (op->kind == OP_REG) return 1;
    if (find_segment(cpu, address_of(cpu, op, next_rip), width / 8,
                     XPIDER_PERM_WRITE) == NULL) {
        raise_fault(cpu, XPIDER_FAULT_WRITE, address_of(cpu, op, next_rip));
        return 0;
    }
    return 1;
}

static int read_byte_operand(xpider_cpu *cpu, const struct operand *op,
                             unsigned rex, uint64_t next_rip, unsigned *out) {
    uint64_t value = 0;
    if (op->kind == OP_REG) {
        *out = read_byte_reg(cpu, op->reg, rex);
        return 1;
    }
    if (!load_n(cpu, address_of(cpu, op, next_rip), 1, &value)) return 0;
    *out = (unsigned)(value & 0xFF);
    return 1;
}

static int write_byte_operand(xpider_cpu *cpu, const struct operand *op,
                              unsigned rex, uint64_t next_rip, unsigned value) {
    if (op->kind == OP_REG) {
        write_byte_reg(cpu, op->reg, rex, value);
        return 1;
    }
    return store_n(cpu, address_of(cpu, op, next_rip), 1, value & 0xFF);
}

static int push_value(xpider_cpu *cpu, uint64_t value) {
    uint64_t rsp = cpu->regs[4] - 8;
    cpu->regs[4] = rsp;
    return store_n(cpu, rsp, 8, value);
}

static int pop_value(xpider_cpu *cpu, uint64_t *out) {
    uint64_t rsp = cpu->regs[4];
    if (!load_n(cpu, rsp, 8, out)) return 0;
    cpu->regs[4] = rsp + 8;
    return 1;
}

static int alu_kind(unsigned extension) {
    switch (extension & 7) {
    case 0: return ARITH_ADD;
    case 1: return ARITH_OR;
    case 4: return ARITH_AND;
    case 5: return ARITH_SUB;
    case 6: return ARITH_XOR;
    case 7: return ARITH_CMP;
    default: return -1;
    }
}

/* ADD/OR/AND/SUB/XOR/CMP/TEST in both the r/m,r and r,r/m directions. */
static int run_alu_form(xpider_cpu *cpu, unsigned opcode, unsigned rex,
                        unsigned width) {
    struct operand op;
    uint64_t next_rip, result;
    int reg;
    int kind = (opcode == 0x84 || opcode == 0x85) ? ARITH_TEST : alu_kind(opcode >> 3);
    int source_is_reg = (opcode & 2) != 0;
    int byte_form = (opcode & 1) == 0;
    if (kind < 0) return -1;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (byte_form) {
        unsigned left = 0, right = 0;
        if (source_is_reg) {
            if (!read_byte_operand(cpu, &op, rex, next_rip, &right)) return 0;
            left = read_byte_reg(cpu, reg, rex);
        } else {
            if (!read_byte_operand(cpu, &op, rex, next_rip, &left)) return 0;
            right = read_byte_reg(cpu, reg, rex);
        }
        result = arith(cpu, kind, left, right, 8);
        if (kind != ARITH_CMP && kind != ARITH_TEST) {
            if (source_is_reg) write_byte_reg(cpu, reg, rex, (unsigned)result);
            else if (!write_byte_operand(cpu, &op, rex, next_rip,
                                         (unsigned)result)) return 0;
        }
        return 1;
    }
    {
        uint64_t left, right;
        if (source_is_reg) {
            if (!read_operand(cpu, &op, width, next_rip, &right)) return 0;
            left = cpu->regs[reg] & width_mask(width);
        } else {
            if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
            right = cpu->regs[reg] & width_mask(width);
        }
        result = arith(cpu, kind, left, right, width);
        if (kind != ARITH_CMP && kind != ARITH_TEST) {
            if (source_is_reg) write_reg(cpu, reg, result, width);
            else if (!write_operand(cpu, &op, width, next_rip, result)) return 0;
        }
        return 1;
    }
}
/* The one-operand multiply and divide forms, given the operand's value.
 * The byte forms stay in the decoder, which is the only place that can read
 * a byte operand. The return codes are the decoder's: 1 when it completed,
 * and negative codes the caller turns into faults. */
static int group3_wide(xpider_cpu *cpu, unsigned extension, uint64_t value,
                       unsigned width) {
    if (extension == 4 || extension == 5) {
        uint64_t high = 0, low = 0;
        int overflow;
        if (extension == 4) {
            widen_product(cpu->regs[0] & width_mask(width), value,
                          &high, &low, width);
            overflow = high != 0;
        } else {
            int64_t signed_left = signed_of(cpu->regs[0], width);
            int64_t signed_right = signed_of(value, width);
            widen_product((uint64_t)signed_left, (uint64_t)signed_right,
                          &high, &low, width);
            if (width >= 64)
                overflow = !((high == 0 && (low >> 63) == 0)
                             || (high == ~(uint64_t)0 && (low >> 63) == 1));
            else
                overflow = signed_left * signed_right
                           != signed_of(low, width);
        }
        write_reg(cpu, 0, low, width);
        write_reg(cpu, 2, high, width);
        set_flag(cpu, XPIDER_FLAG_CF, overflow);
        set_flag(cpu, XPIDER_FLAG_OF, overflow);
        return 1;
    }
    if (extension == 6 || extension == 7) {
        uint64_t divisor, quotient = 0, remainder = 0;
        uint64_t dividend_high, dividend_low;
        int negative_dividend, negative_divisor;
        if (width == 8) return -1;
        divisor = value & width_mask(width);
        dividend_high = cpu->regs[2] & width_mask(width);
        dividend_low = cpu->regs[0] & width_mask(width);
        if (extension == 6) {
            if (divisor == 0) return -2;
            if (width >= 64) {
                if (!divmod128(dividend_high, dividend_low, divisor,
                               &quotient, &remainder)) return -2;
            } else {
                uint64_t dividend = (dividend_high << width)
                                    | dividend_low;
                if (dividend_high >= divisor) return -2;
                quotient = dividend / divisor;
                remainder = dividend % divisor;
            }
        } else {
            negative_divisor = (int)((divisor >> (width - 1)) & 1);
            negative_dividend = (int)((dividend_high >> (width - 1)) & 1);
            if (negative_divisor)
                divisor = (0 - divisor) & width_mask(width);
            if (negative_dividend) {
                if (width >= 64) {
                    dividend_low = ~dividend_low + 1;
                    dividend_high = ~dividend_high + (dividend_low == 0 ? 1 : 0);
                } else {
                    uint64_t dividend = ((dividend_high << width)
                                         | dividend_low);
                    dividend = (0 - dividend)
                               & (((uint64_t)1 << (2 * width)) - 1);
                    dividend_high = (dividend >> width)
                                    & width_mask(width);
                    dividend_low = dividend & width_mask(width);
                }
            }
            if (divisor == 0) return -2;
            if (width >= 64) {
                if (!divmod128(dividend_high, dividend_low, divisor,
                               &quotient, &remainder)) return -2;
            } else {
                uint64_t dividend = (dividend_high << width)
                                    | dividend_low;
                if (dividend_high >= divisor) return -2;
                quotient = dividend / divisor;
                remainder = dividend % divisor;
            }
            if (negative_dividend != negative_divisor) {
                uint64_t limit = (uint64_t)1 << (width - 1);
                if (quotient > limit) return -2;
                quotient = (0 - quotient) & width_mask(width);
            } else if (quotient
                       > (((uint64_t)1 << (width - 1)) - 1)) {
                return -2;
            }
            if (negative_dividend && remainder != 0)
                remainder = (0 - remainder) & width_mask(width);
        }
        write_reg(cpu, 0, quotient, width);
        write_reg(cpu, 2, remainder, width);
        return 1;
    }
    return -1;
}

int xpider_group3(xpider_cpu *cpu, unsigned extension, uint64_t value,
                  unsigned width) {
    int outcome;
    if (cpu == NULL) return 0;
    outcome = group3_wide(cpu, extension, value, width);
    if (outcome < 0) {
        /* The same mapping the decoder uses, so a block and an interpreted
         * instruction report the same fault. */
        raise_fault(cpu, outcome == -2 ? XPIDER_FAULT_DIVIDE
                                       : XPIDER_FAULT_UNSUPPORTED,
                    cpu->last_instruction);
        return 0;
    }
    return outcome;
}

/* The ModRM groups: immediate arithmetic, shifts, NOT/NEG, INC/DEC, PUSH/POP,
 * indirect CALL/JMP and MOV r/m, imm32. */
static int run_group(xpider_cpu *cpu, unsigned opcode, unsigned rex,
                     unsigned width) {
    struct operand op;
    uint64_t next_rip, left = 0, result;
    int reg, extension;
    int64_t immediate;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    extension = reg & 7;
    next_rip = cpu->rip;

    if (opcode == 0x80 || opcode == 0x81 || opcode == 0x83) {
        int kind = alu_kind((unsigned)extension);
        unsigned size = opcode == 0x81 ? 4 : 1;
        if (kind < 0) return -1;
        if (!fetch_signed(cpu, size, &immediate)) return 0;
        next_rip = cpu->rip;
        if (opcode == 0x80) {
            unsigned current;
            if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
            result = arith(cpu, kind, current, (uint64_t)immediate & 0xFF, 8);
            if (kind != ARITH_CMP
                    && !write_byte_operand(cpu, &op, rex, next_rip,
                                           (unsigned)result)) return 0;
            return 1;
        }
        if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
        result = arith(cpu, kind, left, (uint64_t)immediate & width_mask(width),
                       width);
        if (kind != ARITH_CMP
                && !write_operand(cpu, &op, width, next_rip, result)) return 0;
        return 1;
    }

    if (opcode == 0xC0 || opcode == 0xC1 || opcode == 0xD0 || opcode == 0xD1
            || opcode == 0xD2 || opcode == 0xD3) {
        int byte_form = opcode == 0xC0 || opcode == 0xD0 || opcode == 0xD2;
        unsigned count;
        int rotate = extension == 0 || extension == 1;
        if (!rotate && extension != SHIFT_SHL && extension != SHIFT_SHR
                && extension != SHIFT_SAR) return -1;
        if (opcode == 0xC0 || opcode == 0xC1) {
            uint8_t raw = 0;
            if (!fetch8(cpu, &raw)) return 0;
            count = raw;
        } else if (opcode == 0xD0 || opcode == 0xD1) {
            count = 1;
        } else {
            count = (unsigned)(cpu->regs[1] & 0xFF);
        }
        next_rip = cpu->rip;
        count &= byte_form ? 0x1F : (width == 64 ? 0x3F : 0x1F);
        if (byte_form) {
            unsigned current;
            if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
            if (!guard_operand(cpu, &op, 8, next_rip)) return 0;
            if (!count) result = current;
            else if (rotate) result = rotate_value(cpu, extension, current,
                                                    count, 8);
            else result = shift_value(cpu, extension, current, count, 8);
            if (!write_byte_operand(cpu, &op, rex, next_rip,
                                    (unsigned)result)) return 0;
            return 1;
        }
        if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
        if (!guard_operand(cpu, &op, width, next_rip)) return 0;
        if (!count) result = left;
        else if (rotate) result = rotate_value(cpu, extension, left, count, width);
        else result = shift_value(cpu, extension, left, count, width);
        if (!write_operand(cpu, &op, width, next_rip, result)) return 0;
        return 1;
    }

    if (opcode == 0xF6 || opcode == 0xF7) {
        unsigned operand_width = opcode == 0xF6 ? 8 : width;
        unsigned current;
        if (extension == 0) {
            if (!fetch_signed(cpu, opcode == 0xF6 ? 1 : 4, &immediate)) return 0;
            next_rip = cpu->rip;
            if (operand_width == 8) {
                if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
                arith(cpu, ARITH_TEST, current, (uint64_t)immediate & 0xFF, 8);
            } else {
                if (!read_operand(cpu, &op, operand_width, next_rip, &left)) return 0;
                arith(cpu, ARITH_TEST, left,
                      (uint64_t)immediate & width_mask(operand_width),
                      operand_width);
            }
            return 1;
        }
        if (extension == 4 || extension == 5) {
            if (operand_width == 8) {
                int64_t product;
                int overflow;
                if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
                if (extension == 4) {
                    product = (int64_t)(read_byte_reg(cpu, 0, rex))
                              * (int64_t)current;
                    overflow = product > 0xFF;
                } else {
                    product = (int64_t)(int8_t)read_byte_reg(cpu, 0, rex)
                              * (int64_t)(int8_t)current;
                    overflow = !(product >= -0x80 && product <= 0x7F);
                }
                cpu->regs[0] = (cpu->regs[0] & ~(uint64_t)0xFFFF)
                               | ((uint64_t)product & 0xFFFF);
                set_flag(cpu, XPIDER_FLAG_CF, overflow);
                set_flag(cpu, XPIDER_FLAG_OF, overflow);
                return 1;
            }
            if (!read_operand(cpu, &op, operand_width, next_rip, &left)) return 0;
            return group3_wide(cpu, extension, left, operand_width);
        }
        if (extension == 6 || extension == 7) {
            if (operand_width == 8) return -1;
            if (!read_operand(cpu, &op, operand_width, next_rip, &left)) return 0;
            return group3_wide(cpu, extension, left, operand_width);
        }
        if (extension != 2 && extension != 3) return -1;
        if (operand_width == 8) {
            if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
            if (extension == 2) {
                if (!write_byte_operand(cpu, &op, rex, next_rip,
                                        ~current & 0xFF)) return 0;
                return 1;
            }
            result = (uint64_t)(-(int)current) & 0xFF;
            if (!write_byte_operand(cpu, &op, rex, next_rip,
                                    (unsigned)result)) return 0;
            set_flag(cpu, XPIDER_FLAG_CF, current != 0);
            set_flag(cpu, XPIDER_FLAG_OF, current == 0x80);
            set_result_flags(cpu, result, 8);
            return 1;
        }
        if (!read_operand(cpu, &op, operand_width, next_rip, &left)) return 0;
        if (!guard_operand(cpu, &op, operand_width, next_rip)) return 0;
        if (extension == 2) {
            result = ~left & width_mask(operand_width);
            if (!write_operand(cpu, &op, operand_width, next_rip,
                               result)) return 0;
            return 1;
        }
        result = (uint64_t)(-(int64_t)left) & width_mask(operand_width);
        if (!write_operand(cpu, &op, operand_width, next_rip, result)) return 0;
        set_flag(cpu, XPIDER_FLAG_CF, left != 0);
        set_flag(cpu, XPIDER_FLAG_OF,
                 left == ((uint64_t)1 << (operand_width - 1)));
        set_result_flags(cpu, result, operand_width);
        return 1;
    }

    if (opcode == 0xFE) {
        unsigned current;
        if (extension != 0 && extension != 1) return -1;
        if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
        result = inc_dec(cpu, current, 8, extension == 0);
        if (!write_byte_operand(cpu, &op, rex, next_rip,
                                (unsigned)result)) return 0;
        return 1;
    }

    if (opcode == 0x8F) {
        uint64_t rsp = cpu->regs[4];
        if (extension != 0) return -1;
        if (!load_n(cpu, rsp, 8, &left)) return 0;
        if (!guard_operand(cpu, &op, 64, next_rip)) return 0;
        cpu->regs[4] = rsp + 8;
        if (!write_operand(cpu, &op, 64, next_rip, left)) return 0;
        return 1;
    }

    if (opcode == 0xFF) {
        if (extension == 0 || extension == 1) {
            if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
            result = inc_dec(cpu, left, width, extension == 0);
            if (!write_operand(cpu, &op, width, next_rip, result)) return 0;
            return 1;
        }
        if (extension == 2) {
            if (!read_operand(cpu, &op, 64, next_rip, &left)) return 0;
            if (!push_value(cpu, next_rip)) return 0;
            cpu->rip = left;
            return 1;
        }
        if (extension == 4) {
            if (!read_operand(cpu, &op, 64, next_rip, &left)) return 0;
            cpu->rip = left;
            return 1;
        }
        if (extension == 6) {
            if (!read_operand(cpu, &op, 64, next_rip, &left)) return 0;
            if (!push_value(cpu, left)) return 0;
            return 1;
        }
        return -1;
    }

    if (opcode == 0xC6) {
        if (extension != 0) return -1;
        if (!fetch_signed(cpu, 1, &immediate)) return 0;
        next_rip = cpu->rip;
        if (!write_byte_operand(cpu, &op, rex, next_rip,
                                (unsigned)immediate & 0xFF)) return 0;
        return 1;
    }
    if (opcode == 0xC7) {
        if (extension != 0) return -1;
        if (!fetch_signed(cpu, 4, &immediate)) return 0;
        next_rip = cpu->rip;
        if (!write_operand(cpu, &op, width, next_rip,
                           (uint64_t)immediate & width_mask(width))) return 0;
        return 1;
    }
    return -1;
}

static int run_sse(xpider_cpu *cpu, unsigned rex, unsigned mandatory,
                   unsigned second);
static int run_conversion(xpider_cpu *cpu, unsigned rex,
                          unsigned mandatory, unsigned second);
static uint64_t fp_to_int_round(uint64_t bits, unsigned fp_width,
                                unsigned dest_width, int truncate);
static int run_mpsad(xpider_cpu *cpu, unsigned rex, unsigned bits, int first);
static int run_fp_mask_compare(xpider_cpu *cpu, unsigned rex, unsigned bits,
                               int first, unsigned width, int scalar);
static int run_round_vector(xpider_cpu *cpu, unsigned rex, unsigned bits, int first, unsigned opcode);
static int run_lane_transfer_3a(xpider_cpu *cpu, unsigned rex, int first, unsigned opcode);
static int run_dot(xpider_cpu *cpu, unsigned rex, unsigned bits, int first,
                   unsigned lane_bits);
static int run_pcmpstr(xpider_cpu *cpu, unsigned rex, unsigned opcode, int vex);

/* The 0F escape: MOVZX/MOVSX, IMUL, SETcc, CMOVcc and the multi-byte NOP. */
/* Helpers defined below the dispatch table they are called from. */
static int run_bit_scan(xpider_cpu *cpu, unsigned rex, unsigned width,
                        unsigned second);
static int run_count_bits(xpider_cpu *cpu, unsigned rex, unsigned width,
                          unsigned second);
static int run_double_shift(xpider_cpu *cpu, unsigned rex, unsigned width,
                            unsigned second);
static int run_bit_test(xpider_cpu *cpu, unsigned rex, unsigned width,
                        unsigned second, int64_t offset);
static int run_string(xpider_cpu *cpu, uint64_t start, unsigned opcode,
                      unsigned rex, unsigned mandatory);

/* One mapping for the legacy 128-bit packed logical/integer opcodes.
 * run_sse separately enforces the mandatory prefix for each family. */
static int packed_xmm_kind(unsigned opcode) {
    switch (opcode) {
        case 0x54: case 0xDB: return XPIDER_VEC_AND;
        case 0x55: case 0xDF: return XPIDER_VEC_ANDN;
        case 0x56: case 0xEB: return XPIDER_VEC_OR;
        case 0x57: case 0xEF: return XPIDER_VEC_XOR;
        case 0xFC: return XPIDER_VEC_ADD8;
        case 0xFD: return XPIDER_VEC_ADD16;
        case 0xFE: return XPIDER_VEC_ADD32;
        case 0xD4: return XPIDER_VEC_ADD64;
        case 0xF8: return XPIDER_VEC_SUB8;
        case 0xF9: return XPIDER_VEC_SUB16;
        case 0xFA: return XPIDER_VEC_SUB32;
        case 0xFB: return XPIDER_VEC_SUB64;
        case 0x74: return XPIDER_VEC_EQ8;
        case 0x75: return XPIDER_VEC_EQ16;
        case 0x76: return XPIDER_VEC_EQ32;
        case 0x64: return XPIDER_VEC_GT8;
        case 0x65: return XPIDER_VEC_GT16;
        case 0x66: return XPIDER_VEC_GT32;
        case 0xDA: return XPIDER_VEC_MINUB;
        case 0xDE: return XPIDER_VEC_MAXUB;
        case 0xEA: return XPIDER_VEC_MINSW;
        case 0xEE: return XPIDER_VEC_MAXSW;
        case 0xE0: return XPIDER_VEC_AVG8;
        case 0xE3: return XPIDER_VEC_AVG16;
        case 0xD5: return XPIDER_VEC_MULLO16;
        case 0xE4: return XPIDER_VEC_MULHI_U16;
        case 0xE5: return XPIDER_VEC_MULHI_S16;
        case 0xF4: return XPIDER_VEC_MULUDQ;
        case 0xF5: return XPIDER_VEC_MADDWD;
        case 0xF6: return XPIDER_VEC_SADBW;
        case 0xEC: return XPIDER_VEC_SAT_FIRST;
        case 0xED: return XPIDER_VEC_SAT_FIRST + 1;
        case 0xDC: return XPIDER_VEC_SAT_FIRST + 2;
        case 0xDD: return XPIDER_VEC_SAT_FIRST + 3;
        case 0xE8: return XPIDER_VEC_SAT_FIRST + 4;
        case 0xE9: return XPIDER_VEC_SAT_FIRST + 5;
        case 0xD8: return XPIDER_VEC_SAT_FIRST + 6;
        case 0xD9: return XPIDER_VEC_SAT_FIRST + 7;
        case 0xD1: return XPIDER_VEC_COUNT_SHIFT_FIRST;
        case 0xE1: return XPIDER_VEC_COUNT_SHIFT_FIRST + 1;
        case 0xF1: return XPIDER_VEC_COUNT_SHIFT_FIRST + 2;
        case 0xD2: return XPIDER_VEC_COUNT_SHIFT_FIRST + 3;
        case 0xE2: return XPIDER_VEC_COUNT_SHIFT_FIRST + 4;
        case 0xF2: return XPIDER_VEC_COUNT_SHIFT_FIRST + 5;
        case 0xD3: return XPIDER_VEC_COUNT_SHIFT_FIRST + 6;
        case 0xF3: return XPIDER_VEC_COUNT_SHIFT_FIRST + 7;
        default: return -1;
    }
}

static int packed_narrow_kind(unsigned opcode) {
    switch (opcode) {
        case 0x63: return XPIDER_PACK_SSWB;
        case 0x67: return XPIDER_PACK_USWB;
        case 0x6B: return XPIDER_PACK_SSDW;
        default: return -1;
    }
}

static int packed_unpack_kind(unsigned opcode) {
    switch (opcode) {
        case 0x60: return 0;
        case 0x61: return 1;
        case 0x62: return 2;
        case 0x6C: return 3;
        case 0x68: return 4;
        case 0x69: return 5;
        case 0x6A: return 6;
        case 0x6D: return 7;
        default: return -1;
    }
}

/* 66 0F 38 horizontal packed integer operations, also used by VEX. */
static int horizontal_kind(unsigned opcode) {
    switch (opcode) {
        case 0x01: return XPIDER_VEC_HORIZONTAL_FIRST;
        case 0x02: return XPIDER_VEC_HORIZONTAL_FIRST + 1;
        case 0x03: return XPIDER_VEC_HORIZONTAL_FIRST + 2;
        case 0x05: return XPIDER_VEC_HORIZONTAL_FIRST + 3;
        case 0x06: return XPIDER_VEC_HORIZONTAL_FIRST + 4;
        case 0x07: return XPIDER_VEC_HORIZONTAL_FIRST + 5;
        default: return -1;
    }
}

static int packed_widen_kind(unsigned opcode) {
    if (opcode >= 0x20 && opcode <= 0x25)
        return (int)(XPIDER_VEC_WIDEN_FIRST + opcode - 0x20);
    if (opcode >= 0x30 && opcode <= 0x35)
        return (int)(XPIDER_VEC_WIDEN_FIRST + 6 + opcode - 0x30);
    return -1;
}

static int run_escaped(xpider_cpu *cpu, unsigned rex, unsigned width,
                       unsigned mandatory, unsigned operand16, unsigned repeat,
                       unsigned lock) {
    struct operand op;
    uint64_t next_rip, value, source;
    int64_t offset;
    uint8_t second;
    unsigned source_width;
    int reg;
    if (!fetch8(cpu, &second)) return 0;
    if (lock && (second == 0x2B || second == 0xE7 || second == 0xF7)) return -1;
    if ((second == 0x51 || second == 0x5D || second == 0x5F
            || second == 0x5B || second == 0xE6)
            && (lock || (operand16 && repeat))) return -1;
    if (second == 0xC7 && repeat == 0xF3) {
        uint8_t modrm;
        if (!fetch8(cpu, &modrm)) return 0;
        if (lock || (modrm & 0xF8) != 0xF8) return -1;
        /* Fixed synthetic auxiliary index; never execute host RDPID. */
        write_reg(cpu, (modrm & 7) | ((rex & 1) ? 8 : 0), 0, 64);
        return 1;
    }
    if (second == 0xC3) {
        /* MOVNTI: r32/r64 to one checked writable memory span. Cache
         * hints and write-combining hardware are not modeled. */
        if (mandatory || operand16 || repeat || lock) return -1;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if (op.kind == OP_REG) return -1;
        return write_operand(cpu, &op, width, cpu->rip, cpu->regs[reg]);
    }
    if (second == 0xD0 || second == 0x7C || second == 0x7D) {
        if (lock || !((operand16 && repeat == 0) || (!operand16 && repeat == 0xF2))) return -1;
        return run_sse(cpu, rex, mandatory, second);
    }
    if (second == 0xF0) {
        /* LDDQU: memory-only unaligned m128, no adjacent cache-line reads. */
        if (mandatory != 0xF2 || operand16 || lock) return -1;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if (op.kind == OP_REG) return -1;
        return xpider_xmm_move(cpu, address_of(cpu, &op, cpu->rip),
                               (unsigned)reg, XPIDER_XMM_LOAD);
    }
    if (second == 0x01 && !mandatory && !lock) {
        uint8_t third;
        if (!fetch8(cpu, &third)) return 0;
        if (third != 0xF9) return -1;
        write_reg(cpu, 0, cpu->tsc & UINT32_MAX, 32);
        write_reg(cpu, 2, cpu->tsc >> 32, 32);
        write_reg(cpu, 1, 0, 32); /* one synthetic logical processor */
        return 1;
    }
    if (second == 0x1F) {
        /* The multi-byte NOP is a no-op whatever prefixes it carries. */
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if ((reg & 7) != 0) return -1;
        return 1;
    }
    if (second == 0xC2)
        return run_fp_mask_compare(cpu, rex, 128, -1,
            mandatory == 0x66 || mandatory == 0xF2 ? 64 : 32,
            mandatory == 0xF2 || mandatory == 0xF3);
    if (second == 0x3A && mandatory == 0x66) {
        uint8_t third;
        if (!fetch8(cpu, &third)) return 0;
        if ((third >= 0x14 && third <= 0x17) || (third >= 0x20 && third <= 0x22))
            return run_lane_transfer_3a(cpu, rex, -1, third);
        if (third >= 0x08 && third <= 0x0B)
            return run_round_vector(cpu, rex, 128, -1, third);
        if (third >= 0x0C && third <= 0x0E) {
            uint8_t immediate;
            if (!decode_modrm(cpu, rex, &reg, &op) ||
                    !fetch8(cpu, &immediate)) return 0;
            return xpider_xmm_blend(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
                (unsigned)reg, ((third - 0x0Cu) << 8) | immediate |
                (op.kind == OP_REG ? 0 : XPIDER_BLEND_MEMORY));
        }
        if (third == 0x0F) {
            uint8_t immediate;
            if (!decode_modrm(cpu, rex, &reg, &op) ||
                    !fetch8(cpu, &immediate)) return 0;
            return xpider_xmm_alignr(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
                (unsigned)reg, immediate |
                (op.kind == OP_REG ? 0 : XPIDER_ALIGNR_MEMORY));
        }
        if (third >= 0x60 && third <= 0x63)
            return run_pcmpstr(cpu, rex, third, 0);
        if (third == 0x40 || third == 0x41)
            return run_dot(cpu, rex, 128, -1, third == 0x40 ? 32 : 64);
        if (third != 0x42) return -1;
        return run_mpsad(cpu, rex, 128, -1);
    }
    if (second == 0x38 &&
            (mandatory == 0 || mandatory == 0x66 || repeat == 0xF2 || repeat == 0xF3)) {
        uint8_t third;
        int kind;
        if (!fetch8(cpu, &third)) return 0;
        if (third == 0xF6) {
            unsigned scalar_width = (rex & 8) ? 64 : 32;
            unsigned flag;
            uint64_t mask, left, partial, result;
            int carry, incoming;
            if (lock || !((operand16 && repeat == 0) || (!operand16 && repeat == 0xF3)))
                return -1;
            flag = operand16 ? XPIDER_FLAG_CF : XPIDER_FLAG_OF;
            if (!decode_modrm(cpu, rex, &reg, &op) ||
                    !read_operand(cpu, &op, scalar_width, cpu->rip, &source)) return 0;
            mask = width_mask(scalar_width);
            left = cpu->regs[reg] & mask;
            incoming = (cpu->flags & flag) != 0;
            partial = (left + source) & mask;
            carry = partial < left;
            result = (partial + (unsigned)incoming) & mask;
            carry |= result < partial;
            write_reg(cpu, reg, result, scalar_width);
            set_flag(cpu, flag, carry);
            return 1;
        }
        if ((third == 0xF0 || third == 0xF1) && repeat != 0xF3) {
            unsigned scalar_width = (rex & 8) ? 64 : operand16 ? 16 : 32;
            unsigned bytes, i;
            uint64_t reversed = 0;
            if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
            if (repeat == 0xF2) {
                uint32_t crc = (uint32_t)cpu->regs[reg];
                if (third == 0xF0) {
                    unsigned byte;
                    if (!read_byte_operand(cpu, &op, rex, cpu->rip, &byte)) return 0;
                    source = byte;
                    bytes = 1;
                } else {
                    if (!read_operand(cpu, &op, scalar_width, cpu->rip, &source)) return 0;
                    bytes = scalar_width / 8;
                }
                /* The instruction takes and returns the raw accumulator. */
                for (i = 0; i < bytes; ++i) {
                    unsigned bit;
                    crc ^= (uint32_t)((source >> (i * 8)) & 0xFFu);
                    for (bit = 0; bit < 8; ++bit)
                        crc = (crc >> 1) ^ ((crc & 1u) ? 0x82F63B78u : 0u);
                }
                write_reg(cpu, reg, crc, 32);
                return 1;
            }
            if (op.kind == OP_REG) return -1;
            bytes = scalar_width / 8;
            if (third == 0xF0) {
                if (!read_operand(cpu, &op, scalar_width, cpu->rip, &source)) return 0;
            } else source = cpu->regs[reg] & width_mask(scalar_width);
            for (i = 0; i < bytes; ++i)
                reversed = (reversed << 8) | ((source >> (8 * i)) & 0xFFu);
            if (third == 0xF0) {
                write_reg(cpu, reg, reversed, scalar_width);
                return 1;
            }
            return write_operand(cpu, &op, scalar_width, cpu->rip, reversed);
        }
        if (mandatory != 0x66 || repeat == 0xF2) return -1;
        if (third == 0x10 || third == 0x14 || third == 0x15) {
            unsigned blend_kind = third == 0x10 ? 3u : third == 0x14 ? 4u : 5u;
            if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
            return xpider_xmm_blend(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
                (unsigned)reg, (blend_kind << 8) |
                (op.kind == OP_REG ? 0 : XPIDER_BLEND_MEMORY));
        }
        if (third == 0x17) {
            if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
            return xpider_xmm_ptest(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
                (unsigned)reg, op.kind != OP_REG);
        }
        if (third == 0x2A) {
            if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
            if (op.kind == OP_REG) return -1;
            return xpider_xmm_move(cpu, address_of(cpu, &op, cpu->rip),
                                   (unsigned)reg, XPIDER_XMM_LOAD | XPIDER_XMM_ALIGNED);
        }
        kind = third == 0x00 ? (int)XPIDER_VEC_PSHUFB :
               third == 0x04 ? (int)XPIDER_VEC_PMADDUBSW :
               third >= 0x1C && third <= 0x1E ? (int)(XPIDER_VEC_ABS8 + third - 0x1C) :
               third >= 0x08 && third <= 0x0B ? (int)(XPIDER_VEC_SIGN8 + third - 0x08) :
               third >= 0x38 && third <= 0x40 ? (int)(XPIDER_VEC_SSE41_FIRST + third - 0x38) :
               third == 0x28 ? (int)XPIDER_VEC_MULDQ :
               third == 0x29 ? (int)XPIDER_VEC_EQ64 :
               third == 0x37 ? (int)XPIDER_VEC_GT64 :
               third == 0x2B ? (int)XPIDER_VEC_PACKUSDW :
               third == 0x41 ? (int)XPIDER_VEC_MINPOSUW :
               packed_widen_kind(third) >= 0 ? packed_widen_kind(third) :
               horizontal_kind(third);
        if (kind < 0) return -1;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        return xpider_xmm_alu(cpu,
            op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
            (unsigned)reg, (unsigned)kind | (op.kind == OP_REG ? 0 : XPIDER_VEC_MEMORY));
    }
    if (second == 0x5A || second == 0x5B || second == 0xE6 || second == 0x2A || second == 0x2C)
        return run_conversion(cpu, rex, mandatory, second);
    if (second == 0x10 || second == 0x11 || second == 0x28 || second == 0x29
            || second == 0x12 || second == 0x13 || second == 0x16 || second == 0x17
            || packed_xmm_kind(second) >= 0 || packed_narrow_kind(second) >= 0
            || packed_unpack_kind(second) >= 0
            || second == 0x6F || second == 0x7F
            || second == 0x2B || second == 0xE7 || second == 0xF7
            || second == 0x6E || second == 0x7E || second == 0xD7
            || second == 0xC4 || second == 0xC5 || second == 0xC6
            || second == 0x14 || second == 0x15 || second == 0x50
            || second == 0x70 || second == 0x71 || second == 0x72
            || second == 0x73 || second == 0x51 || second == 0x58 || second == 0x59
            || second == 0x5C || second == 0x5D || second == 0x5E || second == 0x5F || second == 0x2E
            || second == 0x2F)
        return run_sse(cpu, rex, mandatory, second);
    if (mandatory == 0xF3 && (second == 0xB8 || second == 0xBC
            || second == 0xBD))
        return run_count_bits(cpu, rex, width, second);
    if (mandatory) return -1;
    if (second >= 0xC8 && second <= 0xCF) {
        uint64_t reversed = 0;
        reg = (second - 0xC8) | ((rex & 1u) ? 8 : 0);
        value = cpu->regs[reg];
        for (unsigned byte = 0; byte < width / 8; ++byte) {
            reversed = (reversed << 8) | (value & 0xFFu);
            value >>= 8;
        }
        /* For r32 the accumulator contains only four bytes, so this full
         * write clears the upper half. BSWAP never changes flags. */
        cpu->regs[reg] = reversed;
        return 1;
    }
    if (second == 0xBC || second == 0xBD)
        return run_bit_scan(cpu, rex, width, second);
    if (second == 0xA4 || second == 0xA5
            || second == 0xAC || second == 0xAD)
        return run_double_shift(cpu, rex, width, second);
    if (second == 0xA3 || second == 0xAB
            || second == 0xB3 || second == 0xBB || second == 0xBA)
        return run_bit_test(cpu, rex, width, second, 0);
    if (second >= 0x80 && second <= 0x8F) {
        if (!fetch_signed(cpu, 4, &offset)) return 0;
        next_rip = cpu->rip;
        if (condition_met(cpu, second & 0xF))
            cpu->rip = next_rip + (uint64_t)offset;
        return 1;
    }
    if (second == 0xB6 || second == 0xB7 || second == 0xBE || second == 0xBF) {
        int signed_source = second == 0xBE || second == 0xBF;
        source_width = (second == 0xB6 || second == 0xBE) ? 8 : 16;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        /* Without a REX prefix the byte encodings 4..7 mean AH..BH. */
        if (source_width == 8 && op.kind == OP_REG && rex == 0
                && op.reg >= 4 && op.reg <= 7) return -1;
        if (!read_operand(cpu, &op, source_width, next_rip, &source)) return 0;
        if (signed_source && (source & ((uint64_t)1 << (source_width - 1))))
            source |= ~width_mask(source_width);
        write_reg(cpu, reg, source, width);
        return 1;
    }
    if (second == 0xAF) {
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_operand(cpu, &op, width, next_rip, &source)) return 0;
        value = imul_product(cpu, cpu->regs[reg] & width_mask(width),
                             source, width);
        write_reg(cpu, reg, value, width);
        return 1;
    }
    if (second >= 0x90 && second <= 0x9F) {
        unsigned taken;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!guard_operand(cpu, &op, 8, next_rip)) return 0;
        taken = condition_met(cpu, second & 0xF) ? 1u : 0u;
        if (!write_byte_operand(cpu, &op, rex, next_rip, taken)) return 0;
        return 1;
    }
    if (second >= 0x40 && second <= 0x4F) {
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_operand(cpu, &op, width, next_rip, &source)) return 0;
        if (condition_met(cpu, second & 0xF))
            write_reg(cpu, reg, source, width);
        else if (width == 32)
            write_reg(cpu, reg, cpu->regs[reg], 32);
        return 1;
    }
    return -1;
}


/* --- 128-bit vector operands ------------------------------------------- */

static int load16(xpider_cpu *cpu, uint64_t address, int aligned,
                  uint64_t *low, uint64_t *high) {
    struct segment *segment;
    const uint8_t *host;
    uint64_t value;
    int index;
    if (aligned && (address & 15)) {
        raise_fault(cpu, XPIDER_FAULT_READ, address);
        return 0;
    }
    segment = find_segment(cpu, address, 16, XPIDER_PERM_READ);
    if (segment == NULL) {
        raise_fault(cpu, XPIDER_FAULT_READ, address);
        return 0;
    }
    host = segment->host + (address - segment->start);
    value = 0;
    for (index = 0; index < 8; index++)
        value |= (uint64_t)host[index] << (8 * index);
    *low = value;
    value = 0;
    for (index = 8; index < 16; index++)
        value |= (uint64_t)host[index] << (8 * (index - 8));
    *high = value;
    return 1;
}

static int store16(xpider_cpu *cpu, uint64_t address, int aligned,
                   uint64_t low, uint64_t high) {
    struct segment *segment;
    uint8_t *host;
    int index;
    if (aligned && (address & 15)) {
        raise_fault(cpu, XPIDER_FAULT_WRITE, address);
        return 0;
    }
    segment = find_segment(cpu, address, 16, XPIDER_PERM_WRITE);
    if (segment == NULL) {
        raise_fault(cpu, XPIDER_FAULT_WRITE, address);
        return 0;
    }
    if ((segment->permissions & XPIDER_PERM_EXEC) != 0) cpu->code_written = 1;
    cpu->data_writes += 1;
    host = segment->host + (address - segment->start);
    for (index = 0; index < 8; index++)
        host[index] = (uint8_t)(low >> (8 * index));
    for (index = 8; index < 16; index++)
        host[index] = (uint8_t)(high >> (8 * (index - 8)));
    return 1;
}

int xpider_xmm_move(xpider_cpu *cpu, uint64_t operand,
                    unsigned reg, uint64_t mode) {
    uint64_t low, high;
    int aligned = (mode & XPIDER_XMM_ALIGNED) != 0;
    if (cpu == NULL || reg >= 16) return 0;
    switch (mode & ~((uint64_t)XPIDER_XMM_ALIGNED)) {
        case XPIDER_XMM_REG:
            if (operand >= 16) return 0;
            cpu->xmm[reg][0] = cpu->xmm[operand][0];
            cpu->xmm[reg][1] = cpu->xmm[operand][1];
            return 1;
        case XPIDER_XMM_LOAD:
            if (!load16(cpu, operand, aligned, &low, &high)) return 0;
            cpu->xmm[reg][0] = low;
            cpu->xmm[reg][1] = high;
            return 1;
        case XPIDER_XMM_STORE: {
            struct segment *segment = find_segment(cpu, operand, 16, XPIDER_PERM_WRITE);
            /* As with immediate arithmetic, executable writes stay on the
             * interpreter instead of continuing through predecoded code. */
            if (segment != NULL && (segment->permissions & XPIDER_PERM_EXEC) != 0) {
                raise_fault(cpu, XPIDER_FAULT_UNSUPPORTED, operand);
                return 0;
            }
            return store16(cpu, operand, aligned, cpu->xmm[reg][0], cpu->xmm[reg][1]);
        }
        default: return 0;
    }
}

int xpider_xmm_half_move(xpider_cpu *cpu, uint64_t operand,
                         unsigned reg, uint64_t mode) {
    unsigned high = (unsigned)(mode & 1);
    uint64_t value;
    if (cpu == NULL || reg >= 16) return 0;
    switch (mode & ~UINT64_C(1)) {
        case XPIDER_HALF_REG:
            if (operand >= 16) return 0;
            cpu->xmm[reg][high] = cpu->xmm[operand][1 - high];
            return 1;
        case XPIDER_HALF_LOAD:
            if (!load_n(cpu, operand, 8, &value)) return 0;
            cpu->xmm[reg][high] = value;
            return 1;
        case XPIDER_HALF_STORE: {
            struct segment *segment = find_segment(cpu, operand, 8, XPIDER_PERM_WRITE);
            /* The emitted helper must not continue through modified code. */
            if (segment != NULL && (segment->permissions & XPIDER_PERM_EXEC) != 0) {
                raise_fault(cpu, XPIDER_FAULT_UNSUPPORTED, operand);
                return 0;
            }
            return store_n(cpu, operand, 8, cpu->xmm[reg][high]);
        }
        default: return 0;
    }
}

static int64_t signed_word(uint64_t value) {
    value &= 0xffffu;
    return (int64_t)value - ((value & 0x8000u) ? 65536 : 0);
}

static uint64_t madd_words_pair(uint64_t left, uint64_t right) {
    int64_t total = signed_word(left) * signed_word(right)
                  + signed_word(left >> 16) * signed_word(right >> 16);
    /* PMADDWD wraps the unique +2^31 case to 0x80000000. */
    return (uint64_t)total & 0xffffffffu;
}

/* Four pairs of unsigned-by-signed byte products per qword.
 * Sign extension by subtraction is defined for every byte pattern. */
static uint64_t madd_unsigned_signed_bytes(uint64_t left, uint64_t right) {
    uint64_t out = 0;
    unsigned shift;
    for (shift = 0; shift < 64; shift += 16) {
        int64_t a0 = (left >> shift) & 0xffu;
        int64_t a1 = (left >> (shift + 8)) & 0xffu;
        int64_t b0 = (right >> shift) & 0xffu;
        int64_t b1 = (right >> (shift + 8)) & 0xffu;
        int64_t total;
        if (b0 >= 128) b0 -= 256;
        if (b1 >= 128) b1 -= 256;
        total = a0 * b0 + a1 * b1;
        if (total < -32768) total = -32768;
        if (total > 32767) total = 32767;
        out |= ((uint64_t)total & 0xffffu) << shift;
    }
    return out;
}

static void xmm_apply_saturate(xpider_cpu *cpu, unsigned reg, unsigned kind,
                               const uint64_t *source);

static void xmm_apply_sign_round(xpider_cpu *cpu, unsigned reg, unsigned kind,
                                 const uint64_t *source);

static void xmm_apply_sse41(xpider_cpu *cpu, unsigned reg, unsigned kind,
                            const uint64_t *source);

static void horizontal_int_lane(const uint64_t *target, const uint64_t *source,
                                unsigned kind, uint64_t *out);

static void pshufb_lane(uint64_t source_low, uint64_t source_high,
                        uint64_t mask_low, uint64_t mask_high,
                        uint64_t *out_low, uint64_t *out_high);

static uint64_t abs_lanes(uint64_t value, unsigned lane_bits);

static uint64_t minposuw(const uint64_t source[2]) {
    uint64_t minimum = source[0] & 0xffffu;
    unsigned lane, position = 0;
    for (lane = 1; lane < 8; lane++) {
        uint64_t value = (source[lane / 4] >> (16 * (lane % 4))) & 0xffffu;
        if (value < minimum) {
            minimum = value;
            position = lane;
        }
    }
    return minimum | ((uint64_t)position << 16);
}

static void xmm_apply_lanes(xpider_cpu *cpu, unsigned reg, unsigned kind,
                            uint64_t low, uint64_t high) {
    unsigned bits, half_index, shift;
    int subtract, equal, greater, minimum, maximum, signed_order, average;
    uint64_t mask, source[2] = {low, high};
    if (kind >= XPIDER_VEC_SAT_FIRST && kind <= XPIDER_VEC_SAT_LAST) {
        xmm_apply_saturate(cpu, reg, kind - XPIDER_VEC_SAT_FIRST, source);
        return;
    }
    if (kind >= XPIDER_VEC_COUNT_SHIFT_FIRST && kind <= XPIDER_VEC_COUNT_SHIFT_LAST) {
        /* The low qword is an unsigned count, not a byte. Clamp before
         * using the existing immediate helper; every lane is <=64 bits. */
        xpider_xmm_shift(cpu, low > 255 ? 255 : low, reg,
                         kind - XPIDER_VEC_COUNT_SHIFT_FIRST);
        return;
    }
    if (kind >= XPIDER_VEC_HORIZONTAL_FIRST && kind <= XPIDER_VEC_HORIZONTAL_LAST) {
        uint64_t out[2];
        horizontal_int_lane(cpu->xmm[reg], source, kind, out);
        cpu->xmm[reg][0] = out[0];
        cpu->xmm[reg][1] = out[1];
        return;
    }
    if (kind >= XPIDER_VEC_SSE41_FIRST && kind <= XPIDER_VEC_SSE41_LAST) {
        xmm_apply_sse41(cpu, reg, kind - XPIDER_VEC_SSE41_FIRST, source);
        return;
    }
    switch (kind) {
        case XPIDER_VEC_MINPOSUW:
            cpu->xmm[reg][0] = minposuw(source);
            cpu->xmm[reg][1] = 0;
            return;
        case XPIDER_VEC_SIGN8:
        case XPIDER_VEC_SIGN16:
        case XPIDER_VEC_SIGN32:
        case XPIDER_VEC_MULHRSW:
            xmm_apply_sign_round(cpu, reg, kind, source);
            return;
        case XPIDER_VEC_ABS8:
        case XPIDER_VEC_ABS16:
        case XPIDER_VEC_ABS32:
            bits = 8u << (kind - XPIDER_VEC_ABS8);
            cpu->xmm[reg][0] = abs_lanes(low, bits);
            cpu->xmm[reg][1] = abs_lanes(high, bits);
            return;
        case XPIDER_VEC_PSHUFB: {
            uint64_t out[2];
            pshufb_lane(cpu->xmm[reg][0], cpu->xmm[reg][1], low, high,
                        &out[0], &out[1]);
            cpu->xmm[reg][0] = out[0];
            cpu->xmm[reg][1] = out[1];
            return;
        }
        case XPIDER_VEC_PMADDUBSW:
            cpu->xmm[reg][0] = madd_unsigned_signed_bytes(cpu->xmm[reg][0], low);
            cpu->xmm[reg][1] = madd_unsigned_signed_bytes(cpu->xmm[reg][1], high);
            return;
        case XPIDER_VEC_XOR:
            cpu->xmm[reg][0] ^= low;
            cpu->xmm[reg][1] ^= high;
            return;
        case XPIDER_VEC_AND:
            cpu->xmm[reg][0] &= low;
            cpu->xmm[reg][1] &= high;
            return;
        case XPIDER_VEC_ANDN:
            cpu->xmm[reg][0] = ~cpu->xmm[reg][0] & low;
            cpu->xmm[reg][1] = ~cpu->xmm[reg][1] & high;
            return;
        case XPIDER_VEC_OR:
            cpu->xmm[reg][0] |= low;
            cpu->xmm[reg][1] |= high;
            return;
        case XPIDER_VEC_MULUDQ:
        case XPIDER_VEC_MADDWD:
        case XPIDER_VEC_SADBW:
            for (half_index = 0; half_index < 2; half_index++) {
                uint64_t a = cpu->xmm[reg][half_index], b = source[half_index];
                uint64_t result = 0;
                if (kind == XPIDER_VEC_MULUDQ)
                    result = (a & 0xffffffffu) * (b & 0xffffffffu);
                else if (kind == XPIDER_VEC_MADDWD)
                    result = madd_words_pair(a, b)
                           | (madd_words_pair(a >> 32, b >> 32) << 32);
                else {
                    for (shift = 0; shift < 64; shift += 8) {
                        uint64_t x = (a >> shift) & 255u, y = (b >> shift) & 255u;
                        result += x >= y ? x - y : y - x;
                    }
                }
                cpu->xmm[reg][half_index] = result;
            }
            return;
        case XPIDER_VEC_ADD8: case XPIDER_VEC_SUB8: case XPIDER_VEC_EQ8: case XPIDER_VEC_GT8:
        case XPIDER_VEC_MINUB: case XPIDER_VEC_MAXUB: case XPIDER_VEC_AVG8:
            bits = 8; break;
        case XPIDER_VEC_ADD16: case XPIDER_VEC_SUB16: case XPIDER_VEC_EQ16: case XPIDER_VEC_GT16:
        case XPIDER_VEC_MINSW: case XPIDER_VEC_MAXSW: case XPIDER_VEC_AVG16:
        case XPIDER_VEC_MULLO16: case XPIDER_VEC_MULHI_U16: case XPIDER_VEC_MULHI_S16:
            bits = 16; break;
        case XPIDER_VEC_ADD32: case XPIDER_VEC_SUB32: case XPIDER_VEC_EQ32: case XPIDER_VEC_GT32:
            bits = 32; break;
        case XPIDER_VEC_ADD64: case XPIDER_VEC_SUB64:
            bits = 64; break;
        default: return;
    }
    mask = width_mask(bits);
    subtract = kind == XPIDER_VEC_SUB8 || kind == XPIDER_VEC_SUB16
               || kind == XPIDER_VEC_SUB32 || kind == XPIDER_VEC_SUB64;
    equal = kind == XPIDER_VEC_EQ8 || kind == XPIDER_VEC_EQ16
            || kind == XPIDER_VEC_EQ32;
    greater = kind == XPIDER_VEC_GT8 || kind == XPIDER_VEC_GT16
              || kind == XPIDER_VEC_GT32;
    minimum = kind == XPIDER_VEC_MINUB || kind == XPIDER_VEC_MINSW;
    maximum = kind == XPIDER_VEC_MAXUB || kind == XPIDER_VEC_MAXSW;
    signed_order = greater || kind == XPIDER_VEC_MINSW || kind == XPIDER_VEC_MAXSW;
    average = kind == XPIDER_VEC_AVG8 || kind == XPIDER_VEC_AVG16;
    /* Each lane wraps independently, even when a carry/borrow crosses a
     * byte or dword boundary in the host integer representation. */
    for (half_index = 0; half_index < 2; half_index++) {
        uint64_t old = cpu->xmm[reg][half_index];
        uint64_t result = 0;
        for (shift = 0; shift < 64; shift += bits) {
            uint64_t left = (old >> shift) & mask;
            uint64_t right = (source[half_index] >> shift) & mask;
            /* Flipping the sign bit maps signed order to unsigned order
             * without relying on implementation-defined signed casts. */
            uint64_t sign = signed_order ? (uint64_t)1 << (bits - 1) : 0;
            int left_greater = (left ^ sign) > (right ^ sign);
            uint64_t value = equal ? (left == right ? mask : 0)
                             : greater ? (left_greater ? mask : 0)
                             : minimum ? (left_greater ? right : left)
                             : maximum ? (left_greater ? left : right)
                             : average ? (left + right + 1) >> 1
                             : subtract ? left - right : left + right;
            if (kind == XPIDER_VEC_MULLO16 || kind == XPIDER_VEC_MULHI_U16) {
                value = left * right;
                if (kind == XPIDER_VEC_MULHI_U16) value >>= 16;
            } else if (kind == XPIDER_VEC_MULHI_S16) {
                /* Sign extension by subtraction; product fits int64_t.
                 * Convert to unsigned before extracting the high word. */
                int64_t a = (int64_t)left - ((left & 0x8000u) ? 65536 : 0);
                int64_t b = (int64_t)right - ((right & 0x8000u) ? 65536 : 0);
                value = (uint64_t)(a * b) >> 16;
            }
            result |= (value & mask) << shift;
        }
        cpu->xmm[reg][half_index] = result;
    }
}

/* PMOVSX/ZX widen consecutive low source elements. The legacy and VEX
 * forms share the same unsigned bit-level extension and exact source size. */
static const unsigned widen_src_bits[] = {8, 8, 8, 16, 16, 32};
static const unsigned widen_dst_bits[] = {16, 32, 64, 32, 64, 64};

static unsigned widen_source_size(unsigned kind, unsigned total_bits) {
    unsigned pair = (kind - XPIDER_VEC_WIDEN_FIRST) % 6;
    return (total_bits / widen_dst_bits[pair]) * widen_src_bits[pair] / 8;
}

static int read_widen_source(xpider_cpu *cpu, uint64_t operand, int memory,
                             unsigned size, uint64_t *source) {
    source[1] = 0;
    if (!memory) {
        if (operand >= 16) return 0;
        source[0] = cpu->xmm[operand][0];
        source[1] = cpu->xmm[operand][1];
        return 1;
    }
    if (size == 16) return load16(cpu, operand, 0, &source[0], &source[1]);
    return load_n(cpu, operand, size, &source[0]);
}

static void packed_widen(const uint64_t *source, unsigned kind,
                         unsigned total_bits, uint64_t *out) {
    unsigned pair = (kind - XPIDER_VEC_WIDEN_FIRST) % 6;
    unsigned src_bits = widen_src_bits[pair], dst_bits = widen_dst_bits[pair];
    uint64_t src_mask = width_mask(src_bits), dst_mask = width_mask(dst_bits);
    uint64_t sign = UINT64_C(1) << (src_bits - 1);
    unsigned lane;
    int sign_extend = kind < XPIDER_VEC_WIDEN_FIRST + 6;
    for (lane = 0; lane < 4; lane++) out[lane] = 0;
    for (lane = 0; lane < total_bits / dst_bits; lane++) {
        unsigned src_pos = lane * src_bits, dst_pos = lane * dst_bits;
        uint64_t value = (source[src_pos / 64] >> (src_pos % 64)) & src_mask;
        if (sign_extend && (value & sign)) value |= ~src_mask;
        out[dst_pos / 64] |= (value & dst_mask) << (dst_pos % 64);
    }
}

int xpider_xmm_ptest(xpider_cpu *cpu, uint64_t operand,
                    unsigned reg, uint64_t memory) {
    uint64_t low, high, a, b;
    if (cpu == NULL || reg >= 16 || memory > 1) return 0;
    if (memory) {
        if (!load16(cpu, operand, 1, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    a = cpu->xmm[reg][0];
    b = cpu->xmm[reg][1];
    set_flag(cpu, XPIDER_FLAG_ZF, ((a & low) | (b & high)) == 0);
    set_flag(cpu, XPIDER_FLAG_CF, ((~a & low) | (~b & high)) == 0);
    set_flag(cpu, XPIDER_FLAG_PF, 0);
    set_flag(cpu, XPIDER_FLAG_SF, 0);
    set_flag(cpu, XPIDER_FLAG_OF, 0);
    return 1;
}

static uint64_t fp_precision_bits(uint64_t source, unsigned from_width,
                                  unsigned to_width);

int xpider_xmm_alu(xpider_cpu *cpu, uint64_t operand,
                   unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)(mode & ~((uint64_t)XPIDER_VEC_MEMORY));
    uint64_t low, high;
    if (cpu == NULL || reg >= 16 || !XPIDER_VEC_VALID(kind)
            || (mode & ~(uint64_t)255u)) return 0;
    if (kind == XPIDER_VEC_CVTPS2PD || kind == XPIDER_VEC_CVTPD2PS) {
        int widen = kind == XPIDER_VEC_CVTPS2PD;
        if (mode & XPIDER_VEC_MEMORY) {
            if (widen) {
                if (!load_n(cpu, operand, 8, &low)) return 0;
                high = 0;
            } else if (!load16(cpu, operand, 0, &low, &high)) return 0;
        } else {
            if (operand >= 16) return 0;
            low = cpu->xmm[operand][0];
            high = cpu->xmm[operand][1];
        }
        /* Snapshot the entire consumed source before any destination write. */
        if (widen) {
            cpu->xmm[reg][0] = fp_precision_bits(low & 0xFFFFFFFFu, 32, 64);
            cpu->xmm[reg][1] = fp_precision_bits(low >> 32, 32, 64);
        } else {
            cpu->xmm[reg][0] = fp_precision_bits(low, 64, 32)
                             | (fp_precision_bits(high, 64, 32) << 32);
            cpu->xmm[reg][1] = 0;
        }
        return 1;
    }
    if (kind >= XPIDER_VEC_WIDEN_FIRST && kind <= XPIDER_VEC_WIDEN_LAST) {
        uint64_t source[2], result[4];
        if (!read_widen_source(cpu, operand, (mode & XPIDER_VEC_MEMORY) != 0,
                               widen_source_size(kind, 128), source)) return 0;
        packed_widen(source, kind, 128, result);
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
        return 1;
    }
    if (mode & XPIDER_VEC_MEMORY) {
        if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    xmm_apply_lanes(cpu, reg, kind, low, high);
    return 1;
}

/* Permute one complete 128-bit source, shared by legacy and VEX forms. */
static void shuffle_lane(uint64_t low, uint64_t high, unsigned kind,
                         unsigned immediate, uint64_t *out_low, uint64_t *out_high) {
    if (kind == XPIDER_SHUFFLE_D) {
        uint64_t lanes[4] = {low & UINT64_C(0xFFFFFFFF), low >> 32,
                             high & UINT64_C(0xFFFFFFFF), high >> 32};
        *out_low = lanes[immediate & 3] | (lanes[(immediate >> 2) & 3] << 32);
        *out_high = lanes[(immediate >> 4) & 3] | (lanes[(immediate >> 6) & 3] << 32);
    } else {
        uint64_t source = kind == XPIDER_SHUFFLE_HW ? high : low;
        uint64_t shuffled = 0;
        unsigned lane;
        for (lane = 0; lane < 4; lane++) {
            unsigned chosen = (immediate >> (2 * lane)) & 3;
            shuffled |= ((source >> (16 * chosen)) & UINT64_C(0xFFFF)) << (16 * lane);
        }
        *out_low = kind == XPIDER_SHUFFLE_LW ? shuffled : low;
        *out_high = kind == XPIDER_SHUFFLE_HW ? shuffled : high;
    }
}

int xpider_xmm_shuffle(xpider_cpu *cpu, uint64_t operand,
                       unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)((mode >> 8) & 3);
    uint64_t low, high;
    if (cpu == NULL || reg >= 16 || mode > 0x7FFu || kind > XPIDER_SHUFFLE_LW)
        return 0;
    if (mode & XPIDER_SHUFFLE_MEMORY) {
        if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    shuffle_lane(low, high, kind, (unsigned)(mode & 0xFFu),
                 &cpu->xmm[reg][0], &cpu->xmm[reg][1]);
    return 1;
}

int xpider_xmm_duplicate(xpider_cpu *cpu, uint64_t operand,
                         unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)(mode & 3);
    uint64_t low, high = 0;
    if (cpu == NULL || reg >= 16 || mode > 7 || kind == 3) return 0;
    if (mode & XPIDER_DUP_MEMORY) {
        if (kind == 2) {
            if (!load_n(cpu, operand, 8, &low)) return 0;
        } else if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    if (kind == 2) {
        cpu->xmm[reg][0] = low;
        cpu->xmm[reg][1] = low;
    } else {
        shuffle_lane(low, high, XPIDER_SHUFFLE_D, kind ? 0xF5 : 0xA0,
                     &cpu->xmm[reg][0], &cpu->xmm[reg][1]);
    }
    return 1;
}

static void shuffle_fp_lane(const uint64_t *first, const uint64_t *second,
                            unsigned lane_bits, unsigned immediate,
                            uint64_t *out);

static void xmm_apply_fp_shuffle(xpider_cpu *cpu, unsigned reg, unsigned bits,
                                 unsigned count, uint64_t low, uint64_t high) {
    uint64_t source[2] = {low, high}, result[2] = {0, 0};
    shuffle_fp_lane(cpu->xmm[reg], source, bits, count, result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

int xpider_xmm_fp_shuffle(xpider_cpu *cpu, uint64_t operand,
                          unsigned reg, uint64_t mode) {
    uint64_t low, high;
    if (cpu == NULL || reg >= 16 || mode > 0x3FFu) return 0;
    if (mode & XPIDER_FP_SHUFFLE_MEMORY) {
        if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    xmm_apply_fp_shuffle(cpu, reg, mode & XPIDER_FP_SHUFFLE_PD ? 64 : 32,
                         (unsigned)(mode & 0xFFu), low, high);
    return 1;
}

static void alignr_lane(const uint64_t *left, const uint64_t *source,
                        unsigned count, uint64_t *result) {
    uint64_t combined[4] = {source[0], source[1], left[0], left[1]};
    for (unsigned i = 0; i < 2; i++) {
        unsigned bit = count * 8 + i * 64;
        unsigned word = bit / 64;
        unsigned offset = bit % 64;
        if (word >= 4) {
            result[i] = 0;
            continue;
        }
        uint64_t low = combined[word];
        uint64_t high = word + 1 < 4 ? combined[word + 1] : 0;
        result[i] = offset ? (low >> offset) | (high << (64 - offset)) : low;
    }
}

int xpider_xmm_alignr(xpider_cpu *cpu, uint64_t operand,
                      unsigned reg, uint64_t mode) {
    uint64_t source[2], result[2];
    if (cpu == NULL || reg >= 16 || mode > 0x1FFu) return 0;
    if (mode & XPIDER_ALIGNR_MEMORY) {
        if (!load16(cpu, operand, 0, &source[0], &source[1])) return 0;
    } else {
        if (operand >= 16) return 0;
        source[0] = cpu->xmm[operand][0];
        source[1] = cpu->xmm[operand][1];
    }
    alignr_lane(cpu->xmm[reg], source, (unsigned)(mode & 0xFFu), result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
    return 1;
}

int xpider_xmm_blend(xpider_cpu *cpu, uint64_t operand,
                     unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)((mode >> 8) & 7u);
    static const unsigned widths[] = {32, 64, 16, 8, 32, 64};
    uint64_t source[2], left[2], mask[2], result[2];
    unsigned bits;
    if (cpu == NULL || reg >= 16 ||
            !XPIDER_BLEND_VALID(mode & ~UINT64_C(0x800))) return 0;
    bits = widths[kind];
    if (mode & XPIDER_BLEND_MEMORY) {
        if (!load16(cpu, operand, 0, &source[0], &source[1])) return 0;
    } else {
        if (operand >= 16) return 0;
        source[0] = cpu->xmm[operand][0];
        source[1] = cpu->xmm[operand][1];
    }
    /* Every source, including the implicit mask, is snapshotted. This
     * matters when either operand aliases XMM0 or the other operand. */
    for (unsigned word = 0; word < 2; word++) {
        left[word] = cpu->xmm[reg][word];
        mask[word] = cpu->xmm[0][word];
        result[word] = left[word];
    }
    for (unsigned lane = 0; lane < 128 / bits; lane++) {
        unsigned word = lane * bits / 64;
        unsigned shift = lane * bits % 64;
        uint64_t lane_mask = width_mask(bits) << shift;
        unsigned selected = kind < 3 ? (unsigned)((mode >> lane) & 1u)
            : (unsigned)((mask[word] >> (shift + bits - 1)) & 1u);
        if (selected) result[word] = (result[word] & ~lane_mask)
                                   | (source[word] & lane_mask);
    }
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
    return 1;
}

static void pack_lane(const uint64_t *first, const uint64_t *second,
                      unsigned source_bits, int is_signed, uint64_t *out);

static void xmm_apply_pack(xpider_cpu *cpu, unsigned reg, unsigned kind,
                           uint64_t low, uint64_t high) {
    uint64_t source[2] = {low, high}, result[2];
    pack_lane(cpu->xmm[reg], source, kind == XPIDER_PACK_SSDW ? 32 : 16,
              kind != XPIDER_PACK_USWB, result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

int xpider_xmm_pack(xpider_cpu *cpu, uint64_t operand,
                    unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)(mode & 3u);
    uint64_t low, high;
    if (cpu == NULL || reg >= 16 || mode > 7 || kind > XPIDER_PACK_SSDW) return 0;
    if (mode & XPIDER_PACK_MEMORY) {
        if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    xmm_apply_pack(cpu, reg, kind, low, high);
    return 1;
}

static void unpack_lane(const uint64_t *target, const uint64_t *source,
                        unsigned bits, int high, uint64_t *out);

static void xmm_apply_unpack(xpider_cpu *cpu, unsigned reg, unsigned kind,
                             uint64_t low, uint64_t high) {
    uint64_t source[2] = {low, high}, result[2];
    unpack_lane(cpu->xmm[reg], source, 8u << (kind & 3u),
                (kind & XPIDER_UNPACK_HIGH) != 0, result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

int xpider_xmm_unpack(xpider_cpu *cpu, uint64_t operand,
                      unsigned reg, uint64_t mode) {
    uint64_t low, high;
    if (cpu == NULL || reg >= 16 || mode > 15u) return 0;
    if (mode & XPIDER_UNPACK_MEMORY) {
        if (!load16(cpu, operand, 0, &low, &high)) return 0;
    } else {
        if (operand >= 16) return 0;
        low = cpu->xmm[operand][0];
        high = cpu->xmm[operand][1];
    }
    xmm_apply_unpack(cpu, reg, (unsigned)(mode & XPIDER_UNPACK_LAST), low, high);
    return 1;
}

int xpider_xmm_scalar(xpider_cpu *cpu, uint64_t operand,
                      unsigned reg, uint64_t mode) {
    unsigned kind = (unsigned)(mode & 0x300u);
    unsigned lane = (unsigned)(mode & 7u);
    unsigned shift = 16 * (lane & 3u);
    uint64_t value, mask = UINT64_C(0xFFFF) << shift;
    if (cpu == NULL || reg >= 16 || mode > 0x3FFu) return 0;
    if (kind == XPIDER_SCALAR_INSERT_MEM) {
        if (!load_n(cpu, operand, 2, &value)) return 0;
    } else {
        if (operand >= 16) return 0;
        if (kind == XPIDER_SCALAR_EXTRACT) {
            value = (cpu->xmm[operand][lane / 4] >> shift) & 0xFFFFu;
            write_reg(cpu, (int)reg, value, 32);
            return 1;
        }
        if (kind == XPIDER_SCALAR_BYTE_MASK) {
            unsigned packed = 0, bit, index, bits;
            if (mode == XPIDER_SCALAR_BYTE_MASK) bits = 8;
            else if (mode == XPIDER_SCALAR_DWORD_MASK) bits = 32;
            else if (mode == XPIDER_SCALAR_QWORD_MASK) bits = 64;
            else return 0;
            for (index = 0; index < 128 / bits; index++) {
                bit = (index + 1) * bits - 1;
                packed |= (unsigned)((cpu->xmm[operand][bit / 64] >> (bit % 64)) & 1) << index;
            }
            write_reg(cpu, (int)reg, packed, 32);
            return 1;
        }
        value = cpu->regs[operand] & 0xFFFFu;
    }
    cpu->xmm[reg][lane / 4] = (cpu->xmm[reg][lane / 4] & ~mask)
                           | ((value & 0xFFFFu) << shift);
    return 1;
}

static int read_vector(xpider_cpu *cpu, const struct operand *op,
                       uint64_t next_rip, int aligned, uint64_t *low,
                       uint64_t *high) {
    if (op->kind == OP_REG) {
        *low = cpu->xmm[op->reg][0];
        *high = cpu->xmm[op->reg][1];
        return 1;
    }
    return load16(cpu, address_of(cpu, op, next_rip), aligned, low, high);
}

static int write_vector(xpider_cpu *cpu, const struct operand *op,
                        uint64_t next_rip, int aligned, uint64_t low,
                        uint64_t high) {
    if (op->kind == OP_REG) {
        cpu->xmm[op->reg][0] = low;
        cpu->xmm[op->reg][1] = high;
        return 1;
    }
    return store16(cpu, address_of(cpu, op, next_rip), aligned, low, high);
}


/* --- scalar floating point --------------------------------------------- */

static int fp_is_nan(uint64_t bits, unsigned width) {
    if (width == 32)
        return (bits & 0x7F800000u) == 0x7F800000u
               && (bits & 0x007FFFFFu) != 0;
    return (bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull
           && (bits & 0x000FFFFFFFFFFFFFull) != 0;
}

static uint64_t fp_quiet(uint64_t bits, unsigned width) {
    return bits | (width == 32 ? 0x00400000u : 0x0008000000000000ull);
}

static uint64_t fp_indefinite(unsigned width) {
    return width == 32 ? 0xFFC00000u : 0xFFF8000000000000ull;
}

static double fp_from_bits(uint64_t bits, unsigned width) {
    if (width == 32) {
        uint32_t raw = (uint32_t)bits;
        float single;
        memcpy(&single, &raw, sizeof single);
        return (double)single;
    }
    {
        double value;
        memcpy(&value, &bits, sizeof value);
        return value;
    }
}

static uint64_t fp_to_bits(double value, unsigned width) {
    if (width == 32) {
        uint32_t raw;
        float single = (float)value;
        memcpy(&raw, &single, sizeof raw);
        return raw;
    }
    {
        uint64_t raw;
        memcpy(&raw, &value, sizeof raw);
        return raw;
    }
}

/* The interpreter computes in host doubles and rounds a single time when it
 * packs the result, so this does exactly the same: operate on doubles, then
 * convert once. NaNs propagate the way it documents. */
static uint64_t fp_operation(unsigned operation, uint64_t destination,
                             uint64_t source, unsigned width) {
    double left, right, value;
    if (operation == 0x51) {
        /* SQRT reads only its source; the destination is pure output. */
        if (fp_is_nan(source, width)) return fp_quiet(source, width);
        right = fp_from_bits(source, width);
        if (right < 0.0) return fp_indefinite(width);
        return fp_to_bits(sqrt(right), width);
    }
    if (operation == 0x5D || operation == 0x5F) {
        /* MIN/MAX return the source unchanged on NaN, and for signed-zero or
         * equal-value ties, which is the rule the interpreter documents. */
        uint64_t magnitude = ((uint64_t)1 << (width - 1)) - 1;
        if (fp_is_nan(destination, width) || fp_is_nan(source, width))
            return source;
        left = fp_from_bits(destination, width);
        right = fp_from_bits(source, width);
        if ((destination & magnitude) == 0 && (source & magnitude) == 0)
            return source;
        if (operation == 0x5D) return left < right ? destination : source;
        return left > right ? destination : source;
    }
    if (fp_is_nan(destination, width) || fp_is_nan(source, width))
        return fp_quiet(fp_is_nan(destination, width) ? destination : source,
                        width);
    left = fp_from_bits(destination, width);
    right = fp_from_bits(source, width);
    if (operation == 0x58) {
        value = left + right;
    } else if (operation == 0x59) {
        value = left * right;
    } else if (operation == 0x5C) {
        value = left - right;
    } else {
        /* Division is all that is left: the decode above sends this function
         * SQRT, MIN, MAX, add, multiply, subtract and divide and nothing else.
         * Dividing here rather than leaving the value to whatever the compiler
         * put on the stack keeps an unexpected operand from turning into a
         * silently wrong result. */
        if (right == 0.0) {
            uint64_t negative;
            if (left == 0.0) return fp_indefinite(width);
            negative = ((destination >> (width - 1)) & 1)
                       ^ ((source >> (width - 1)) & 1);
            if (width == 32) return negative ? 0xFF800000u : 0x7F800000u;
            return negative ? 0xFFF0000000000000ull : 0x7FF0000000000000ull;
        }
        value = left / right;
    }
    {
        uint64_t bits = fp_to_bits(value, width);
        if (fp_is_nan(bits, width)) return fp_indefinite(width);
        return bits;
    }
}

/* Widen or narrow one lane, canonicalizing NaNs the way the interpreter does.
 * The destination width is the other one: a 32-bit source widens to 64 and a
 * 64-bit source narrows to 32, so the third argument documents the call
 * rather than steering it. */
static uint64_t fp_precision_bits(uint64_t source, unsigned from_width,
                                  unsigned to_width) {
    (void)to_width;
    if (from_width == 32) {
        if (fp_is_nan(source, 32)) {
            uint64_t mantissa = (source & 0x7FFFFFu) << 29;
            return ((source & 0x80000000u) << 32) | 0x7FF0000000000000ull
                   | mantissa | ((uint64_t)1 << 51);
        }
        return fp_to_bits(fp_from_bits(source, 32), 64);
    }
    if (fp_is_nan(source, 64)) {
        uint64_t mantissa = ((source & 0xFFFFFFFFFFFFFull) >> 29) & 0x7FFFFFu;
        return (((source >> 32) & 0x80000000u) | 0x7F800000u | 0x400000u
                | mantissa);
    }
    return fp_to_bits(fp_from_bits(source, 64), 32);
}

/* Exact binary16-to-binary32 expansion, independent of host FP mode. */
static uint32_t half_to_single(uint32_t source) {
    uint32_t sign = (source & 0x8000u) << 16;
    uint32_t exponent = (source >> 10) & 31u;
    uint32_t fraction = source & 1023u;
    if (exponent == 31u)
        return sign | 0x7F800000u | (fraction << 13) | (fraction ? 0x400000u : 0u);
    if (exponent)
        return sign | ((exponent + 112u) << 23) | (fraction << 13);
    if (!fraction) return sign;
    exponent = 113u;
    while (!(fraction & 1024u)) {
        fraction <<= 1;
        exponent--;
    }
    return sign | (exponent << 23) | ((fraction & 1023u) << 13);
}

/* Narrow one binary32 lane without depending on the host FP environment.
 * For very small subnormals, avoid any C shift as wide as the operand. */
static uint32_t single_to_half(uint32_t source, unsigned mode) {
    uint32_t sign = (source >> 16) & 0x8000u;
    unsigned exponent = (source >> 23) & 255u;
    uint32_t fraction = source & 0x7FFFFFu;
    int away = (mode == 1 && sign) || (mode == 2 && !sign);
    uint32_t mantissa, whole, remainder, base, halfway;
    unsigned shift;
    if (exponent == 255u)
        return sign | 0x7C00u | (fraction ? ((fraction >> 13) | 0x200u) : 0u);
    if (!exponent && !fraction) return sign;
    if (exponent >= 143u)
        return sign | ((mode == 0 || away) ? 0x7C00u : 0x7BFFu);
    mantissa = fraction | (exponent ? 0x800000u : 0u);
    if (exponent >= 113u) {
        shift = 13u;
        base = (exponent - 113u) << 10;
    } else {
        shift = 126u - (exponent ? exponent : 1u);
        base = 0u;
    }
    if (shift > 24u) {
        /* Below half of the smallest binary16 subnormal. Only a
         * nonzero value rounded away from zero can produce one unit. */
        return sign | (away && mantissa != 0);
    }
    whole = mantissa >> shift;
    remainder = mantissa & ((1u << shift) - 1u);
    halfway = 1u << (shift - 1u);
    if (remainder && (away || (mode == 0 && (remainder > halfway
                             || (remainder == halfway && (whole & 1u))))))
        whole++;
    return sign | (base + whole);
}

/* Truncating float-to-integer conversion; out of range and NaN give the
 * indefinite value, as the interpreter does. */
static uint64_t fp_to_int_bits(uint64_t bits, unsigned fp_width,
                               unsigned dest_width) {
    uint64_t indefinite = (uint64_t)1 << (dest_width - 1);
    double value;
    int64_t integer;
    if (fp_is_nan(bits, fp_width)) return indefinite;
    value = fp_from_bits(bits, fp_width);
    if (!(value >= -9223372036854775808.0 && value < 9223372036854775808.0))
        return indefinite;                      /* also catches either infinity */
    integer = (int64_t)value;
    if (dest_width >= 64) return (uint64_t)integer;
    if (integer < -2147483648LL || integer > 2147483647LL) return indefinite;
    return (uint64_t)integer & 0xFFFFFFFFu;
}

/* Legacy floating-point precision and signed-integer conversions. */
static int run_conversion(xpider_cpu *cpu, unsigned rex, unsigned mandatory,
                          unsigned second) {
    struct operand op;
    uint64_t next_rip, source = 0, low = 0, high = 0;
    unsigned register_width = (rex & 8) ? 64 : 32;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (second == 0x5A) {
        if (mandatory == 0 || mandatory == 0x66) {
            unsigned kind = mandatory == 0 ? XPIDER_VEC_CVTPS2PD : XPIDER_VEC_CVTPD2PS;
            return xpider_xmm_alu(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, next_rip),
                (unsigned)reg, kind | (op.kind == OP_REG ? 0 : XPIDER_VEC_MEMORY));
        }
        if (mandatory != 0xF2 && mandatory != 0xF3) return -1;
        {
            unsigned source_width = mandatory == 0xF2 ? 64 : 32;
            unsigned target_width = source_width == 32 ? 64 : 32;
            uint64_t source_mask = width_mask(source_width);
            uint64_t target_mask = width_mask(target_width);
            uint64_t bits;
            if (op.kind == OP_REG) {
                source = cpu->xmm[op.reg][0] & source_mask;
            } else if (!load_n(cpu, address_of(cpu, &op, next_rip),
                               source_width / 8, &source)) {
                return 0;
            }
            bits = fp_precision_bits(source, source_width, target_width);
            cpu->xmm[reg][0] = (cpu->xmm[reg][0] & ~target_mask)
                               | (bits & target_mask);
            return 1;
        }
    }
    if (second == 0x5B) {
        unsigned lane;
        if (mandatory != 0 && mandatory != 0x66 && mandatory != 0xF3) return -1;
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        cpu->xmm[reg][0] = 0;
        cpu->xmm[reg][1] = 0;
        for (lane = 0; lane < 4; lane++) {
            uint32_t raw = (uint32_t)(((lane < 2 ? low : high)
                                       >> (32 * (lane % 2))) & 0xFFFFFFFFu);
            uint32_t bits;
            if (mandatory == 0) {
                float single = (float)(int32_t)raw;
                memcpy(&bits, &single, sizeof bits);
            } else {
                bits = (uint32_t)fp_to_int_round(raw, 32, 32, mandatory == 0xF3);
            }
            if (lane < 2) cpu->xmm[reg][0] |= (uint64_t)bits << (32 * lane);
            else cpu->xmm[reg][1] |= (uint64_t)bits << (32 * (lane - 2));
        }
        return 1;
    }
    if (second == 0xE6) {
        if (mandatory == 0xF3) {
            /* CVTDQ2PD reads precisely two low signed dwords. */
            if (op.kind == OP_REG) low = cpu->xmm[op.reg][0];
            else if (!load_n(cpu, address_of(cpu, &op, next_rip), 8, &low)) return 0;
            cpu->xmm[reg][0] = fp_to_bits((double)(int32_t)(uint32_t)low, 64);
            cpu->xmm[reg][1] = fp_to_bits((double)(int32_t)(uint32_t)(low >> 32), 64);
            return 1;
        }
        if (mandatory != 0x66 && mandatory != 0xF2) return -1;
        /* Narrow the complete m128/register snapshot and clear XMM[127:64].
         * Legacy encodings leave the upper YMM half untouched. */
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        cpu->xmm[reg][0] = (fp_to_int_round(low, 64, 32, mandatory == 0x66) & UINT32_MAX)
            | ((fp_to_int_round(high, 64, 32, mandatory == 0x66) & UINT32_MAX) << 32);
        cpu->xmm[reg][1] = 0;
        return 1;
    }
    if (second == 0x2C || second == 0x2A) {
        unsigned fp_width = mandatory == 0xF2 ? 64 : 32;
        if (mandatory != 0xF2 && mandatory != 0xF3) return -1;
        if (second == 0x2C) {
            if (op.kind == OP_REG) {
                source = cpu->xmm[op.reg][0] & width_mask(fp_width);
            } else if (!load_n(cpu, address_of(cpu, &op, next_rip),
                               fp_width / 8, &source)) {
                return 0;
            }
            write_reg(cpu, reg, fp_to_int_bits(source, fp_width,
                                               register_width),
                      register_width);
            return 1;
        }
        {
            uint64_t bits, mask = width_mask(fp_width);
            if (!read_operand(cpu, &op, register_width, next_rip, &source))
                return 0;
            if (fp_width >= 64) {
                bits = fp_to_bits((double)signed_of(source, register_width), 64);
            } else {
                float single = (float)signed_of(source, register_width);
                uint32_t raw;
                memcpy(&raw, &single, sizeof raw);
                bits = raw;
            }
            cpu->xmm[reg][0] = (cpu->xmm[reg][0] & ~mask) | (bits & mask);
            return 1;
        }
    }
    return -1;
}

/* SSE moves, arithmetic and comparisons in the bounded native subset.
 * Semantic notes copied from the interpreter:
 *   - MOVSS/MOVSD between registers replace the low lane and keep the rest;
 *   - MOVSS/MOVSD from memory replace the whole register (the others zero);
 *   - MOVSS/MOVSD to memory write only the low lane;
 *   - MOVAPS/MOVAPD/MOVDQA fault on a misaligned address, MOVUPS/MOVDQU do not. */
static uint64_t shift_lanes(uint64_t value, unsigned lane_bits, unsigned count,
                            int kind);

int xpider_xmm_shift(xpider_cpu *cpu, uint64_t count,
                     unsigned reg, uint64_t kind) {
    static const unsigned widths[] = {16, 16, 16, 32, 32, 32, 64, 64};
    static const int directions[] = {0, 1, 2, 0, 1, 2, 0, 2};
    uint64_t low, high;
    unsigned bits;
    if (cpu == NULL || reg >= 16 || count > 255 || kind > XPIDER_SHIFT_LAST)
        return 0;
    low = cpu->xmm[reg][0];
    high = cpu->xmm[reg][1];
    if (kind < XPIDER_SHIFT_RDQ) {
        low = shift_lanes(low, widths[kind], (unsigned)count, directions[kind]);
        high = shift_lanes(high, widths[kind], (unsigned)count, directions[kind]);
    } else {
        /* Whole XMM byte shifts cross the 64-bit half boundary. */
        bits = (unsigned)count * 8;
        if (bits >= 128) {
            low = high = 0;
        } else if (bits && kind == XPIDER_SHIFT_RDQ) {
            if (bits >= 64) {
                low = high >> (bits - 64);
                high = 0;
            } else {
                low = (low >> bits) | (high << (64 - bits));
                high >>= bits;
            }
        } else if (bits) {
            if (bits >= 64) {
                high = low << (bits - 64);
                low = 0;
            } else {
                high = (high << bits) | (low >> (64 - bits));
                low <<= bits;
            }
        }
    }
    cpu->xmm[reg][0] = low;
    cpu->xmm[reg][1] = high;
    return 1;
}

static int packed_shift_kind(unsigned opcode, unsigned extension) {
    if (opcode == 0x71 || opcode == 0x72) {
        int base = opcode == 0x71 ? XPIDER_SHIFT_R16 : XPIDER_SHIFT_R32;
        if (extension == 2) return base;
        if (extension == 4) return base + 1;
        if (extension == 6) return base + 2;
    } else if (opcode == 0x73) {
        if (extension == 2) return XPIDER_SHIFT_R64;
        if (extension == 6) return XPIDER_SHIFT_L64;
        if (extension == 3) return XPIDER_SHIFT_RDQ;
        if (extension == 7) return XPIDER_SHIFT_LDQ;
    }
    return -1;
}

/* Byte-masked writes through the implicit RDI address. Check every
 * selected byte before publication; unselected bytes are not accessed. */
static int maskmovdqu(xpider_cpu *cpu, int source, int mask) {
    uint64_t address = cpu->regs[7];
    unsigned active = 0;
    for (unsigned i = 0; i < 16; ++i) {
        if (!(cpu->xmm[mask][i / 8] & (UINT64_C(0x80) << ((i % 8) * 8)))) continue;
        if (address > UINT64_MAX - i
                || find_segment(cpu, address + i, 1, XPIDER_PERM_WRITE) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_WRITE, address > UINT64_MAX - i ? address : address + i);
            return 0;
        }
        active |= 1u << i;
    }
    for (unsigned i = 0; i < 16; ++i) {
        if ((active & (1u << i))
                && !store_n(cpu, address + i, 1, cpu->xmm[source][i / 8] >> ((i % 8) * 8)))
            return 0;
    }
    return 1;
}

/* Shared SSE3/AVX lane arithmetic. The caller snapshots the complete
 * sources before invoking this function, and publishes with its own
 * legacy or VEX upper-half rule. */
static void fp_horizontal(unsigned opcode, unsigned bits, unsigned lane_bits,
                          const uint64_t *left, const uint64_t *source,
                          uint64_t *result) {
    unsigned index, lane;
    for (index = 0; index < 4; index++) result[index] = 0;
    unsigned lanes = 128 / lane_bits;
    uint64_t mask = width_mask(lane_bits);
    for (index = 0; index < bits / 128; index++) {
        for (lane = 0; lane < lanes; lane++) {
            unsigned a, b, op_kind;
            const uint64_t *first, *second;
            if (opcode == 0xD0) {
                a = b = index * lanes + lane;
                first = left;
                second = source;
                op_kind = lane % 2 == 0 ? 0x5C : 0x58;
            } else {
                a = index * lanes + 2 * (lane % (lanes / 2));
                b = a + 1;
                first = second = lane < lanes / 2 ? left : source;
                op_kind = opcode == 0x7D ? 0x5C : 0x58;
            }
            uint64_t x = (first[a * lane_bits / 64] >> (a * lane_bits % 64)) & mask;
            uint64_t y = (second[b * lane_bits / 64] >> (b * lane_bits % 64)) & mask;
            unsigned out = index * lanes + lane;
            result[out * lane_bits / 64] |=
                (fp_operation(op_kind, x, y, lane_bits) & mask) << (out * lane_bits % 64);
        }
    }
}

static int run_sse(xpider_cpu *cpu, unsigned rex, unsigned mandatory,
                   unsigned second) {
    struct operand op;
    uint64_t next_rip, low = 0, high = 0, source = 0;
    unsigned width = (rex & 8) ? 64 : 32;
    int reg, store, aligned = 0, scalar = 0;
    if (second == 0xD0 || second == 0x7C || second == 0x7D) {
        uint64_t left[4] = {0}, right[4] = {0}, result[4];
        if (mandatory != 0x66 && mandatory != 0xF2) return -1;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if (!read_vector(cpu, &op, cpu->rip, 1, &right[0], &right[1])) return 0;
        left[0] = cpu->xmm[reg][0];
        left[1] = cpu->xmm[reg][1];
        fp_horizontal(second, 128, mandatory == 0x66 ? 64 : 32, left, right, result);
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
        return 1;
    }
    if (second == 0x10 || second == 0x11) {
        store = second == 0x11;
        if (mandatory == 0xF3) scalar = 32;
        else if (mandatory == 0xF2) scalar = 64;
        else if (mandatory != 0 && mandatory != 0x66) return -1;
    } else if (second == 0x28 || second == 0x29) {
        if (mandatory != 0 && mandatory != 0x66) return -1;
        store = second == 0x29;
        aligned = 1;
    } else if (second == 0x2B || second == 0xE7) {
        if (mandatory != 0x66 && (second != 0x2B || mandatory != 0)) return -1;
        store = 1;
        aligned = 1;
    } else if (second == 0xF7) {
        if (mandatory != 0x66) return -1;
    } else if (second == 0x6F || second == 0x7F) {
        if (mandatory == 0x66) aligned = 1;
        else if (mandatory != 0xF3) return -1;
        store = second == 0x7F;
    } else if (second == 0x12 || second == 0x13 || second == 0x16 || second == 0x17) {
        if (mandatory != 0 && mandatory != 0x66
                && !(mandatory == 0xF2 && second == 0x12)
                && !(mandatory == 0xF3 && (second == 0x12 || second == 0x16))) return -1;
    } else if (second == 0x14 || second == 0x15 || second == 0x50 || second == 0xC6) {
        if (mandatory != 0 && mandatory != 0x66) return -1;
    } else if (second >= 0x54 && second <= 0x57) {
        /* Packed PS/PD logical operations accept no prefix or 66. */
        if (mandatory != 0 && mandatory != 0x66) return -1;
    } else if (second == 0x70) {
        if (mandatory != 0x66 && mandatory != 0xF2 && mandatory != 0xF3) return -1;
    } else if (packed_xmm_kind(second) >= 0 || packed_narrow_kind(second) >= 0
            || packed_unpack_kind(second) >= 0
            || (second >= 0x71 && second <= 0x73)) {
        /* Only the SSE2 XMM forms, not unprefixed MMX encodings. */
        if (mandatory != 0x66) return -1;
    } else if (second == 0x6E || second == 0x7E || second == 0xD7
            || second == 0xC4 || second == 0xC5) {
        if (mandatory != 0x66) return -1;
    } else if (second == 0x2E || second == 0x2F) {
        if (mandatory != 0 && mandatory != 0x66) return -1;
    } else if (second == 0x51 || second == 0x58 || second == 0x59 || second == 0x5C
            || second == 0x5D || second == 0x5E || second == 0x5F) {
        if (mandatory != 0 && mandatory != 0x66 && mandatory != 0xF2
                && mandatory != 0xF3) return -1;
    } else {
        return -1;
    }
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (second == 0xF7) {
        if (op.kind != OP_REG) return -1;
        return maskmovdqu(cpu, reg, op.reg);
    }
    if ((second == 0x2B || second == 0xE7) && op.kind == OP_REG) return -1;
    if ((mandatory == 0xF2 && second == 0x12)
            || (mandatory == 0xF3 && (second == 0x12 || second == 0x16))) {
        unsigned kind = mandatory == 0xF2 ? 2 : (unsigned)(second == 0x16);
        return xpider_xmm_duplicate(cpu,
            op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, next_rip),
            (unsigned)reg, kind | (op.kind == OP_REG ? 0 : XPIDER_DUP_MEMORY));
    }
    if (second == 0x12 || second == 0x13 || second == 0x16 || second == 0x17) {
        unsigned half = second == 0x16 || second == 0x17;
        int writing = second == 0x13 || second == 0x17;
        if (op.kind == OP_REG) {
            if (mandatory || writing) return -1;
            return xpider_xmm_half_move(cpu, (uint64_t)op.reg, (unsigned)reg,
                                        XPIDER_HALF_REG | half);
        }
        if (writing) {
            /* The direct core records executable writes and stops its window
             * as usual; only the emitter must fall back before the store. */
            return store_n(cpu, address_of(cpu, &op, next_rip), 8, cpu->xmm[reg][half]);
        }
        return xpider_xmm_half_move(cpu, address_of(cpu, &op, next_rip),
                                    (unsigned)reg, XPIDER_HALF_LOAD | half);
    }
    if (second >= 0x71 && second <= 0x73) {
        int kind = packed_shift_kind(second, (unsigned)reg & 7u);
        uint8_t count;
        if (op.kind != OP_REG || kind < 0) return -1;
        if (!fetch8(cpu, &count)) return 0;
        return xpider_xmm_shift(cpu, count, (unsigned)op.reg, (uint64_t)kind);
    }
    if (second == 0x6E) {
        /* MOVD/MOVQ xmm, r/m: the vector register is the destination. */
        if (!read_operand(cpu, &op, width, next_rip, &source)) return 0;
        cpu->xmm[reg][0] = source & width_mask(width);
        cpu->xmm[reg][1] = 0;
        return 1;
    }
    if (second == 0x7E) {
        /* MOVD/MOVQ r/m, xmm writes only the low lane. */
        if (!write_operand(cpu, &op, width, next_rip,
                           cpu->xmm[reg][0] & width_mask(width))) return 0;
        return 1;
    }
    if (second == 0x50) {
        if (op.kind != OP_REG) return -1;
        return xpider_xmm_scalar(cpu, (unsigned)op.reg, (unsigned)reg,
                                 mandatory == 0x66 ? XPIDER_SCALAR_QWORD_MASK : XPIDER_SCALAR_DWORD_MASK);
    }
    if (second == 0xD7) {
        if (op.kind != OP_REG) return -1;
        return xpider_xmm_scalar(cpu, (unsigned)op.reg, (unsigned)reg,
                                 XPIDER_SCALAR_BYTE_MASK);
    }
    if (second == 0xC4 || second == 0xC5) {
        uint8_t control;
        if (second == 0xC5 && op.kind != OP_REG) return -1;
        if (!fetch8(cpu, &control)) return 0;
        if (op.kind == OP_REG)
            return xpider_xmm_scalar(cpu, (unsigned)op.reg, (unsigned)reg,
                    control | (second == 0xC5 ? XPIDER_SCALAR_EXTRACT : XPIDER_SCALAR_INSERT_REG));
        return xpider_xmm_scalar(cpu, address_of(cpu, &op, cpu->rip), (unsigned)reg,
                                 control | XPIDER_SCALAR_INSERT_MEM);
    }
    if (second == 0x2E || second == 0x2F) {
        /* COMISS/COMISD and the unordered variants set the comparison flags. */
        unsigned fp_width = mandatory == 0x66 ? 64 : 32;
        uint64_t source_bits = 0, destination_bits;
        if (op.kind == OP_REG) {
            source_bits = cpu->xmm[op.reg][0] & width_mask(fp_width);
        } else if (!load_n(cpu, address_of(cpu, &op, next_rip),
                           fp_width / 8, &source_bits)) {
            return 0;
        }
        destination_bits = cpu->xmm[reg][0] & width_mask(fp_width);
        if (fp_is_nan(destination_bits, fp_width)
                || fp_is_nan(source_bits, fp_width)) {
            set_flag(cpu, XPIDER_FLAG_ZF, 1);
            set_flag(cpu, XPIDER_FLAG_PF, 1);
            set_flag(cpu, XPIDER_FLAG_CF, 1);
        } else {
            double left = fp_from_bits(destination_bits, fp_width);
            double right = fp_from_bits(source_bits, fp_width);
            set_flag(cpu, XPIDER_FLAG_ZF, left == right);
            set_flag(cpu, XPIDER_FLAG_PF, 0);
            set_flag(cpu, XPIDER_FLAG_CF, left < right);
        }
        set_flag(cpu, XPIDER_FLAG_SF, 0);
        set_flag(cpu, XPIDER_FLAG_OF, 0);
        return 1;
    }
    if (second == 0x51 || second == 0x58 || second == 0x59 || second == 0x5C
            || second == 0x5D || second == 0x5E || second == 0x5F) {
        /* SQRT/ADD/MUL/SUB/MIN/DIV/MAX: packed 32 without a prefix, packed 64 with 66,
         * scalar 64 with F2 and scalar 32 with F3. */
        unsigned fp_width = (mandatory == 0x66 || mandatory == 0xF2) ? 64 : 32;
        int scalar_form = mandatory == 0xF2 || mandatory == 0xF3;
        if (scalar_form) {
            uint64_t mask = width_mask(fp_width);
            uint64_t source_bits;
            if (op.kind == OP_REG) {
                source_bits = cpu->xmm[op.reg][0] & mask;
            } else if (!load_n(cpu, address_of(cpu, &op, next_rip),
                               fp_width / 8, &source_bits)) {
                return 0;
            }
            {
                uint64_t result_bits = fp_operation(second,
                                                    cpu->xmm[reg][0] & mask,
                                                    source_bits, fp_width);
                cpu->xmm[reg][0] = (cpu->xmm[reg][0] & ~mask)
                                   | (result_bits & mask);
            }
            return 1;
        }
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        if (fp_width >= 64) {
            cpu->xmm[reg][0] = fp_operation(second, cpu->xmm[reg][0], low, 64);
            cpu->xmm[reg][1] = fp_operation(second, cpu->xmm[reg][1], high, 64);
            return 1;
        }
        {
            unsigned lane;
            for (lane = 0; lane < 4; lane++) {
                uint64_t *half = &cpu->xmm[reg][lane < 2 ? 0 : 1];
                unsigned shift = (unsigned)(32 * (lane % 2));
                uint64_t left = (*half >> shift) & 0xFFFFFFFFu;
                uint64_t right = ((lane < 2 ? low : high) >> shift) & 0xFFFFFFFFu;
                uint64_t result_bits = fp_operation(second, left, right, 32);
                *half = (*half & ~((uint64_t)0xFFFFFFFFu << shift))
                        | (result_bits << shift);
            }
        }
        return 1;
    }
    if (second == 0x14 || second == 0x15) {
        unsigned kind = (mandatory == 0x66 ? 3u : 2u)
                      | (second == 0x15 ? XPIDER_UNPACK_HIGH : 0u);
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        xmm_apply_unpack(cpu, (unsigned)reg, kind, low, high);
        return 1;
    }
    if (packed_unpack_kind(second) >= 0) {
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        xmm_apply_unpack(cpu, (unsigned)reg, (unsigned)packed_unpack_kind(second), low, high);
        return 1;
    }
    if (packed_narrow_kind(second) >= 0) {
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        xmm_apply_pack(cpu, (unsigned)reg, (unsigned)packed_narrow_kind(second), low, high);
        return 1;
    }
    if (packed_xmm_kind(second) >= 0) {
        unsigned kind = (unsigned)packed_xmm_kind(second);
        if (!read_vector(cpu, &op, next_rip, 0, &low, &high)) return 0;
        xmm_apply_lanes(cpu, (unsigned)reg, kind, low, high);
        return 1;
    }
    if (second == 0xC6) {
        uint8_t immediate;
        if (!fetch8(cpu, &immediate)) return 0;
        if (!read_vector(cpu, &op, cpu->rip, 0, &low, &high)) return 0;
        xmm_apply_fp_shuffle(cpu, (unsigned)reg, mandatory == 0x66 ? 64 : 32,
                             immediate, low, high);
        return 1;
    }
    if (second == 0x70) {
        unsigned kind = mandatory == 0x66 ? XPIDER_SHUFFLE_D
                      : mandatory == 0xF3 ? XPIDER_SHUFFLE_HW : XPIDER_SHUFFLE_LW;
        uint8_t immediate;
        if (!fetch8(cpu, &immediate)) return 0;
        if (!read_vector(cpu, &op, cpu->rip, 0, &low, &high)) return 0;
        shuffle_lane(low, high, kind, immediate, &cpu->xmm[reg][0], &cpu->xmm[reg][1]);
        return 1;
    }
    if (scalar) {
        uint64_t mask = scalar == 32 ? 0xFFFFFFFFu : ~(uint64_t)0;
        if (!store) {
            if (op.kind == OP_REG) {
                source = cpu->xmm[op.reg][0] & mask;
                cpu->xmm[reg][0] = (cpu->xmm[reg][0] & ~mask) | source;
            } else {
                if (!load_n(cpu, address_of(cpu, &op, next_rip),
                            (unsigned)(scalar / 8), &source)) return 0;
                cpu->xmm[reg][0] = source;
                cpu->xmm[reg][1] = 0;
            }
            return 1;
        }
        source = cpu->xmm[reg][0] & mask;
        if (op.kind == OP_REG) {
            cpu->xmm[op.reg][0] = (cpu->xmm[op.reg][0] & ~mask) | source;
            return 1;
        }
        return store_n(cpu, address_of(cpu, &op, next_rip),
                       (unsigned)(scalar / 8), source) ? 1 : 0;
    }
    if (!store) {
        if (!read_vector(cpu, &op, next_rip, aligned, &low, &high)) return 0;
        cpu->xmm[reg][0] = low;
        cpu->xmm[reg][1] = high;
        return 1;
    }
    return write_vector(cpu, &op, next_rip, aligned, cpu->xmm[reg][0],
                        cpu->xmm[reg][1]) ? 1 : 0;
}

/* One instruction. Returns 1 when it completed, 0 after a fault and -1 when
 * the instruction is outside the subset (the caller then restores RIP). */
/* --- VEX (AVX) ---------------------------------------------------------- */

/* The subset mirrors the interpreter's: vector moves, packed arithmetic that
 * the interpreter also implements, the bitwise forms and VZEROUPPER. Anything
 * else stays unsupported and is handed back, which the hybrid runner already
 * handles by stepping the instruction in Python. */
struct vex_prefix {
    unsigned rex;
    unsigned map;
    unsigned vvvv;
    unsigned bits;
    unsigned pp;
};

static int decode_vex(xpider_cpu *cpu, uint8_t first, struct vex_prefix *out) {
    uint8_t second, third;
    if (first == 0xC5) {
        if (!fetch8(cpu, &second)) return 0;
        out->rex = (second & 0x80) ? 0 : 4;
        out->map = 1;
        out->vvvv = (unsigned)((~(second >> 3)) & 0xF);
        out->bits = (second & 4) ? 256 : 128;
        out->pp = second & 3;
        return 1;
    }
    if (!fetch8(cpu, &second)) return 0;
    if (!fetch8(cpu, &third)) return 0;
    out->rex = ((second & 0x80) ? 0 : 4) | ((second & 0x40) ? 0 : 2)
               | ((second & 0x20) ? 0 : 1) | ((third & 0x80) ? 8 : 0);
    out->map = second & 0x1F;
    out->vvvv = (unsigned)((~(third >> 3)) & 0xF);
    out->bits = (third & 4) ? 256 : 128;
    out->pp = third & 3;
    return 1;
}

/* A 128- or 256-bit value as four 64-bit words, little endian. The low 128
 * bits live in the XMM file and the upper half in the YMM one. */
static void read_vec(const xpider_cpu *cpu, int index, unsigned bits,
                     uint64_t *words) {
    words[0] = cpu->xmm[index][0];
    words[1] = cpu->xmm[index][1];
    if (bits == 256) {
        words[2] = cpu->ymm[index][0];
        words[3] = cpu->ymm[index][1];
    } else {
        words[2] = 0;
        words[3] = 0;
    }
}

/* A VEX.128 write clears the upper half, exactly like the interpreter. */
static void write_vec(xpider_cpu *cpu, int index, unsigned bits,
                      const uint64_t *words) {
    cpu->xmm[index][0] = words[0];
    cpu->xmm[index][1] = words[1];
    if (bits == 256) {
        cpu->ymm[index][0] = words[2];
        cpu->ymm[index][1] = words[3];
    } else {
        cpu->ymm[index][0] = 0;
        cpu->ymm[index][1] = 0;
    }
}

static int read_vec_operand(xpider_cpu *cpu, const struct operand *op,
                            unsigned bits, int aligned, uint64_t next_rip,
                            uint64_t *words) {
    uint64_t address;
    unsigned index;
    if (op->kind == OP_REG) {
        read_vec(cpu, op->reg, bits, words);
        return 1;
    }
    address = address_of(cpu, op, next_rip);
    if (aligned && (address & (uint64_t)(bits / 8 - 1))) {
        raise_fault(cpu, XPIDER_FAULT_READ, address);
        return 0;
    }
    for (index = 0; index < bits / 64; index++)
        if (!load_n(cpu, address + index * 8, 8, &words[index])) return 0;
    return 1;
}

/* DPPS/DPPD: read full operands even for a zero mask. One dot per
 * 128-bit half, fixed pairwise association, independently broadcast. */
static int run_dot(xpider_cpu *cpu, unsigned rex, unsigned bits, int first,
                   unsigned lane_bits) {
    struct operand op;
    uint64_t left[4], source[4], result[4] = {0, 0, 0, 0};
    uint64_t mask = width_mask(lane_bits);
    unsigned lanes = 128 / lane_bits;
    uint8_t immediate;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op) || !fetch8(cpu, &immediate)) return 0;
    if (op.kind != OP_REG) {
        uint64_t address = address_of(cpu, &op, cpu->rip);
        if (find_segment(cpu, address, bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
    }
    if (!read_vec_operand(cpu, &op, bits, 0, cpu->rip, source)) return 0;
    read_vec(cpu, first < 0 ? reg : first, bits, left);
    for (unsigned base = 0; base < bits / 64; base += 2) {
        uint64_t product[4] = {0, 0, 0, 0};
        for (unsigned i = 0; i < lanes; i++) {
            unsigned word = base + (lane_bits * i) / 64;
            unsigned shift = (lane_bits * i) % 64;
            if (immediate & (1u << (4 + i)))
                product[i] = fp_operation(0x59, (left[word] >> shift) & mask,
                                          (source[word] >> shift) & mask, lane_bits);
        }
        uint64_t sum = fp_operation(0x58, product[0], product[1], lane_bits);
        if (lanes == 4) {
            uint64_t high = fp_operation(0x58, product[2], product[3], lane_bits);
            sum = fp_operation(0x58, sum, high, lane_bits);
        }
        for (unsigned i = 0; i < lanes; i++)
            if (immediate & (1u << i))
                result[base + (lane_bits * i) / 64] |= sum << ((lane_bits * i) % 64);
    }
    if (first < 0) {
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
    } else write_vec(cpu, reg, bits, result);
    return 1;
}

/* first < 0 is the destructive legacy form, which preserves upper YMM.
 * Both sources are complete snapshots before any destination write. */
static int run_mpsad(xpider_cpu *cpu, unsigned rex, unsigned bits, int first) {
    struct operand op;
    uint64_t left[4], source[4], result[4] = {0, 0, 0, 0};
    uint8_t immediate;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    if (!fetch8(cpu, &immediate)) return 0;
    if (op.kind != OP_REG) {
        uint64_t address = address_of(cpu, &op, cpu->rip);
        if (find_segment(cpu, address, bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
    }
    if (!read_vec_operand(cpu, &op, bits, 0, cpu->rip, source)) return 0;
    read_vec(cpu, first < 0 ? reg : first, bits, left);
    for (unsigned half = 0; half < bits / 128; half++) {
        unsigned control = (immediate >> (3 * half)) & 7u;
        unsigned a = 16 * half + ((control & 4u) ? 4u : 0u);
        unsigned b = 16 * half + 4 * (control & 3u);
        for (unsigned lane = 0; lane < 8; lane++) {
            unsigned total = 0;
            for (unsigned j = 0; j < 4; j++) {
                unsigned ai = a + lane + j, bi = b + j;
                unsigned x = (unsigned)(left[ai / 8] >> (8 * (ai % 8))) & 255u;
                unsigned y = (unsigned)(source[bi / 8] >> (8 * (bi % 8))) & 255u;
                total += x >= y ? x - y : y - x;
            }
            result[half * 2 + lane / 4] |= (uint64_t)total << (16 * (lane % 4));
        }
    }
    if (first < 0) {
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
    } else {
        write_vec(cpu, reg, bits, result);
    }
    return 1;
}

/* Absolute signed length, capped before narrowing. Unsigned subtraction
 * handles INT_MIN in either input width without signed overflow. */
static unsigned string_length(uint64_t value, unsigned width, unsigned lanes) {
    uint64_t mask = width_mask(width);
    value &= mask;
    if (value & (UINT64_C(1) << (width - 1))) value = (0 - value) & mask;
    return value > lanes ? lanes : (unsigned)value;
}

static int run_pcmpstr(xpider_cpu *cpu, unsigned rex, unsigned opcode, int vex) {
    struct operand op;
    uint64_t left[2], right[2], result[4] = {0, 0, 0, 0};
    int a[16], b[16], reg;
    uint8_t immediate;
    unsigned bits, lanes, mask, al, bl, aggregate, res = 0;
    if (!decode_modrm(cpu, rex, &reg, &op) || !fetch8(cpu, &immediate)) return 0;
    if (op.kind != OP_REG) {
        uint64_t address = address_of(cpu, &op, cpu->rip);
        if (find_segment(cpu, address, 16, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
    }
    if (!read_vec_operand(cpu, &op, 128, 0, cpu->rip, right)) return 0;
    read_vec(cpu, reg, 128, left);
    bits = immediate & 1u ? 16u : 8u;
    lanes = 128u / bits;
    mask = (1u << bits) - 1u;
    for (unsigned i = 0; i < lanes; i++) {
        unsigned shift = i * bits;
        unsigned av = (unsigned)(left[shift / 64] >> (shift % 64)) & mask;
        unsigned bv = (unsigned)(right[shift / 64] >> (shift % 64)) & mask;
        unsigned sign = immediate & 2u ? (1u << (bits - 1)) : 0u;
        a[i] = (int)(av ^ sign) - (int)sign;
        b[i] = (int)(bv ^ sign) - (int)sign;
    }
    al = bl = lanes;
    if (opcode <= 0x61) {
        unsigned width = rex & 8u ? 64u : 32u;
        al = string_length(cpu->regs[0], width, lanes);
        bl = string_length(cpu->regs[2], width, lanes);
    } else {
        for (unsigned i = 0; i < lanes; i++) {
            if (!a[i] && al == lanes) al = i;
            if (!b[i] && bl == lanes) bl = i;
        }
    }
    aggregate = (immediate >> 2) & 3u;
    for (unsigned i = 0; i < lanes; i++) {
        int matches = 0;
        if (aggregate == 0 && i < bl) {
            for (unsigned j = 0; j < al; j++) matches |= a[j] == b[i];
        } else if (aggregate == 1 && i < bl) {
            for (unsigned j = 0; j + 1 < al; j += 2)
                matches |= a[j] <= b[i] && b[i] <= a[j+1];
        } else if (aggregate == 2) {
            matches = (i >= al && i >= bl) || (i < al && i < bl && a[i] == b[i]);
        } else if (aggregate == 3) {
            matches = 1;
            for (unsigned j = 0; j < lanes - i && matches; j++)
                matches = j >= al || (i+j < bl && a[j] == b[i+j]);
        }
        res |= (unsigned)matches << i;
    }
    if (immediate & 0x10u)
        res ^= (1u << (immediate & 0x20u ? bl : lanes)) - 1u;
    if (opcode & 1u) {
        unsigned index = lanes;
        for (unsigned i = 0; i < lanes; i++) {
            if (res & (1u << i)) {
                index = i;
                if (!(immediate & 0x40u)) break;
            }
        }
        write_reg(cpu, 1, index, 32);
    } else {
        if (immediate & 0x40u) {
            for (unsigned i = 0; i < lanes; i++) {
                unsigned shift = i * bits;
                if (res & (1u << i)) result[shift / 64] |= (uint64_t)mask << (shift % 64);
            }
        } else {
            result[0] = res;
        }
        if (vex) write_vec(cpu, 0, 128, result);
        else {
            cpu->xmm[0][0] = result[0];
            cpu->xmm[0][1] = result[1];
        }
    }
    set_flag(cpu, XPIDER_FLAG_CF, res != 0);
    set_flag(cpu, XPIDER_FLAG_ZF, bl < lanes);
    set_flag(cpu, XPIDER_FLAG_SF, al < lanes);
    set_flag(cpu, XPIDER_FLAG_OF, res & 1u);
    set_flag(cpu, XPIDER_FLAG_PF, 0);
    return 1;
}

static int write_vec_operand(xpider_cpu *cpu, const struct operand *op,
                             unsigned bits, int aligned, uint64_t next_rip,
                             const uint64_t *words) {
    uint64_t address;
    unsigned index;
    if (op->kind == OP_REG) {
        write_vec(cpu, op->reg, bits, words);
        return 1;
    }
    address = address_of(cpu, op, next_rip);
    if (aligned && (address & (uint64_t)(bits / 8 - 1))) {
        raise_fault(cpu, XPIDER_FAULT_WRITE, address);
        return 0;
    }
    for (index = 0; index < bits / 64; index++)
        if (!store_n(cpu, address + index * 8, 8, words[index])) return 0;
    return 1;
}

static void packed_fp(unsigned opcode, const uint64_t *left,
                      const uint64_t *source, unsigned words,
                      unsigned lane_bits, uint64_t *out) {
    unsigned index, lane;
    if (lane_bits == 32) {
        for (index = 0; index < words; index++) {
            out[index] = 0;
            for (lane = 0; lane < 2; lane++) {
                uint64_t a = (left[index] >> (32 * lane)) & 0xFFFFFFFFu;
                uint64_t b = (source[index] >> (32 * lane)) & 0xFFFFFFFFu;
                out[index] |= (uint64_t)fp_operation(opcode, a, b, 32)
                              << (32 * lane);
            }
        }
        return;
    }
    for (index = 0; index < words; index++)
        out[index] = fp_operation(opcode, left[index], source[index], 64);
}

/* The low lane of an r/m operand, for the scalar VEX forms. */
static int read_vec_scalar(xpider_cpu *cpu, const struct operand *op,
                           unsigned lane_bits, uint64_t next_rip,
                           uint64_t *out) {
    if (op->kind == OP_REG) {
        *out = cpu->xmm[op->reg][0] & width_mask(lane_bits);
        return 1;
    }
    return load_n(cpu, address_of(cpu, op, next_rip), lane_bits / 8, out);
}

/* Per-lane shift of one 128-bit half, matching the interpreter's rule that
 * the count saturates at the lane width. */
static uint64_t shift_lanes(uint64_t value, unsigned lane_bits, unsigned count,
                            int kind) {
    uint64_t mask = width_mask(lane_bits);
    uint64_t result = 0;
    unsigned lane;
    if (count >= lane_bits) {
        /* Shifting by the whole width is undefined in C: saturate instead. */
        count = lane_bits;
    }
    for (lane = 0; lane < 64 / lane_bits; lane++) {
        uint64_t part = (value >> (lane * lane_bits)) & mask;
        if (count >= lane_bits) {
            part = (kind == 1 && (part & ((uint64_t)1 << (lane_bits - 1))))
                   ? mask : 0;
        } else if (kind == 0) {
            part >>= count;
        } else if (kind == 1) {
            uint64_t sign = (uint64_t)1 << (lane_bits - 1);
            int64_t signed_part = (part & sign)
                                  ? (int64_t)(part | ~mask) : (int64_t)part;
            part = (uint64_t)(signed_part >> count) & mask;
        } else {
            part = (part << count) & mask;
        }
        result |= part << (lane * lane_bits);
    }
    return result;
}

/* One 128-bit lane of VSHUFPS/VSHUFPD: the low lanes come from the first
 * source (VEX.vvvv) and the high ones from the r/m operand. */
static void shuffle_fp_lane(const uint64_t *first, const uint64_t *second,
                            unsigned lane_bits, unsigned immediate,
                            uint64_t *out) {
    unsigned lanes = 128 / lane_bits;
    unsigned lane;
    for (lane = 0; lane < lanes; lane++) {
        unsigned index = (immediate >> ((lane_bits == 64 ? 1 : 2) * lane)) & (lanes - 1);
        const uint64_t *group = lane < lanes / 2 ? first : second;
        unsigned bit = index * lane_bits;
        uint64_t value = (group[bit / 64] >> (bit % 64)) & width_mask(lane_bits);
        unsigned target = lane * lane_bits;
        out[target / 64] |= value << (target % 64);
    }
}

/* Legacy/VEX.66.0F3A narrow transfers. The operand size selects
 * the complete memory span, not the width of a GPR destination. */
static int run_lane_transfer_3a(xpider_cpu *cpu, unsigned rex, int first,
                                unsigned opcode) {
    struct operand op;
    uint64_t value, words[4];
    uint8_t immediate;
    unsigned width, shift, word;
    int reg;
    width = opcode == 0x14 || opcode == 0x20 ? 8u :
            opcode == 0x15 ? 16u :
            ((opcode == 0x16 || opcode == 0x22) && (rex & 8)) ? 64u : 32u;
    if (!decode_modrm(cpu, rex, &reg, &op) || !fetch8(cpu, &immediate)) return 0;
    uint64_t mask = width_mask(width);
    if (opcode < 0x20) {
        shift = width * (immediate & (128 / width - 1));
        read_vec(cpu, reg, 128, words);
        value = (words[shift / 64] >> (shift % 64)) & mask;
        if (op.kind == OP_REG) {
            write_reg(cpu, op.reg, value, width == 64 ? 64 : 32);
            return 1;
        }
        return write_operand(cpu, &op, width, cpu->rip, value) ? 1 : 0;
    }
    read_vec(cpu, first < 0 ? reg : first, 128, words);
    if (opcode == 0x21) {
        if (op.kind == OP_REG) {
            unsigned source = immediate >> 6;
            value = (cpu->xmm[op.reg][source / 2] >> (32 * (source % 2))) & mask;
        } else if (!read_operand(cpu, &op, 32, cpu->rip, &value)) return 0;
        shift = 32 * ((immediate >> 4) & 3);
    } else {
        if (!read_operand(cpu, &op, width, cpu->rip, &value)) return 0;
        shift = width * (immediate & (128 / width - 1));
    }
    word = shift / 64;
    shift %= 64;
    words[word] = (words[word] & ~(mask << shift)) | ((value & mask) << shift);
    if (opcode == 0x21) {
        for (unsigned lane = 0; lane < 4; lane++)
            if (immediate & (1u << lane))
                words[lane / 2] &= ~(UINT64_C(0xffffffff) << (32 * (lane % 2)));
    }
    if (first < 0) {
        cpu->xmm[reg][0] = words[0];
        cpu->xmm[reg][1] = words[1];
    } else write_vec(cpu, reg, 128, words);
    return 1;
}

/* Byte shuffle, absolute value and the packing forms, all inside one 128-bit
 * lane so the 256-bit versions reuse the 128-bit rules. */
static void pshufb_lane(uint64_t source_low, uint64_t source_high,
                        uint64_t mask_low, uint64_t mask_high,
                        uint64_t *out_low, uint64_t *out_high) {
    uint64_t source[2];
    uint64_t mask[2];
    uint64_t result[2] = {0, 0};
    unsigned lane;
    source[0] = source_low;
    source[1] = source_high;
    mask[0] = mask_low;
    mask[1] = mask_high;
    for (lane = 0; lane < 16; lane++) {
        unsigned index = (unsigned)((mask[lane / 8] >> (8 * (lane % 8))) & 0xFF);
        unsigned value;
        if (index & 0x80) continue;
        index &= 0x0F;
        value = (unsigned)((source[index / 8] >> (8 * (index % 8))) & 0xFF);
        result[lane / 8] |= (uint64_t)value << (8 * (lane % 8));
    }
    *out_low = result[0];
    *out_high = result[1];
}

/* All twelve VEX packed shuffle forms, independent 128-bit groups.
 * The W field is ignored; the three unary forms reserve encoded vvvv.
 * Validate the complete unaligned source before any retirement. */
static int run_vex_shuffle(xpider_cpu *cpu, const struct vex_prefix *vex,
                           unsigned opcode) {
    struct operand op;
    uint64_t immediate = 0, result[4] = {0, 0, 0, 0}, source[4], left[4];
    unsigned kind, index;
    int reg;
    if (vex->map == 1 && opcode == 0x70 && vex->pp >= 1)
        kind = vex->pp - 1;
    else if (vex->map == 1 && opcode == 0xC6 && vex->pp <= 1)
        kind = 3 + vex->pp;
    else if (vex->map == 2 && opcode == 0x00 && vex->pp == 1)
        kind = 5;
    else return -2;
    if (kind < 3 && vex->vvvv != 0) return -1;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    if (kind != 5 && !fetch_n(cpu, 1, &immediate)) return 0;
    if (op.kind != OP_REG) {
        uint64_t address = address_of(cpu, &op, cpu->rip);
        if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
    }
    if (!read_vec_operand(cpu, &op, vex->bits, 0, cpu->rip, source)) return 0;
    if (kind >= 3) read_vec(cpu, (int)vex->vvvv, vex->bits, left);
    for (index = 0; index < vex->bits / 64; index += 2) {
        if (kind < 3)
            shuffle_lane(source[index], source[index + 1], kind,
                         (unsigned)immediate, &result[index], &result[index + 1]);
        else if (kind == 5)
            pshufb_lane(left[index], left[index + 1], source[index], source[index + 1],
                        &result[index], &result[index + 1]);
        else
            shuffle_fp_lane(&left[index], &source[index], kind == 3 ? 32 : 64,
                            (unsigned)immediate >> (kind == 4 ? index : 0), &result[index]);
    }
    write_vec(cpu, reg, vex->bits, result);
    return 1;
}

static uint64_t abs_lanes(uint64_t value, unsigned lane_bits) {
    uint64_t mask = width_mask(lane_bits);
    uint64_t sign = (uint64_t)1 << (lane_bits - 1);
    uint64_t result = 0;
    unsigned lane;
    for (lane = 0; lane < 64 / lane_bits; lane++) {
        uint64_t part = (value >> (lane * lane_bits)) & mask;
        if (part & sign) part = (uint64_t)0 - part;
        result |= (part & mask) << (lane * lane_bits);
    }
    return result;
}

/* Legacy and VEX packs narrow signed inputs, with signed or unsigned
 * saturation of the result. Low half comes from first, high from second. */
static void pack_lane(const uint64_t *first, const uint64_t *second,
                      unsigned source_bits, int is_signed, uint64_t *out) {
    unsigned target_bits = source_bits / 2;
    unsigned lanes = 128 / source_bits;
    uint64_t source_mask = width_mask(source_bits);
    uint64_t target_mask = width_mask(target_bits);
    uint64_t sign = (uint64_t)1 << (source_bits - 1);
    int64_t low, high;
    unsigned index;
    out[0] = 0;
    out[1] = 0;
    if (is_signed) {
        low = -((int64_t)1 << (target_bits - 1));
        high = ((int64_t)1 << (target_bits - 1)) - 1;
    } else {
        low = 0;
        high = (int64_t)target_mask;
    }
    for (index = 0; index < lanes * 2; index++) {
        const uint64_t *group = index < lanes ? first : second;
        unsigned local = index < lanes ? index : index - lanes;
        uint64_t part = (group[local / (64 / source_bits)]
                         >> (source_bits * (local % (64 / source_bits))))
                        & source_mask;
        /* Even PACKUSWB/PACKUSDW take signed inputs. Only the target
         * bounds change; negative words/dwords must become zero. */
        int64_t value = (int64_t)part - ((part & sign) ?
                        (int64_t)(UINT64_C(1) << source_bits) : 0);
        unsigned shift;
        if (value < low) value = low;
        if (value > high) value = high;
        shift = index * target_bits;
        out[shift / 64] |= ((uint64_t)value & target_mask) << (shift % 64);
    }
}

/* ---- packed floating-point conversions and rounding ------------------ */

/* The interpreter's rule: NaN or out-of-range yields the integer indefinite,
 * and the rounding variant rounds to nearest with ties to even. */
static uint64_t fp_to_int_round(uint64_t bits, unsigned fp_width,
                                unsigned dest_width, int truncate) {
    uint64_t indefinite = (uint64_t)1 << (dest_width - 1);
    double value, rounded;
    if (fp_is_nan(bits, fp_width)) return indefinite;
    value = fp_from_bits(bits, fp_width);
    if (value != value) return indefinite;
    if (value > 1e300 || value < -1e300) return indefinite;
    rounded = truncate ? trunc(value) : nearbyint(value);
    if (rounded < -9223372036854775808.0 || rounded >= 9223372036854775808.0)
        return indefinite;
    if (dest_width == 32) {
        if (rounded < -2147483648.0 || rounded > 2147483647.0) return indefinite;
        return (uint64_t)(uint32_t)(int32_t)rounded;
    }
    return (uint64_t)(int64_t)rounded;
}

static uint64_t round_fp_bits(uint64_t bits, unsigned width, unsigned mode) {
    unsigned fraction_bits = width == 32 ? 23u : 52u;
    unsigned bias = width == 32 ? 127u : 1023u;
    uint64_t sign = bits & (UINT64_C(1) << (width - 1));
    uint64_t magnitude = bits ^ sign;
    uint64_t fraction_mask = (UINT64_C(1) << fraction_bits) - 1;
    unsigned exponent = (unsigned)(magnitude >> fraction_bits);
    int power = (int)exponent - (int)bias;
    uint64_t remainder, unit, retained;
    int increment;
    if (fp_is_nan(bits, width)) return fp_quiet(bits, width);
    if (!magnitude || power >= (int)fraction_bits) return bits;
    if (power < 0) {
        increment = (mode == 1 && sign) || (mode == 2 && !sign) ||
                    (!mode && power == -1 && (magnitude & fraction_mask));
        return sign | (increment ? (uint64_t)bias << fraction_bits : 0);
    }
    unit = UINT64_C(1) << (fraction_bits - (unsigned)power);
    remainder = magnitude & (unit - 1);
    retained = magnitude - remainder;
    /* At power zero the integer low bit is the implicit leading one.
     * Otherwise it lives in the explicit significand fraction. */
    increment = remainder && ((mode == 1 && sign) || (mode == 2 && !sign) ||
                (!mode && (remainder > unit / 2 || (remainder == unit / 2 &&
                         (!power || (retained & unit))))));
    return sign | (retained + (increment ? unit : 0));
}

static int run_round_vector(xpider_cpu *cpu, unsigned rex, unsigned bits, int first,
                            unsigned opcode) {
    struct operand op;
    uint64_t source[4] = {0, 0, 0, 0}, result[4] = {0, 0, 0, 0};
    unsigned width = (opcode == 0x08 || opcode == 0x0A) ? 32u : 64u;
    int scalar = opcode >= 0x0A, reg;
    uint8_t immediate;
    unsigned mode;
    uint64_t mask = width_mask(width);
    if (!decode_modrm(cpu, rex, &reg, &op) || !fetch8(cpu, &immediate)) return 0;
    mode = immediate & 4u ? 0u : (unsigned)(immediate & 3u);
    if (scalar) {
        if (!read_vec_scalar(cpu, &op, width, cpu->rip, &source[0])) return 0;
        read_vec(cpu, first < 0 ? reg : first, 128, result);
        result[0] = (result[0] & ~mask) | round_fp_bits(source[0], width, mode);
    } else {
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, cpu->rip);
            if (find_segment(cpu, address, bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, bits, 0, cpu->rip, source)) return 0;
        for (unsigned lane = 0; lane < bits / width; lane++) {
            unsigned word = lane * width / 64, shift = lane * width % 64;
            result[word] |= round_fp_bits((source[word] >> shift) & mask, width, mode) << shift;
        }
    }
    if (first < 0) {
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
    } else write_vec(cpu, reg, bits, result);
    return 1;
}

/* ---- generic integer lane operations ---------------------------------- */

#define LANE_MUL_LO 1
#define LANE_MUL_HI_S 2
#define LANE_MUL_HI_U 3
#define LANE_MULHRSW 4
#define LANE_MIN_S 5
#define LANE_MAX_S 6
#define LANE_MIN_U 7
#define LANE_MAX_U 8
#define LANE_ADD_SAT_S 9
#define LANE_ADD_SAT_U 10
#define LANE_SUB_SAT_S 11
#define LANE_SUB_SAT_U 12
#define LANE_AVG_U 13
#define LANE_SIGN 14
#define LANE_EQ 15
#define LANE_GT_S 16
#define LANE_MULUDQ 17
#define LANE_MADDWD 18
#define LANE_MULDQ 19

static uint64_t lane_op(uint64_t a, uint64_t b, unsigned bits, int operation) {
    uint64_t mask = width_mask(bits);
    uint64_t sign = (uint64_t)1 << (bits - 1);
    int64_t sa, sb, limit_low, limit_high, value;
    /* Full-width comparisons do not need signed conversion or saturation
     * limits. Flipping the sign bit maps signed order to unsigned order,
     * including INT64_MIN, and avoids shifting a signed 1 into bit 63. */
    if (operation == LANE_EQ) return a == b ? mask : 0;
    if (operation == LANE_GT_S) return (a ^ sign) > (b ^ sign) ? mask : 0;
    if (operation == LANE_MULDQ) {
        int64_t da = (int64_t)(a & UINT64_C(0x7fffffff)) -
                     (int64_t)(a & UINT64_C(0x80000000));
        int64_t db = (int64_t)(b & UINT64_C(0x7fffffff)) -
                     (int64_t)(b & UINT64_C(0x80000000));
        return (uint64_t)(da * db);
    }
    /* The remaining lane operations use at most 32-bit inputs. */
    sa = (int64_t)(a & (sign - 1)) - (int64_t)(a & sign);
    sb = (int64_t)(b & (sign - 1)) - (int64_t)(b & sign);
    limit_low = -((int64_t)1 << (bits - 1));
    limit_high = ((int64_t)1 << (bits - 1)) - 1;
    switch (operation) {
    case LANE_MUL_LO: return (a * b) & mask;
    case LANE_MUL_HI_S:
        /* Extract the high product bits without a signed right shift. */
        return ((uint64_t)(sa * sb) >> bits) & mask;
    case LANE_MUL_HI_U:
        return (uint64_t)((a * b) >> bits) & mask;
    case LANE_MULHRSW:
        /* Round a signed word product toward +infinity at the midpoint,
         * then retain the low word. In particular -32768 * -32768
         * produces 0x8000, not signed saturation to 0x7fff. Use explicit
         * floor division to avoid implementation-defined signed shifts. */
        value = signed_word(a) * signed_word(b) + 16384;
        value = value < 0 ? -((-value + 32767) / 32768) : value / 32768;
        return (uint64_t)value & mask;
    case LANE_MIN_S: return sa < sb ? a : b;
    case LANE_MAX_S: return sa > sb ? a : b;
    case LANE_MIN_U: return a < b ? a : b;
    case LANE_MAX_U: return a > b ? a : b;
    case LANE_ADD_SAT_S:
        value = sa + sb;
        if (value < limit_low) value = limit_low;
        if (value > limit_high) value = limit_high;
        return (uint64_t)value & mask;
    case LANE_ADD_SAT_U:
        value = (int64_t)(a + b);
        if (value > (int64_t)mask) value = (int64_t)mask;
        return (uint64_t)value & mask;
    case LANE_SUB_SAT_S:
        value = sa - sb;
        if (value < limit_low) value = limit_low;
        if (value > limit_high) value = limit_high;
        return (uint64_t)value & mask;
    case LANE_SUB_SAT_U:
        return (a > b ? a - b : 0) & mask;
    case LANE_AVG_U: return ((a + b + 1) >> 1) & mask;
    case LANE_SIGN:
        if (sb == 0) return 0;
        return (sb < 0 ? ((uint64_t)0 - a) : a) & mask;
    case LANE_MULUDQ:
        return ((a & 0xFFFFFFFFu) * (b & 0xFFFFFFFFu)) & ((uint64_t)0 - 1);
    case LANE_MADDWD:
        return madd_words_pair(a, b);
    default: return a;
    }
}

/* Apply a lane operation across a 128- or 256-bit value. */
static void lane_combine(const uint64_t *left, const uint64_t *source,
                         unsigned words, unsigned bits, int operation,
                         uint64_t *result) {
    unsigned index, lane;
    uint64_t mask = width_mask(bits);
    for (index = 0; index < words; index++) {
        result[index] = 0;
        for (lane = 0; lane < 64 / bits; lane++) {
            uint64_t a = (left[index] >> (lane * bits)) & mask;
            uint64_t b = (source[index] >> (lane * bits)) & mask;
            result[index] |= (lane_op(a, b, bits, operation) & mask)
                             << (lane * bits);
        }
    }
}

/* The legacy forms reuse the VEX saturation rules; a separate result
 * also handles source and destination aliases without changing upper YMM. */
static void xmm_apply_saturate(xpider_cpu *cpu, unsigned reg, unsigned kind,
                               const uint64_t *source) {
    static const int operations[] = {
        LANE_ADD_SAT_S, LANE_ADD_SAT_U, LANE_SUB_SAT_S, LANE_SUB_SAT_U
    };
    uint64_t result[2];
    lane_combine(cpu->xmm[reg], source, 2, (kind & 1u) ? 16u : 8u,
                 operations[kind >> 1], result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

/* Share the same lane calculation with direct VEX execution. */
static void xmm_apply_sign_round(xpider_cpu *cpu, unsigned reg, unsigned kind,
                                 const uint64_t *source) {
    uint64_t result[2];
    unsigned bits = kind == XPIDER_VEC_MULHRSW ? 16u : 8u << (kind - XPIDER_VEC_SIGN8);
    int operation = kind == XPIDER_VEC_MULHRSW ? LANE_MULHRSW : LANE_SIGN;
    lane_combine(cpu->xmm[reg], source, 2, bits, operation, result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

/* SSE4 map38 arithmetic: the same lane operations as the VEX forms, but
 * the legacy destination supplies the left operand and preserves YMM high. */
static void xmm_apply_sse41(xpider_cpu *cpu, unsigned reg, unsigned kind,
                            const uint64_t *source) {
    static const unsigned bits[] = {8, 32, 16, 32, 8, 32, 16, 32, 32, 64, 64, 64};
    static const int operations[] = {
        LANE_MIN_S, LANE_MIN_S, LANE_MIN_U, LANE_MIN_U,
        LANE_MAX_S, LANE_MAX_S, LANE_MAX_U, LANE_MAX_U, LANE_MUL_LO,
        LANE_MULDQ, LANE_EQ, LANE_GT_S
    };
    uint64_t result[2];
    if (kind == XPIDER_VEC_PACKUSDW - XPIDER_VEC_SSE41_FIRST)
        pack_lane(cpu->xmm[reg], source, 32, 0, result);
    else
        lane_combine(cpu->xmm[reg], source, 2, bits[kind], operations[kind], result);
    cpu->xmm[reg][0] = result[0];
    cpu->xmm[reg][1] = result[1];
}

/* ---- VEX structural forms: unpacks, blends, permutes, inserts -------- */

static void unpack_lane(const uint64_t *target, const uint64_t *source,
                        unsigned bits, int high, uint64_t *out) {
    unsigned lanes = 128 / bits;
    unsigned half = lanes / 2;
    unsigned per_word = 64 / bits;
    uint64_t mask = width_mask(bits);
    unsigned lane;
    out[0] = 0;
    out[1] = 0;
    for (lane = 0; lane < lanes; lane++) {
        unsigned index = high ? (half + lane / 2) : (lane / 2);
        const uint64_t *group = lane % 2 == 0 ? target : source;
        uint64_t element = (group[index / per_word]
                            >> (bits * (index % per_word))) & mask;
        unsigned position = bits * lane;
        out[position / 64] |= element << (position % 64);
    }
}

static void horizontal_int_lane(const uint64_t *target, const uint64_t *source,
                                unsigned kind, uint64_t *out) {
    unsigned mode = kind - XPIDER_VEC_HORIZONTAL_FIRST;
    unsigned bits = (mode % 3 == 1) ? 32 : 16;
    int subtract = mode >= 3, saturate = mode % 3 == 2;
    unsigned lanes = 128 / bits;
    unsigned half = lanes / 2;
    unsigned per_word = 64 / bits;
    uint64_t mask = width_mask(bits);
    unsigned group, lane;
    out[0] = 0;
    out[1] = 0;
    for (group = 0; group < 2; group++) {
        const uint64_t *values = group == 0 ? target : source;
        for (lane = 0; lane < half; lane++) {
            unsigned first = 2 * lane;
            uint64_t a = (values[first / per_word]
                          >> (bits * (first % per_word))) & mask;
            uint64_t b = (values[(first + 1) / per_word]
                          >> (bits * ((first + 1) % per_word))) & mask;
            unsigned position = bits * (group * half + lane);
            uint64_t value = subtract ? a - b : a + b;
            if (saturate) {
                int64_t result = subtract ? signed_word(a) - signed_word(b)
                                          : signed_word(a) + signed_word(b);
                if (result > 32767) result = 32767;
                if (result < -32768) result = -32768;
                value = (uint64_t)result;
            }
            out[position / 64] |= (value & mask) << (position % 64);
        }
    }
}

/* ---- VEX blends, lane inserts, permutes and align -------------------- */

/* Value-level predicates: signaling vs quiet exceptions are not modeled. */
static int fp_predicate(unsigned predicate, uint64_t left_bits,
                        uint64_t right_bits, unsigned width) {
    static const unsigned masks[16] = {2, 1, 3, 8, 13, 14, 12, 7,
                                       10, 9, 11, 0, 5, 6, 4, 15};
    unsigned relation;
    if (fp_is_nan(left_bits, width) || fp_is_nan(right_bits, width)) relation = 8;
    else {
        double left = fp_from_bits(left_bits, width);
        double right = fp_from_bits(right_bits, width);
        relation = left < right ? 1 : left == right ? 2 : 4;
    }
    return (masks[predicate & 15] & relation) != 0;
}

static int run_fp_mask_compare(xpider_cpu *cpu, unsigned rex, unsigned bits,
                               int first, unsigned width, int scalar) {
    struct operand op;
    uint64_t left[4], source[4] = {0, 0, 0, 0}, result[4] = {0, 0, 0, 0};
    uint64_t mask = width_mask(width);
    uint8_t immediate;
    int reg;
    unsigned predicate;
    if (!decode_modrm(cpu, rex, &reg, &op) || !fetch8(cpu, &immediate)) return 0;
    predicate = immediate & (first < 0 ? 7u : 31u);
    read_vec(cpu, first < 0 ? reg : first, bits, left);
    if (scalar) {
        if (!read_vec_scalar(cpu, &op, width, cpu->rip, &source[0])) return 0;
        result[0] = left[0] & ~mask;
        result[1] = left[1];
    } else {
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, cpu->rip);
            if (find_segment(cpu, address, bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, bits, 0, cpu->rip, source)) return 0;
    }
    for (unsigned lane = 0; lane < (scalar ? 1u : bits / width); lane++) {
        unsigned word = lane * width / 64, shift = lane * width % 64;
        if (fp_predicate(predicate, (left[word] >> shift) & mask,
                         (source[word] >> shift) & mask, width))
            result[word] |= mask << shift;
    }
    if (first < 0) {
        cpu->xmm[reg][0] = result[0];
        cpu->xmm[reg][1] = result[1];
    } else write_vec(cpu, reg, bits, result);
    return 1;
}

/* ---- FMA and masked loads -------------------------------------------- */

static uint64_t fma_lane(int kind, uint64_t a_bits, uint64_t b_bits,
                         uint64_t c_bits, unsigned width) {
    double a = fp_from_bits(a_bits, width);
    double b = fp_from_bits(b_bits, width);
    double c = fp_from_bits(c_bits, width);
    double value;
    if (kind == 1) value = fma(a, b, -c);
    else if (kind == 2) value = fma(-a, b, c);
    else if (kind == 3) value = fma(-a, b, -c);
    else value = fma(a, b, c);
    return fp_to_bits(value, width);
}

/* ---- VSIB gather ------------------------------------------------------ */

/* VPGATHERDD/DQ/QD/QQ read their indices from a vector register, so the SIB
 * index field names a vector register instead of a general-purpose one. */
static int run_vex_gather(xpider_cpu *cpu, struct vex_prefix *vex,
                          unsigned opcode) {
    uint8_t modrm, sib;
    uint64_t base = 0, displacement = 0, index_value[4];
    uint64_t mask_vector[4], destination[4];
    unsigned scale, index_reg, lanes, data_bits, index_bits;
    unsigned lane, word, shift;
    uint64_t lane_mask, high_bit;
    int reg;
    int64_t offset;
    if (vex->map != 2 || vex->pp != 1 || opcode < 0x90 || opcode > 0x93)
        return -2;
    data_bits = (vex->rex & 8) ? 64 : 32;
    index_bits = (opcode == 0x91 || opcode == 0x93) ? 64 : 32;
    lanes = vex->bits / data_bits;
    if (!fetch8(cpu, &modrm)) return 0;
    reg = (int)(((modrm >> 3) & 7) | ((vex->rex & 4) ? 8 : 0));
    if ((modrm >> 6) == 3 || (modrm & 7) != 4) return -1;
    if (!fetch8(cpu, &sib)) return 0;
    scale = (unsigned)1 << (sib >> 6);
    index_reg = (unsigned)(((sib >> 3) & 7) | ((vex->rex & 2) ? 8 : 0));
    if (!((modrm >> 6) == 0 && (sib & 7) == 5))
        base = cpu->regs[(sib & 7) | ((vex->rex & 1) ? 8 : 0)];
    if ((modrm >> 6) == 0) {
        if ((sib & 7) == 5) {
            if (!fetch_signed(cpu, 4, &offset)) return 0;
            displacement = (uint64_t)offset;
        }
    } else if ((modrm >> 6) == 1) {
        if (!fetch_signed(cpu, 1, &offset)) return 0;
        displacement = (uint64_t)offset;
    } else {
        if (!fetch_signed(cpu, 4, &offset)) return 0;
        displacement = (uint64_t)offset;
    }
    read_vec(cpu, (int)index_reg, lanes * index_bits > 128 ? 256 : 128,
             index_value);
    read_vec(cpu, (int)vex->vvvv, vex->bits, mask_vector);
    read_vec(cpu, reg, vex->bits, destination);
    lane_mask = width_mask(data_bits);
    high_bit = (uint64_t)1 << (data_bits - 1);
    for (lane = 0; lane < lanes; lane++) {
        uint64_t element;
        uint64_t address;
        uint64_t value;
        word = lane / (64 / data_bits);
        shift = data_bits * (lane % (64 / data_bits));
        if (!(mask_vector[word] & (high_bit << shift))) continue;
        {
            unsigned index_word = (unsigned)(lane * index_bits / 64);
            unsigned index_shift = (unsigned)((lane * index_bits) % 64);
            uint64_t index_mask = width_mask(index_bits);
            element = (index_value[index_word] >> index_shift) & index_mask;
            if (element & ((uint64_t)1 << (index_bits - 1)))
                element |= ~index_mask;          /* sign-extend the index */
        }
        address = base + element * (uint64_t)scale + displacement;
        if (!load_n(cpu, address, data_bits / 8, &value)) return 0;
        destination[word] = (destination[word] & ~(lane_mask << shift))
                            | ((value & lane_mask) << shift);
        mask_vector[word] &= ~(lane_mask << shift);
    }
    write_vec(cpu, reg, vex->bits, destination);
    /* The mask is destroyed as lanes load. If it aliases the destination the
     * second write would erase the gathered values, and the masked-off lanes
     * already hold the cleared mask, so only the destination is written. */
    if ((int)vex->vvvv != reg)
        write_vec(cpu, (int)vex->vvvv, vex->bits, mask_vector);
    return 1;
}

static int run_vex_fma(xpider_cpu *cpu, struct vex_prefix *vex,
                       unsigned opcode) {
    struct operand op;
    uint64_t next_rip;
    uint64_t destination[4], source[4], third[4], result[4];
    unsigned index, lane, lane_bits, order, offset, kind;
    int reg;
    if (vex->map != 2 || vex->pp != 1) return -2;
    if (!((opcode >= 0x98 && opcode <= 0x9F) || (opcode >= 0xA8 && opcode <= 0xAF)
          || (opcode >= 0xB8 && opcode <= 0xBF)))
        return -2;
    offset = opcode - 0x96;
    order = offset / 0x10;
    kind = (offset - 2) >> 1;
    if ((offset - 2) & 1) return -1;              /* scalar forms: interpreter */
    lane_bits = (vex->rex & 8) ? 64 : 32;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source)) return 0;
    read_vec(cpu, reg, vex->bits, destination);
    read_vec(cpu, (int)vex->vvvv, vex->bits, third);
    for (index = 0; index < 4; index++) result[index] = 0;
    for (lane = 0; lane < vex->bits / lane_bits; lane++) {
        unsigned word = (unsigned)(lane / (64 / lane_bits));
        unsigned shift = lane_bits * (lane % (64 / lane_bits));
        uint64_t mask = width_mask(lane_bits);
        uint64_t d = (destination[word] >> shift) & mask;
        uint64_t s = (source[word] >> shift) & mask;
        uint64_t t = (third[word] >> shift) & mask;
        uint64_t value;
        if (order == 0) value = fma_lane((int)kind, d, s, t, lane_bits);
        else if (order == 1) value = fma_lane((int)kind, t, d, s, lane_bits);
        else value = fma_lane((int)kind, t, s, d, lane_bits);
        result[word] |= (value & mask) << shift;
    }
    write_vec(cpu, reg, vex->bits, result);
    return 1;
}

/* AVX/AVX2 masked moves: only selected element spans participate.
 * Preflight all stores under the emulator's deterministic fault policy. */
static int run_vex_masked_move(xpider_cpu *cpu, struct vex_prefix *vex,
                               unsigned opcode) {
    struct operand op;
    uint64_t address, mask[4], source[4], result[4] = {0, 0, 0, 0};
    unsigned lane_bits, size, lanes, active = 0;
    int reg, integer, store;
    if (vex->map != 2 || vex->pp != 1) return -2;
    integer = opcode == 0x8C || opcode == 0x8E;
    if (!integer && (opcode < 0x2C || opcode > 0x2F)) return -2;
    if (!integer && (vex->rex & 8)) return -1;
    lane_bits = (integer ? (vex->rex & 8) : (opcode & 1)) ? 64u : 32u;
    store = opcode == 0x8E || opcode == 0x2E || opcode == 0x2F;
    size = lane_bits / 8;
    lanes = vex->bits / lane_bits;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    if (op.kind == OP_REG) return -1;
    address = address_of(cpu, &op, cpu->rip);
    read_vec(cpu, (int)vex->vvvv, vex->bits, mask);
    read_vec(cpu, reg, vex->bits, source);
    for (unsigned lane = 0; lane < lanes; lane++) {
        unsigned offset = lane * size;
        unsigned word = lane * lane_bits / 64;
        unsigned shift = lane * lane_bits % 64;
        uint64_t value;
        if (!(mask[word] & (UINT64_C(1) << (shift + lane_bits - 1)))) continue;
        if (address > UINT64_MAX - offset) {
            raise_fault(cpu, store ? XPIDER_FAULT_WRITE : XPIDER_FAULT_READ, address);
            return 0;
        }
        active |= 1u << lane;
        if (store) {
            if (find_segment(cpu, address + offset, size, XPIDER_PERM_WRITE) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_WRITE, address + offset);
                return 0;
            }
        } else {
            if (!load_n(cpu, address + offset, size, &value)) return 0;
            result[word] |= value << shift;
        }
    }
    if (!store) {
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    for (unsigned lane = 0; lane < lanes; lane++) {
        if (active & (1u << lane)) {
            unsigned word = lane * lane_bits / 64;
            unsigned shift = lane * lane_bits % 64;
            if (!store_n(cpu, address + lane * size, size, source[word] >> shift)) return 0;
        }
    }
    return 1;
}

static int run_vex_fp_ops4(xpider_cpu *cpu, struct vex_prefix *vex,
                           unsigned opcode) {
    struct operand op;
    uint64_t next_rip;
    uint64_t source[4], result[4];
    unsigned index, lane;
    int reg;
    if (vex->map == 3 && vex->pp == 1 && (opcode == 0x40 || opcode == 0x41)) {
        if (opcode == 0x41 && vex->bits != 128) return -1;
        return run_dot(cpu, vex->rex, vex->bits, (int)vex->vvvv,
                       opcode == 0x40 ? 32 : 64);
    }
    if (vex->map == 1 && vex->pp == 0 && opcode == 0x53) {
        /* VRCPPS: exact 1/x, documented as not the hardware approximation. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (lane = 0; lane < vex->bits / 32; lane++) {
            uint64_t part = (source[lane / 2] >> (32 * (lane % 2)))
                            & 0xFFFFFFFFu;
            uint64_t value;
            if (fp_is_nan(part, 32)) {
                value = fp_quiet(part, 32);
            } else {
                value = fp_operation(0x5E, fp_to_bits(1.0, 32), part, 32);
            }
            result[lane / 2] |= (value & 0xFFFFFFFFu) << (32 * (lane % 2));
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}

static int run_vex_fp_ops3(xpider_cpu *cpu, struct vex_prefix *vex,
                           unsigned opcode) {
    struct operand op;
    uint64_t next_rip, immediate = 0;
    uint64_t left[4], source[4], result[4];
    unsigned index, lane, lane_bits;
    int reg;
    if (vex->map == 1 && (opcode == 0xD0 || opcode == 0x7C || opcode == 0x7D)
            && (vex->pp == 1 || vex->pp == 3)) {
        /* All six HADD/HSUB/ADDSUB PS/PD forms operate in 128-bit halves.
         * Preflight the complete memory source before reading any words. */
        lane_bits = vex->pp == 3 ? 32 : 64;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source)) return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        fp_horizontal(opcode, vex->bits, lane_bits, left, source, result);
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    if (vex->map == 1 && opcode == 0x52 && vex->pp == 0) {
        /* VRSQRTPS: the runtime computes 1/sqrt(x) exactly and documents that
         * the hardware approximation is not bit-identical. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (lane = 0; lane < vex->bits / 32; lane++) {
            uint64_t part = (source[lane / 2] >> (32 * (lane % 2)))
                            & 0xFFFFFFFFu;
            uint64_t value;
            if (fp_is_nan(part, 32)) {
                value = fp_quiet(part, 32);
            } else {
                uint64_t one = fp_to_bits(1.0, 32);
                uint64_t root = fp_operation(0x51, one, part, 32);
                value = fp_operation(0x5E, one, root, 32);
            }
            result[lane / 2] |= (value & 0xFFFFFFFFu) << (32 * (lane % 2));
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    (void)immediate;
    return -2;
}

static int run_vex_fp_ops2(xpider_cpu *cpu, struct vex_prefix *vex,
                           unsigned opcode) {
    if (vex->map == 3 && vex->pp == 1 && opcode >= 0x08 && opcode <= 0x0B) {
        int scalar = opcode >= 0x0A;
        if ((scalar && vex->bits != 128) || (!scalar && vex->vvvv != 0)) return -1;
        return run_round_vector(cpu, vex->rex, vex->bits, (int)vex->vvvv, opcode);
    }
    if (vex->map == 1 && opcode == 0xC2) {
        int scalar = vex->pp >= 2;
        if (scalar && vex->bits != 128) return -1;
        return run_fp_mask_compare(cpu, vex->rex, vex->bits, (int)vex->vvvv,
                                   vex->pp & 1 ? 64 : 32, scalar);
    }
    return -2;
}

static int run_vex_fp_ops(xpider_cpu *cpu, struct vex_prefix *vex,
                          unsigned opcode) {
    struct operand op;
    uint64_t next_rip, immediate = 0;
    uint64_t left[4], source[4], result[4];
    unsigned index, lane_bits;
    int reg;
    if (vex->map == 1 && opcode == 0x5B && vex->pp <= 2) {
        /* VCVTDQ2PS, VCVTPS2DQ and VCVTTPS2DQ. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (index = 0; index < vex->bits / 32; index++) {
            uint64_t part = (source[index / 2] >> (32 * (index % 2)))
                            & 0xFFFFFFFFu;
            uint64_t value;
            if (vex->pp == 0) {
                int32_t signed_part = (int32_t)(uint32_t)part;
                float single = (float)signed_part;
                uint32_t raw;
                memcpy(&raw, &single, sizeof raw);
                value = raw;
            } else {
                value = fp_to_int_round(part, 32, 32, vex->pp == 2);
            }
            result[index / 2] |= (value & 0xFFFFFFFFu) << (32 * (index % 2));
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    if (vex->map == 1 && opcode == 0x5A && vex->pp <= 1) {
        /* VCVTPS2PD widens, VCVTPD2PS narrows; the narrow result is 128-bit. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (vex->pp == 0) {
            unsigned target_bits = vex->bits;
            if (!read_vec_operand(cpu, &op, target_bits / 2, 0, next_rip,
                                  source)) return 0;
            for (index = 0; index < 4; index++) result[index] = 0;
            for (index = 0; index < target_bits / 64; index++) {
                uint64_t part = (source[index / 2] >> (32 * (index % 2)))
                                & 0xFFFFFFFFu;
                result[index] = fp_precision_bits(part, 32, 64);
            }
            write_vec(cpu, reg, target_bits, result);
            return 1;
        }
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (index = 0; index < vex->bits / 64; index++) {
            uint64_t part = source[index];
            uint64_t value = fp_precision_bits(part, 64, 32);
            result[index / 2] |= (value & 0xFFFFFFFFu) << (32 * (index % 2));
        }
        write_vec(cpu, reg, vex->bits / 2, result);
        return 1;
    }
    if (vex->map == 1 && (vex->pp == 1 || vex->pp == 3) && opcode == 0xE6) {
        /* VCVTTPD2DQ (66) and VCVTPD2DQ (F2). */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (index = 0; index < vex->bits / 64; index++) {
            uint64_t value = fp_to_int_round(source[index], 64, 32,
                                             vex->pp == 1);
            result[index / 2] |= (value & 0xFFFFFFFFu) << (32 * (index % 2));
        }
        write_vec(cpu, reg, vex->bits / 2, result);
        return 1;
    }
    (void)lane_bits;
    (void)immediate;
    (void)left;
    return -2;
}
static int run_vex_lane_transfer2(xpider_cpu *cpu, struct vex_prefix *vex,
                                  unsigned opcode) {
    struct operand op;
    uint64_t next_rip, immediate = 0;
    uint64_t left[4], source[4], result[4];
    unsigned index;
    int reg;
    if (vex->map != 3 || vex->pp != 1) return -2;
    if (opcode == 0x06 || opcode == 0x18 || opcode == 0x19 ||
            opcode == 0x38 || opcode == 0x39 || opcode == 0x46) {
        int extract = opcode == 0x19 || opcode == 0x39;
        int insert = opcode == 0x18 || opcode == 0x38;
        unsigned span = (extract || insert) ? 128u : 256u;
        if (vex->bits != 256 || (vex->rex & 8) || (extract && vex->vvvv != 0))
            return -1;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        next_rip = cpu->rip;
        /* One complete mapped operand, even for an all-zero permute.
         * Preflight the whole extraction destination before either qword. */
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, span / 8,
                             extract ? XPIDER_PERM_WRITE : XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, extract ? XPIDER_FAULT_WRITE : XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (extract) {
            read_vec(cpu, reg, 256, source);
            index = (unsigned)(immediate & 1) * 2;
            result[0] = source[index];
            result[1] = source[index + 1];
            result[2] = result[3] = 0;
            return write_vec_operand(cpu, &op, 128, 0, next_rip, result);
        }
        if (!read_vec_operand(cpu, &op, span, 0, next_rip, source)) return 0;
        read_vec(cpu, (int)vex->vvvv, 256, left);
        if (insert) {
            for (index = 0; index < 4; index++) result[index] = left[index];
            index = (unsigned)(immediate & 1) * 2;
            result[index] = source[0];
            result[index + 1] = source[1];
        } else {
            for (index = 0; index < 2; index++) {
                unsigned control = (unsigned)((immediate >> (index * 4)) & 0xF);
                const uint64_t *group = (control & 2) ? source : left;
                unsigned lane = control & 1;
                result[index * 2] = (control & 8) ? 0 : group[lane * 2];
                result[index * 2 + 1] = (control & 8) ? 0 : group[lane * 2 + 1];
            }
        }
        write_vec(cpu, reg, 256, result);
        return 1;
    }
    if (opcode == 0x0F) {
        /* VPALIGNR concatenates vvvv:r/m and shifts right by whole bytes
         * inside each 128-bit lane. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        for (index = 0; index < vex->bits / 64; index += 2)
            alignr_lane(left + index, source + index,
                        (unsigned)(immediate & 0xFFu), result + index);
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}
static int run_vex_layout2(xpider_cpu *cpu, struct vex_prefix *vex,
                           unsigned opcode) {
    struct operand op;
    uint64_t next_rip, words, immediate = 0;
    uint64_t left[4], source[4], result[4], extra[4];
    unsigned index, lane, lane_bits, byte;
    int reg;
    words = vex->bits / 64;
    if (vex->map == 3 && vex->pp == 1
            && (opcode == 0x02 || opcode == 0x0C || opcode == 0x0D
                || opcode == 0x0E)) {
        /* VB LENDPS/PD, VPBLENDD and VPBLENDW pick each lane from vvvv or
         * the r/m operand with an immediate mask. */
        lane_bits = opcode == 0x02 || opcode == 0x0C ? 32
                    : (opcode == 0x0D ? 64 : 16);
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        for (index = 0; index < words; index++) {
            result[index] = 0;
            for (lane = 0; lane < 64 / lane_bits; lane++) {
                unsigned position = (unsigned)(index * (64 / lane_bits) + lane);
                uint64_t mask = width_mask(lane_bits);
                uint64_t value;
                if ((immediate >> (position % 8)) & 1)
                    value = (source[index] >> (lane * lane_bits)) & mask;
                else
                    value = (left[index] >> (lane * lane_bits)) & mask;
                result[index] |= value << (lane * lane_bits);
            }
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    if (vex->map == 3 && vex->pp == 1 && opcode == 0x4C) {
        /* VPBLENDVB takes its byte mask from the is4 register. */
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        read_vec(cpu, (int)((immediate >> 4) & 0xF), vex->bits, extra);
        for (index = 0; index < 4; index++) result[index] = 0;
        for (byte = 0; byte < vex->bits / 8; byte++) {
            uint64_t mask = (extra[byte / 8] >> (8 * (byte % 8))) & 0xFF;
            uint64_t value;
            if (mask & 0x80)
                value = source[byte / 8] >> (8 * (byte % 8));
            else
                value = left[byte / 8] >> (8 * (byte % 8));
            result[byte / 8] |= (value & 0xFF) << (8 * (byte % 8));
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}
static int run_vex_layout(xpider_cpu *cpu, struct vex_prefix *vex,
                          unsigned opcode) {
    struct operand op;
    uint64_t next_rip, immediate = 0;
    uint64_t source[4], result[4];
    unsigned index;
    int reg, kind = packed_widen_kind(opcode);
    if (vex->map == 2 && vex->pp == 1 &&
            (opcode == 0x18 || opcode == 0x19 || opcode == 0x1A ||
             opcode == 0x78 || opcode == 0x79 || opcode == 0x58 ||
             opcode == 0x59 || opcode == 0x5A)) {
        unsigned lane_bits = opcode == 0x78 ? 8u : opcode == 0x79 ? 16u :
                             (opcode == 0x18 || opcode == 0x58) ? 32u :
                             (opcode == 0x19 || opcode == 0x59) ? 64u : 128u;
        uint64_t word = 0;
        if (vex->vvvv != 0 || (vex->rex & 8) ||
                ((opcode == 0x19 || lane_bits == 128) && vex->bits != 256)) return -1;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (lane_bits == 128) {
            uint64_t address;
            if (op.kind == OP_REG) return -1;
            address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, 16, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
            if (!load_n(cpu, address, 8, &result[0]) ||
                    !load_n(cpu, address + 8, 8, &result[1])) return 0;
            result[2] = result[0];
            result[3] = result[1];
        } else {
            if (!read_vec_scalar(cpu, &op, lane_bits, next_rip, &immediate)) return 0;
            for (index = 0; index < 64; index += lane_bits)
                word |= immediate << index;
            for (index = 0; index < 4; index++) result[index] = word;
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    if (vex->map == 2 && vex->pp == 1 && kind >= 0) {
        /* Encoded VEX.vvvv must be all ones before reading any data. */
        if (vex->vvvv != 0) return -1;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        if (!read_widen_source(cpu,
                op.kind == OP_REG ? (uint64_t)op.reg : address_of(cpu, &op, cpu->rip),
                op.kind != OP_REG, widen_source_size((unsigned)kind, vex->bits), source))
            return 0;
        packed_widen(source, (unsigned)kind, vex->bits, result);
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}
static int run_vex_more(xpider_cpu *cpu, struct vex_prefix *vex,
                        unsigned opcode) {
    struct operand op;
    uint64_t next_rip, words;
    uint64_t left[4], source[4], result[4];
    unsigned index, lane;
    int reg;
    words = vex->bits / 64;
    if (vex->map == 2 && vex->pp == 1
            && (opcode == 0x45 || opcode == 0x46 || opcode == 0x47)) {
        /* Per-lane variable shifts: the counts come from the r/m operand. */
        unsigned bits = (vex->rex & 8) ? 64 : 32;
        uint64_t mask = width_mask(bits);
        int kind = opcode == 0x45 ? 0 : (opcode == 0x46 ? 1 : 2);
        /* W=1 arithmetic qword shifts require EVEX. Reject before
         * accessing the count operand, as in the interpreter. */
        if (opcode == 0x46 && bits == 64) return -1;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        for (index = 0; index < words; index++) {
            result[index] = 0;
            for (lane = 0; lane < 64 / bits; lane++) {
                uint64_t value = (left[index] >> (lane * bits)) & mask;
                uint64_t count = (source[index] >> (lane * bits)) & mask;
                uint64_t shifted;
                uint64_t sign = (uint64_t)1 << (bits - 1);
                if (count >= bits) {
                    /* Shifting by the whole width is undefined in C. */
                    if (kind == 1 && (value & sign)) shifted = mask;
                    else shifted = 0;
                } else if (kind == 0) {
                    shifted = value >> count;
                } else if (kind == 1) {
                    int64_t signed_value = (value & sign)
                                           ? (int64_t)(value | ~mask)
                                           : (int64_t)value;
                    shifted = (uint64_t)(signed_value >> count) & mask;
                } else {
                    shifted = (value << count) & mask;
                }
                result[index] |= (shifted & mask) << (lane * bits);
            }
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}
static int run_vex_structure(xpider_cpu *cpu, struct vex_prefix *vex,
                             unsigned opcode) {
    struct operand op;
    uint64_t next_rip, words;
    uint64_t left[4], source[4], result[4];
    uint64_t lane_out[2];
    unsigned index, lane_bits = 0;
    int reg, mode = -1, packing = 0;
    words = vex->bits / 64;
    if (vex->map == 1 && vex->pp <= 1 && (opcode == 0x14 || opcode == 0x15)) {
        /* VUNPCKL/HPS and VUNPCKL/HPD interleave raw dword/qword bits. */
        lane_bits = vex->pp == 1 ? 64 : 32;
        mode = opcode == 0x15;
    } else if (vex->map == 1 && vex->pp == 1) {
        switch (opcode) {
        case 0x60: lane_bits = 8; mode = 0; break;
        case 0x61: lane_bits = 16; mode = 0; break;
        case 0x62: lane_bits = 32; mode = 0; break;
        case 0x6C: lane_bits = 64; mode = 0; break;
        case 0x68: lane_bits = 8; mode = 1; break;
        case 0x69: lane_bits = 16; mode = 1; break;
        case 0x6A: lane_bits = 32; mode = 1; break;
        case 0x6D: lane_bits = 64; mode = 1; break;
        case 0x63: lane_bits = 16; mode = 1; packing = 1; break;
        case 0x67: lane_bits = 16; mode = 0; packing = 1; break;
        case 0x6B: lane_bits = 32; mode = 1; packing = 1; break;
        default: break;
        }
    } else if (vex->map == 2 && vex->pp == 1 && opcode == 0x2B) {
        lane_bits = 32; mode = 0; packing = 1; /* VPACKUSDW */
    }
    if (mode >= 0) {
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        /* Require the full declared vector operand even when an unpack
         * selects only half of its lanes; no split mapping is accepted. */
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        for (index = 0; index < words; index += 2) {
            if (packing)
                pack_lane(&left[index], &source[index], lane_bits, mode, lane_out);
            else
                unpack_lane(&left[index], &source[index], lane_bits, mode, lane_out);
            result[index] = lane_out[0];
            result[index + 1] = lane_out[1];
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    if (vex->map == 2 && vex->pp == 1 &&
            (horizontal_kind(opcode) >= 0 || opcode == 0x04
             || (opcode >= 0x1C && opcode <= 0x1E))) {
        int absolute = opcode >= 0x1C;
        int kind = horizontal_kind(opcode);
        if (absolute && vex->vvvv != 0) return -1;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        /* All of these forms require the complete declared operand. */
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source)) return 0;
        if (absolute) {
            lane_bits = 8u << (opcode - 0x1C);
            for (index = 0; index < words; index++)
                result[index] = abs_lanes(source[index], lane_bits);
        } else {
            read_vec(cpu, (int)vex->vvvv, vex->bits, left);
            if (opcode == 0x04) {
                for (index = 0; index < words; index++)
                    result[index] = madd_unsigned_signed_bytes(left[index], source[index]);
            } else {
                /* Each 128-bit half keeps its own horizontal groups. */
                for (index = 0; index < words; index += 2) {
                    horizontal_int_lane(&left[index], &source[index],
                                        (unsigned)kind, lane_out);
                    result[index] = lane_out[0];
                    result[index + 1] = lane_out[1];
                }
            }
        }
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;
}

struct lane_form {
    unsigned map;
    unsigned opcode;
    unsigned bits;
    int operation;
};

static const struct lane_form LANE_FORMS[] = {
    {1, 0xD5, 16, LANE_MUL_LO},      /* VPMULLW */
    {1, 0xE5, 16, LANE_MUL_HI_S},    /* VPMULHW */
    {1, 0xE4, 16, LANE_MUL_HI_U},    /* VPMULHUW */
    {1, 0xF5, 16, LANE_MADDWD},      /* VPMADDWD */
    {1, 0xF4, 32, LANE_MULUDQ},      /* VPMULUDQ */
    {1, 0xEC, 8, LANE_ADD_SAT_S},    /* VPADDSB */
    {1, 0xED, 16, LANE_ADD_SAT_S},   /* VPADDSW */
    {1, 0xDC, 8, LANE_ADD_SAT_U},    /* VPADDUSB */
    {1, 0xDD, 16, LANE_ADD_SAT_U},   /* VPADDUSW */
    {1, 0xE8, 8, LANE_SUB_SAT_S},    /* VPSUBSB */
    {1, 0xE9, 16, LANE_SUB_SAT_S},   /* VPSUBSW */
    {1, 0xD8, 8, LANE_SUB_SAT_U},    /* VPSUBUSB */
    {1, 0xD9, 16, LANE_SUB_SAT_U},   /* VPSUBUSW */
    {1, 0xE0, 8, LANE_AVG_U},        /* VPAVGB */
    {1, 0xE3, 16, LANE_AVG_U},       /* VPAVGW */
    {1, 0xDA, 8, LANE_MIN_U},        /* VPMINUB */
    {1, 0xDE, 8, LANE_MAX_U},        /* VPMAXUB */
    {1, 0xEA, 16, LANE_MIN_S},       /* VPMINSW */
    {1, 0xEE, 16, LANE_MAX_S},       /* VPMAXSW */
    {2, 0x39, 32, LANE_MIN_S},       /* VPMINSD */
    {2, 0x3D, 32, LANE_MAX_S},       /* VPMAXSD */
    {2, 0x38, 8, LANE_MIN_S},        /* VPMINSB */
    {2, 0x3C, 8, LANE_MAX_S},        /* VPMAXSB */
    {2, 0x3A, 16, LANE_MIN_U},       /* VPMINUW */
    {2, 0x3E, 16, LANE_MAX_U},       /* VPMAXUW */
    {2, 0x3B, 32, LANE_MIN_U},       /* VPMINUD */
    {2, 0x3F, 32, LANE_MAX_U},       /* VPMAXUD */
    {2, 0x0A, 32, LANE_SIGN},        /* VPSIGND */
    {2, 0x08, 8, LANE_SIGN},         /* VPSIGNB */
    {2, 0x09, 16, LANE_SIGN},        /* VPSIGNW */
    {2, 0x0B, 16, LANE_MULHRSW},     /* VPMULHRSW */
    {2, 0x28, 64, LANE_MULDQ},       /* VPMULDQ: signed low dwords */
    {2, 0x29, 64, LANE_EQ},          /* VPCMPEQQ */
    {2, 0x37, 64, LANE_GT_S},        /* VPCMPGTQ */
    {2, 0x40, 32, LANE_MUL_LO},      /* VPMULLD */
};

static int run_vex_lane_form(xpider_cpu *cpu, struct vex_prefix *vex,
                             unsigned opcode, unsigned map) {
    struct operand op;
    uint64_t next_rip, words, left[4], source[4], result[4];
    unsigned index;
    int reg;
    if (vex->pp != 1) return -2;
    for (index = 0; index < sizeof(LANE_FORMS) / sizeof(LANE_FORMS[0]);
         index++) {
        const struct lane_form *form = &LANE_FORMS[index];
        unsigned lane_bits;
        if (form->map != map || form->opcode != opcode) continue;
        lane_bits = form->bits;
        if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        words = vex->bits / 64;
        /* Every form in this inventory reads the complete vector,
         * including widening products that use only some input lanes. */
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (form->operation == LANE_MULUDQ) {
            /* Only the low dword of each qword lane takes part. */
            if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
                return 0;
            read_vec(cpu, (int)vex->vvvv, vex->bits, left);
            for (index = 0; index < words; index++) {
                uint64_t a = left[index] & 0xFFFFFFFFu;
                uint64_t b = source[index] & 0xFFFFFFFFu;
                result[index] = a * b;
            }
            write_vec(cpu, reg, vex->bits, result);
            return 1;
        }
        if (form->operation == LANE_MADDWD) {
            if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
                return 0;
            read_vec(cpu, (int)vex->vvvv, vex->bits, left);
            for (index = 0; index < words; index++) {
                uint64_t half0 = lane_op(left[index], source[index], 32,
                                         LANE_MADDWD);
                uint64_t half1 = lane_op(left[index] >> 32, source[index] >> 32,
                                         32, LANE_MADDWD);
                result[index] = (half1 << 32) | half0;
            }
            write_vec(cpu, reg, vex->bits, result);
            return 1;
        }
        if (!read_vec_operand(cpu, &op, vex->bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex->vvvv, vex->bits, left);
        lane_combine(left, source, (unsigned)words, lane_bits, form->operation,
                     result);
        write_vec(cpu, reg, vex->bits, result);
        return 1;
    }
    return -2;                              /* not one of ours */
}

/* Flag-changing scalar BMI1/BMI2. A complete operand read precedes
 * all register and flag writes; undefined flags preserve the model's
 * prior value. Mask construction never shifts by the operand width. */
static int run_bmi_flags(xpider_cpu *cpu, struct vex_prefix *vex,
                         uint8_t opcode) {
    struct operand op;
    unsigned width = (vex->rex & 8) ? 64 : 32;
    uint64_t mask = width_mask(width), source, control, result;
    unsigned begin, length, extension;
    int reg, carry = 0;
    if (vex->map != 2 || vex->pp != 0 ||
        (opcode != 0xF2 && opcode != 0xF3 && opcode != 0xF5 && opcode != 0xF7))
        return -2;
    if (vex->bits != 128) return -1;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    extension = (unsigned)reg & 7;
    if (opcode == 0xF3 && (extension < 1 || extension > 3)) return -1;
    if (!read_operand(cpu, &op, width, cpu->rip, &source)) return 0;
    control = cpu->regs[vex->vvvv] & mask;
    if (opcode == 0xF2) {
        result = ~control & source;
    } else if (opcode == 0xF7) {
        begin = (unsigned)control & 0xFF;
        length = ((unsigned)control >> 8) & 0xFF;
        result = begin < width ? source >> begin : 0;
        if (length < width) result &= ((UINT64_C(1) << length) - 1);
    } else if (opcode == 0xF5) {
        begin = (unsigned)control & 0xFF;
        carry = begin >= width;
        result = carry ? source : source & ((UINT64_C(1) << begin) - 1);
    } else {
        reg = (int)vex->vvvv;
        if (extension == 1) result = source & (source - 1);
        else if (extension == 2) result = source ^ (source - 1);
        else result = source & (UINT64_C(0) - source);
        carry = extension == 3 ? source != 0 : source == 0;
    }
    result &= mask;
    write_reg(cpu, reg, result, width);
    set_flag(cpu, XPIDER_FLAG_CF, carry);
    set_flag(cpu, XPIDER_FLAG_OF, 0);
    set_flag(cpu, XPIDER_FLAG_ZF, result == 0);
    if (opcode != 0xF7)
        set_flag(cpu, XPIDER_FLAG_SF, (result & (UINT64_C(1) << (width-1))) != 0);
    return 1;
}

/* Flag-neutral VEX-encoded general-purpose BMI2. The complete scalar
 * input is read before publishing either destination, independent of host
 * BMI2 support. Invalid prefix fields are rejected before any data access. */
static int run_bmi2_neutral(xpider_cpu *cpu, struct vex_prefix *vex,
                             uint8_t opcode) {
    struct operand op;
    unsigned width = (vex->rex & 8) ? 64 : 32;
    uint64_t mask = width_mask(width), source, other, result, high, low;
    unsigned count, i, selected = 0;
    int reg;
    uint8_t immediate = 0;
    int rotate = vex->map == 3 && vex->pp == 3 && opcode == 0xF0;
    if (!rotate) {
        if (vex->map != 2 || vex->pp == 0 ||
            (opcode != 0xF5 && opcode != 0xF6 && opcode != 0xF7))
            return -2;
        if ((opcode == 0xF5 && vex->pp == 1) ||
            (opcode == 0xF6 && vex->pp != 3)) return -1;
    }
    if (vex->bits != 128 || (rotate && vex->vvvv != 0)) return -1;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    if (rotate && !fetch8(cpu, &immediate)) return 0;
    if (!read_operand(cpu, &op, width, cpu->rip, &source)) return 0;
    other = cpu->regs[vex->vvvv] & mask;
    if (rotate) {
        count = immediate & (width - 1);
        result = count ? (source >> count) | (source << (width-count)) : source;
    } else if (opcode == 0xF6) {
        widen_product(cpu->regs[2] & mask, source, &high, &low, width);
        /* Low then high implements the architectural identical-dest case. */
        write_reg(cpu, (int)vex->vvvv, low, width);
        write_reg(cpu, reg, high, width);
        return 1;
    } else if (opcode == 0xF7) {
        count = (unsigned)(other & (width-1));
        if (vex->pp == 1) result = source << count;
        else {
            result = source >> count;
            if (vex->pp == 2 && count && (source & ((uint64_t)1 << (width-1))))
                result |= mask ^ (mask >> count);
        }
    } else {
        result = 0;
        for (i = 0; i < width; i++) {
            if (!(source & ((uint64_t)1 << i))) continue;
            if (vex->pp == 2)
                result |= ((other >> i) & 1) << selected;
            else
                result |= ((other >> selected) & 1) << i;
            selected++;
        }
    }
    write_reg(cpu, reg, result & mask, width);
    return 1;
}

/* AVX in-lane permutations and AVX2 whole-register permutations. */
static int run_vex_permute(xpider_cpu *cpu, struct vex_prefix *vex, unsigned opcode) {
    struct operand op;
    uint64_t source[4], first[4], result[4] = {0, 0, 0, 0}, immediate = 0;
    const uint64_t *data, *controls = NULL;
    unsigned lane_bits, group, per_word, lane;
    int reg, variable, whole, w1;
    if (vex->pp != 1) return -2;
    variable = vex->map == 2;
    if (!(vex->map == 3 && (opcode == 0 || opcode == 1 || opcode == 4 || opcode == 5)) &&
        !(variable && (opcode == 0x0C || opcode == 0x0D || opcode == 0x16 || opcode == 0x36)))
        return -2;
    w1 = opcode == 0 || opcode == 1;
    whole = w1 || opcode == 0x16 || opcode == 0x36;
    if ((whole && vex->bits != 256) || !!(vex->rex & 8) != w1 ||
            (!variable && vex->vvvv != 0)) return -1;
    lane_bits = w1 || opcode == 5 || opcode == 0x0D ? 64 : 32;
    group = (whole ? vex->bits : 128u) / lane_bits;
    per_word = 64 / lane_bits;
    if (!decode_modrm(cpu, vex->rex, &reg, &op)) return 0;
    if (!variable && !fetch_n(cpu, 1, &immediate)) return 0;
    if (op.kind != OP_REG) {
        uint64_t address = address_of(cpu, &op, cpu->rip);
        if (find_segment(cpu, address, vex->bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
    }
    if (!read_vec_operand(cpu, &op, vex->bits, 0, cpu->rip, source)) return 0;
    data = source;
    if (variable) {
        read_vec(cpu, (int)vex->vvvv, vex->bits, first);
        if (whole) controls = first;
        else { data = first; controls = source; }
    }
    for (lane = 0; lane < vex->bits / lane_bits; lane++) {
        unsigned selector, index;
        uint64_t mask = width_mask(lane_bits);
        if (variable) {
            unsigned shift = lane_bits * (lane % per_word) + (lane_bits == 64 ? 1u : 0u);
            selector = (unsigned)(controls[lane / per_word] >> shift);
        } else {
            unsigned shift = opcode == 5 ? lane : 2 * (lane % group);
            selector = (unsigned)(immediate >> shift);
        }
        index = lane / group * group + (selector & (group - 1));
        result[lane / per_word] |= ((data[index / per_word] >> (lane_bits * (index % per_word))) & mask)
                                  << (lane_bits * (lane % per_word));
    }
    write_vec(cpu, reg, vex->bits, result);
    return 1;
}

static int run_vex(xpider_cpu *cpu, uint8_t first) {
    struct vex_prefix vex;
    struct operand op;
    uint64_t next_rip, words, left[4], source[4], result[4];
    uint8_t opcode;
    unsigned index, aligned, lane_bits;
    int reg;
    if (!decode_vex(cpu, first, &vex)) return 0;
    if (!fetch8(cpu, &opcode)) return 0;
    {
        int handled = run_bmi_flags(cpu, &vex, opcode);
        if (handled != -2) return handled;
        handled = run_bmi2_neutral(cpu, &vex, opcode);
        if (handled != -2) return handled;
        handled = run_vex_permute(cpu, &vex, opcode);
        if (handled != -2) return handled;
        handled = run_vex_shuffle(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    words = vex.bits / 64;
    if (vex.map == 1 &&
            ((opcode == 0x50 && vex.pp <= 1) || (opcode == 0xD7 && vex.pp == 1))) {
        /* VMOVMSKPS/PD and VPMOVMSKB: WIG, register-only, reserved vvvv.
         * All six forms write a zero-extended DWORD and keep the vector. */
        uint64_t mask = 0;
        if (vex.vvvv != 0) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (op.kind != OP_REG) return -1;
        lane_bits = opcode == 0xD7 ? 8u : vex.pp == 1 ? 64u : 32u;
        read_vec(cpu, op.reg, vex.bits, source);
        for (index = 0; index < vex.bits / lane_bits; index++) {
            unsigned bit = index * lane_bits + lane_bits - 1;
            mask |= ((source[bit / 64] >> (bit % 64)) & 1u) << index;
        }
        write_reg(cpu, reg, mask, 32);
        return 1;
    }
    if (vex.map == 1 && vex.pp == 0 && opcode == 0x77) {
        for (index = 0; index < 16; index++) {
            if (vex.bits == 256) {
                cpu->xmm[index][0] = 0;
                cpu->xmm[index][1] = 0;
            }
            cpu->ymm[index][0] = 0;
            cpu->ymm[index][1] = 0;
        }
        return 1;
    }
    if (vex.map == 3 && vex.pp == 1 &&
            ((opcode >= 0x14 && opcode <= 0x17) || (opcode >= 0x20 && opcode <= 0x22))) {
        if (vex.bits != 128 || (opcode < 0x20 && vex.vvvv != 0)) return -1;
        return run_lane_transfer_3a(cpu, vex.rex, (int)vex.vvvv, opcode);
    }
    if (vex.map == 2 && vex.pp == 1
            && (opcode == 0x0E || opcode == 0x0F || opcode == 0x17)) {
        /* VPTEST checks all bits; VTESTPS/PD check only lane signs.
         * All forms are read-only and publish flags after a full read. */
        uint64_t overlap = 0, outside = 0;
        uint64_t mask = opcode == 0x0E ? UINT64_C(0x8000000080000000)
                        : opcode == 0x0F ? UINT64_C(0x8000000000000000)
                        : UINT64_MAX;
        if (vex.vvvv != 0 || (opcode != 0x17 && (vex.rex & 8))) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, cpu->rip);
            if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, cpu->rip, source)) return 0;
        read_vec(cpu, reg, vex.bits, left);
        for (index = 0; index < words; index++) {
            overlap |= source[index] & left[index] & mask;
            outside |= source[index] & ~left[index] & mask;
        }
        set_flag(cpu, XPIDER_FLAG_ZF, overlap == 0);
        set_flag(cpu, XPIDER_FLAG_CF, outside == 0);
        set_flag(cpu, XPIDER_FLAG_PF, 0);
        set_flag(cpu, XPIDER_FLAG_SF, 0);
        set_flag(cpu, XPIDER_FLAG_OF, 0);
        return 1;
    }
    if (vex.map == 3 && vex.pp == 1 && opcode >= 0x60 && opcode <= 0x63) {
        if (vex.bits != 128 || vex.vvvv != 0) return -1;
        return run_pcmpstr(cpu, vex.rex, opcode, 1);
    }
    if (vex.map == 3 && vex.pp == 1 && opcode == 0x42)
        return run_mpsad(cpu, vex.rex, vex.bits, (int)vex.vvvv);
    if (vex.map == 3 && vex.pp == 1 && opcode == 0x1D) {
        uint64_t immediate;
        unsigned destination_bits = vex.bits / 2, mode;
        if (vex.vvvv != 0 || (vex.rex & 8)) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        mode = immediate & 4u ? 0u : (unsigned)(immediate & 3u);
        read_vec(cpu, reg, vex.bits, source);
        for (index = 0; index < 4; index++) result[index] = 0;
        for (index = 0; index < vex.bits / 32; index++) {
            uint32_t part = (uint32_t)(source[index / 2] >> (32 * (index % 2)));
            result[index / 4] |= (uint64_t)single_to_half(part, mode) << (16 * (index % 4));
        }
        if (op.kind == OP_REG) {
            /* Both widths write XMM and zero the unused upper bytes. */
            write_vec(cpu, op.reg, 128u, result);
            return 1;
        }
        {
            uint64_t address = address_of(cpu, &op, cpu->rip);
            if (find_segment(cpu, address, destination_bits / 8, XPIDER_PERM_WRITE) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_WRITE, address);
                return 0;
            }
        }
        return write_vec_operand(cpu, &op, destination_bits, 0, cpu->rip, result);
    }
    if (vex.map == 2 && vex.pp == 1 && opcode == 0x13) {
        /* VCVTPH2PS takes half the destination width, never a YMM source.
         * Require the entire memory span before publishing either half. */
        unsigned source_bits = vex.bits / 2;
        if (vex.vvvv != 0 || (vex.rex & 8)) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, cpu->rip);
            if (find_segment(cpu, address, source_bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, source_bits, 0, cpu->rip, source)) return 0;
        for (index = 0; index < 4; index++) result[index] = 0;
        for (index = 0; index < vex.bits / 32; index++) {
            uint32_t part = (uint32_t)(source[index / 4] >> (16 * (index % 4))) & 0xFFFFu;
            result[index / 2] |= (uint64_t)half_to_single(part) << (32 * (index % 2));
        }
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }
    if (vex.map == 2 && vex.pp == 1 && opcode == 0x2A) {
        uint64_t address;
        if (vex.vvvv != 0) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (op.kind == OP_REG) return -1;
        address = address_of(cpu, &op, cpu->rip);
        /* Like aligned legacy loads, require one complete readable guest
         * span; never consume a partial vector or model a cache hint. */
        if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 1, cpu->rip, source)) return 0;
        write_vec(cpu, reg, vex.bits, source);
        return 1;
    }
    if (vex.map == 2 && vex.pp == 1 && opcode == 0x41) {
        if (vex.bits != 128 || vex.vvvv != 0) return -1;
        if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
        if (!read_vec_operand(cpu, &op, 128, 0, cpu->rip, source)) return 0;
        result[0] = minposuw(source);
        result[1] = 0;
        write_vec(cpu, reg, 128, result);
        return 1;
    }
    {
        int handled = run_vex_lane_form(cpu, &vex, opcode, vex.map);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_structure(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_more(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_layout(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_layout2(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_lane_transfer2(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_fp_ops(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_fp_ops2(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_fp_ops3(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_fp_ops4(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_fma(cpu, &vex, opcode);
        if (handled != -2) return handled;
        handled = run_vex_masked_move(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    {
        int handled = run_vex_gather(cpu, &vex, opcode);
        if (handled != -2) return handled;
    }
    if (vex.map != 1) return -1;
    if (!decode_modrm(cpu, vex.rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (vex.pp == 3 && opcode == 0xF0) {
        /* VLDDQU: exact unaligned m128/m256 into a snapshotted vector. */
        uint64_t address;
        if (vex.vvvv != 0 || op.kind == OP_REG) return -1;
        address = address_of(cpu, &op, next_rip);
        if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_READ, address);
            return 0;
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, next_rip, source)) return 0;
        write_vec(cpu, reg, vex.bits, source);
        return 1;
    }
    if (vex.pp == 1 && opcode == 0xF7) {
        if (vex.bits != 128 || vex.vvvv != 0 || op.kind != OP_REG) return -1;
        return maskmovdqu(cpu, reg, op.reg);
    }
    if (((vex.pp == 0 || vex.pp == 1)
            && (opcode == 0x10 || opcode == 0x11 || opcode == 0x28 || opcode == 0x29 || opcode == 0x2B))
            || ((vex.pp == 1 || vex.pp == 2) && (opcode == 0x6F || opcode == 0x7F))
            || (vex.pp == 1 && opcode == 0xE7)) {
        int load = opcode == 0x10 || opcode == 0x28 || opcode == 0x6F;
        aligned = opcode == 0x28 || opcode == 0x29 || opcode == 0x2B || opcode == 0xE7
                  || ((opcode == 0x6F || opcode == 0x7F) && vex.pp == 1);
        if (vex.vvvv != 0 || ((opcode == 0x2B || opcode == 0xE7) && op.kind == OP_REG)) return -1;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            unsigned permission = load ? XPIDER_PERM_READ : XPIDER_PERM_WRITE;
            /* Preflight the full vector before a single qword is transferred.
             * The bounded memory model does not combine adjacent mappings. */
            if (find_segment(cpu, address, vex.bits / 8, permission) == NULL) {
                raise_fault(cpu, load ? XPIDER_FAULT_READ : XPIDER_FAULT_WRITE, address);
                return 0;
            }
        }
        if (load) {
            if (!read_vec_operand(cpu, &op, vex.bits, aligned, next_rip, source))
                return 0;
            write_vec(cpu, reg, vex.bits, source);
            return 1;
        }
        read_vec(cpu, reg, vex.bits, source);
        return write_vec_operand(cpu, &op, vex.bits, aligned, next_rip,
                                 source) ? 1 : 0;
    }
    if ((vex.pp == 2 || vex.pp == 3) && (opcode == 0x10 || opcode == 0x11)) {
        /* VMOVSS/VMOVSD: a memory operand replaces the low lane and zeroes the
         * rest; register forms use vvvv as their independent merge source. */
        unsigned lane_bits = vex.pp == 2 ? 32 : 64;
        uint64_t lane_mask;
        uint64_t value;
        if (vex.bits != 128 || (op.kind != OP_REG && vex.vvvv != 0)) return -1;
        lane_mask = lane_bits == 32 ? 0xFFFFFFFFu : ~(uint64_t)0;
        if (opcode == 0x10) {
            if (op.kind == OP_REG) {
                read_vec(cpu, op.reg, 128, source);
                value = source[0] & lane_mask;
                read_vec(cpu, (int)vex.vvvv, 128, left);
                result[0] = (left[0] & ~lane_mask) | value;
                result[1] = left[1];
            } else {
                if (!load_n(cpu, address_of(cpu, &op, next_rip),
                            lane_bits / 8, &value)) return 0;
                result[0] = value;
                result[1] = 0;
            }
            write_vec(cpu, reg, 128, result);
            return 1;
        }
        read_vec(cpu, reg, 128, source);
        if (op.kind == OP_REG) {
            read_vec(cpu, (int)vex.vvvv, 128, left);
            result[0] = (left[0] & ~lane_mask) | (source[0] & lane_mask);
            result[1] = left[1];
            write_vec(cpu, op.reg, 128, result);
            return 1;
        }
        return store_n(cpu, address_of(cpu, &op, next_rip), lane_bits / 8,
                       source[0] & lane_mask) ? 1 : 0;
    }
    if ((vex.pp == 2 || vex.pp == 3)
            && (opcode == 0x51 || opcode == 0x58 || opcode == 0x59
                || opcode == 0x5C || opcode == 0x5D || opcode == 0x5E
                || opcode == 0x5F)) {
        /* Scalar VEX reads exactly m32/m64 or the low register lane,
         * and merges with the independent first source. */
        unsigned lane_bits = vex.pp == 2 ? 32 : 64;
        uint64_t scalar, mask = width_mask(lane_bits);
        if (vex.bits != 128) return -1;
        if (!read_vec_scalar(cpu, &op, lane_bits, next_rip, &scalar)) return 0;
        read_vec(cpu, (int)vex.vvvv, 128, left);
        result[0] = (left[0] & ~mask) |
            (fp_operation(opcode, left[0] & mask, scalar, lane_bits) & mask);
        result[1] = left[1];
        write_vec(cpu, reg, 128, result);
        return 1;
    }
    if ((vex.pp == 0 || vex.pp == 1)
            && (opcode == 0x51 || opcode == 0x58 || opcode == 0x59
                || opcode == 0x5C || opcode == 0x5D || opcode == 0x5E
                || opcode == 0x5F)) {
        lane_bits = vex.pp == 0 ? 32 : 64;
        if (opcode == 0x51 && vex.vvvv != 0) return -1;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, next_rip, source))
            return 0;
        if (opcode == 0x51) memset(left, 0, sizeof left);
        else read_vec(cpu, (int)vex.vvvv, vex.bits, left);
        packed_fp(opcode, left, source, (unsigned)words, lane_bits, result);
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }
    if (vex.pp == 1 && (opcode == 0xFC || opcode == 0xFD || opcode == 0xFE
                        || opcode == 0xD4 || opcode == 0xF8 || opcode == 0xF9
                        || opcode == 0xFA || opcode == 0xFB)) {
        /* VPADD and VPSUB in byte, word, dword and qword lanes. */
        unsigned lane_bits = opcode == 0xFC || opcode == 0xF8 ? 8
                             : (opcode == 0xFD || opcode == 0xF9 ? 16
                                : (opcode == 0xD4 || opcode == 0xFB ? 64 : 32));
        int subtract = opcode == 0xF8 || opcode == 0xF9
                       || opcode == 0xFA || opcode == 0xFB;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex.vvvv, vex.bits, left);
        for (index = 0; index < words; index++) {
            uint64_t mask = width_mask(lane_bits);
            unsigned lane;
            result[index] = 0;
            for (lane = 0; lane < 64 / lane_bits; lane++) {
                uint64_t a = (left[index] >> (lane * lane_bits)) & mask;
                uint64_t b = (source[index] >> (lane * lane_bits)) & mask;
                uint64_t value = subtract ? a - b : a + b;
                result[index] |= (value & mask) << (lane * lane_bits);
            }
        }
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }
    if (vex.pp == 2 && opcode == 0x7E) {
        /* VMOVQ moves the low qword and clears the rest of the register. */
        if (vex.bits != 128) return -1;
        if (!read_vec_operand(cpu, &op, 128, 0, next_rip, source)) return 0;
        result[0] = source[0];
        result[1] = 0;
        write_vec(cpu, reg, 128, result);
        return 1;
    }
    if (((vex.pp == 0 || vex.pp == 1) && (opcode == 0x54 || opcode == 0x55
                         || opcode == 0x56 || opcode == 0x57))
            || (vex.pp == 1 && (opcode == 0xDB || opcode == 0xDF
                                || opcode == 0xEB || opcode == 0xEF))) {
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, next_rip, source))
            return 0;
        read_vec(cpu, (int)vex.vvvv, vex.bits, left);
        for (index = 0; index < words; index++) {
            if (opcode == 0x54 || opcode == 0xDB) result[index] = left[index] & source[index];
            else if (opcode == 0x55 || opcode == 0xDF) result[index] = ~left[index] & source[index];
            else if (opcode == 0x56 || opcode == 0xEB) result[index] = left[index] | source[index];
            else result[index] = left[index] ^ source[index];
        }
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }

    if (vex.pp == 1 && (opcode == 0x64 || opcode == 0x65 || opcode == 0x66
                        || opcode == 0x74 || opcode == 0x75
                        || opcode == 0x76)) {
        /* VPCMPGTB/W/D and VPCMPEQB/W/D produce all-ones lane masks. */
        unsigned lane_bits = opcode == 0x64 || opcode == 0x74 ? 8
                             : (opcode == 0x65 || opcode == 0x75 ? 16
                                : 32);
        int equal = opcode >= 0x74;
        uint64_t mask = width_mask(lane_bits);
        uint64_t sign = (uint64_t)1 << (lane_bits - 1);
        unsigned lane;
        if (op.kind != OP_REG) {
            uint64_t address = address_of(cpu, &op, next_rip);
            if (find_segment(cpu, address, vex.bits / 8, XPIDER_PERM_READ) == NULL) {
                raise_fault(cpu, XPIDER_FAULT_READ, address);
                return 0;
            }
        }
        if (!read_vec_operand(cpu, &op, vex.bits, 0, next_rip, source)) return 0;
        read_vec(cpu, (int)vex.vvvv, vex.bits, left);
        for (index = 0; index < words; index++) {
            result[index] = 0;
            for (lane = 0; lane < 64 / lane_bits; lane++) {
                uint64_t a = (left[index] >> (lane * lane_bits)) & mask;
                uint64_t b = (source[index] >> (lane * lane_bits)) & mask;
                int matched;
                if (equal) {
                    matched = a == b;
                } else {
                    matched = (a ^ sign) > (b ^ sign);
                }
                if (matched)
                    result[index] |= mask << (lane * lane_bits);
            }
        }
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }
    if (vex.pp == 1 && (opcode == 0x6E || opcode == 0x7E)) {
        /* VMOVD/VMOVQ between an XMM register and a general-purpose operand. */
        unsigned gpr_width = (vex.rex & 8) ? 64 : 32;
        if (vex.bits != 128) return -1;
        if (opcode == 0x6E) {
            uint64_t value;
            if (!read_operand(cpu, &op, gpr_width, next_rip, &value)) return 0;
            result[0] = value;
            result[1] = 0;
            write_vec(cpu, reg, 128, result);
            return 1;
        }
        read_vec(cpu, reg, 128, source);
        return write_operand(cpu, &op, gpr_width, next_rip,
                             source[0] & width_mask(gpr_width)) ? 1 : 0;
    }
    if ((vex.pp == 2 || vex.pp == 3) && opcode == 0x2A && vex.bits == 128) {
        /* VCVTSI2SS/SD converts a general-purpose integer into the low lane
         * and keeps the rest of vvvv, as the interpreter does. */
        unsigned lane_bits = vex.pp == 2 ? 32 : 64;
        unsigned gpr_width = (vex.rex & 8) ? 64 : 32;
        uint64_t converted, value;
        if (!read_operand(cpu, &op, gpr_width, next_rip, &value)) return 0;
        if (lane_bits == 64) {
            converted = fp_to_bits((double)signed_of(value, gpr_width), 64);
        } else {
            float single = (float)signed_of(value, gpr_width);
            uint32_t raw;
            memcpy(&raw, &single, sizeof raw);
            converted = raw;
        }
        read_vec(cpu, (int)vex.vvvv, 128, left);
        result[0] = (left[0] & ~width_mask(lane_bits))
                    | (converted & width_mask(lane_bits));
        result[1] = left[1];
        write_vec(cpu, reg, 128, result);
        return 1;
    }
    if ((vex.pp == 2 || vex.pp == 3) && opcode == 0x2C && vex.bits == 128) {
        /* VCVTTSS2SI/VCVTTSD2SI match fp_to_int_bits, which truncates. The
         * rounding forms are still interpreted. */
        unsigned lane_bits = vex.pp == 2 ? 32 : 64;
        unsigned gpr_width = (vex.rex & 8) ? 64 : 32;
        uint64_t value;
        if (!read_vec_scalar(cpu, &op, lane_bits, next_rip, &value)) return 0;
        write_reg(cpu, reg, fp_to_int_bits(value, lane_bits, gpr_width),
                  gpr_width);
        return 1;
    }
    if (vex.pp == 1 && (opcode == 0xD1 || opcode == 0xD2 || opcode == 0xD3
            || opcode == 0xE1 || opcode == 0xE2
            || opcode == 0xF1 || opcode == 0xF2 || opcode == 0xF3)) {
        /* Uniform unsigned qword count in XMM/m128, independent of L.
         * Fetch the whole 16-byte source before publishing any result,
         * including when the count register aliases the destination. */
        unsigned lane_bits = 16u << ((opcode & 15u) - 1u);
        unsigned kind = (opcode >> 4) == 0xD ? 0u : ((opcode >> 4) == 0xE ? 1u : 2u);
        unsigned count;
        if (!read_vec_operand(cpu, &op, 128, 0, next_rip, source)) return 0;
        count = source[0] > 64 ? 64 : (unsigned)source[0];
        read_vec(cpu, (int)vex.vvvv, vex.bits, left);
        for (index = 0; index < words; index++)
            result[index] = shift_lanes(left[index], lane_bits, count, kind);
        write_vec(cpu, reg, vex.bits, result);
        return 1;
    }
    if (vex.pp == 1 && (opcode == 0x71 || opcode == 0x72 || opcode == 0x73)) {
        /* Per-lane shift groups. The destination is VEX.vvvv: ModRM.reg is
         * the opcode extension, so the r/m operand is only the source. */
        unsigned lane_bits = opcode == 0x71 ? 16 : (opcode == 0x72 ? 32 : 64);
        unsigned extension = (unsigned)(reg & 7);
        unsigned count;
        uint64_t immediate;
        /* VEX immediate groups have register-only sources. Reuse the
         * same legal /digit whitelist as the legacy groups before reading
         * anything, including rejecting the reserved 73 /4 encoding. */
        if (op.kind != OP_REG || packed_shift_kind(opcode, extension) < 0) return -1;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        count = (unsigned)(immediate & 0xFF);
        read_vec(cpu, op.reg, vex.bits, source);
        if (opcode == 0x73 && (extension == 3 || extension == 7)) {
            /* VPSRLDQ/VPSLLDQ move whole bytes across each 128-bit lane. */
            unsigned bits = count * 8;
            for (index = 0; index < words; index += 2) {
                uint64_t low = source[index], high = source[index + 1];
                if (bits == 0) {
                    /* nothing to move */
                } else if (bits >= 128) {
                    low = 0;
                    high = 0;
                } else if (extension == 3) {
                    if (bits >= 64) {
                        low = high >> (bits - 64);
                        high = 0;
                    } else {
                        low = (low >> bits) | (high << (64 - bits));
                        high >>= bits;
                    }
                } else {
                    if (bits >= 64) {
                        high = low << (bits - 64);
                        low = 0;
                    } else {
                        high = (high << bits) | (low >> (64 - bits));
                        low <<= bits;
                    }
                }
                result[index] = low;
                result[index + 1] = high;
            }
            for (index = (unsigned)words; index < 4; index++) result[index] = 0;
            write_vec(cpu, (int)vex.vvvv, vex.bits, result);
            return 1;
        }
        for (index = 0; index < words; index++)
            result[index] = shift_lanes(source[index], lane_bits, count,
                                        extension == 2 ? 0
                                        : (extension == 4 ? 1 : 2));
        write_vec(cpu, (int)vex.vvvv, vex.bits, result);
        return 1;
    }
    return -1;
}

/* ---- bit scans, bit strings and string primitives -------------------- */

static unsigned count_set_bits(uint64_t value) {
    unsigned count = 0;
    while (value) {
        value &= value - 1;
        count += 1;
    }
    return count;
}

static int run_bit_scan(xpider_cpu *cpu, unsigned rex, unsigned width,
                        unsigned second) {
    struct operand op;
    uint64_t next_rip, source;
    unsigned result = 0, index;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (!read_operand(cpu, &op, width, next_rip, &source)) return 0;
    source &= width_mask(width);
    if (source == 0) {
        /* On a zero source the destination is architecturally undefined and
         * the interpreter keeps whatever it held, so nothing is written. */
        set_flag(cpu, XPIDER_FLAG_ZF, 1);
        return 1;
    }
    if (second == 0xBC) {
        for (index = 0; index < width; index++)
            if (source & ((uint64_t)1 << index)) { result = index; break; }
    } else {
        for (index = width; index > 0; index--)
            if (source & ((uint64_t)1 << (index - 1))) {
                result = index - 1;
                break;
            }
    }
    write_reg(cpu, reg, result, width);
    set_flag(cpu, XPIDER_FLAG_ZF, 0);
    return 1;
}

/* POPCNT, TZCNT and LZCNT: the F3-prefixed forms of B8, BC and BD. */
static int run_count_bits(xpider_cpu *cpu, unsigned rex, unsigned width,
                          unsigned second) {
    struct operand op;
    uint64_t next_rip, source;
    unsigned result = 0, index;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    next_rip = cpu->rip;
    if (!read_operand(cpu, &op, width, next_rip, &source)) return 0;
    source &= width_mask(width);
    if (second == 0xB8) {
        result = count_set_bits(source);
        set_flag(cpu, XPIDER_FLAG_CF, 0);
        set_flag(cpu, XPIDER_FLAG_OF, 0);
        set_flag(cpu, XPIDER_FLAG_SF, 0);
        set_flag(cpu, XPIDER_FLAG_PF, 0);
        set_flag(cpu, XPIDER_FLAG_ZF, result == 0);
    } else if (second == 0xBC) {
        result = width;
        for (index = 0; index < width; index++)
            if (source & ((uint64_t)1 << index)) { result = index; break; }
        set_flag(cpu, XPIDER_FLAG_CF, source == 0);
        set_flag(cpu, XPIDER_FLAG_ZF, result == 0);
    } else {
        result = width;
        for (index = width; index > 0; index--)
            if (source & ((uint64_t)1 << (index - 1))) {
                result = width - index;
                break;
            }
        set_flag(cpu, XPIDER_FLAG_CF, source == 0);
        set_flag(cpu, XPIDER_FLAG_ZF, result == 0);
    }
    write_reg(cpu, reg, result, width);
    return 1;
}

/* SHLD and SHRD: the count shifts the destination in from the source. A zero
 * count leaves the destination and the flags untouched, as on hardware. */
static int run_double_shift(xpider_cpu *cpu, unsigned rex, unsigned width,
                            unsigned second) {
    struct operand op;
    uint64_t next_rip, value, source, result;
    uint64_t mask = width_mask(width);
    uint64_t sign = (uint64_t)1 << (width - 1);
    unsigned count;
    int reg;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    if (second == 0xA4 || second == 0xAC) {
        uint64_t immediate;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        count = (unsigned)immediate;
    } else {
        count = (unsigned)(cpu->regs[1] & 0xFF);
    }
    next_rip = cpu->rip;
    if (!read_operand(cpu, &op, width, next_rip, &value)) return 0;
    if (!guard_operand(cpu, &op, width, next_rip)) return 0;
    source = cpu->regs[reg] & mask;
    count &= (width == 64) ? 0x3F : 0x1F;
    if (count == 0) return write_operand(cpu, &op, width, next_rip, value);
    if (second == 0xA4 || second == 0xA5) {
        unsigned carry_bit = width - count;
        result = ((value << count) | (source >> carry_bit)) & mask;
        set_flag(cpu, XPIDER_FLAG_CF, (value >> carry_bit) & 1);
    } else {
        unsigned carry_bit = count - 1;
        result = ((value >> count) | (source << (width - count))) & mask;
        set_flag(cpu, XPIDER_FLAG_CF, (value >> carry_bit) & 1);
    }
    set_result_flags(cpu, result, width);
    if (count == 1)
        set_flag(cpu, XPIDER_FLAG_OF,
                 ((result & sign) != 0) != ((value & sign) != 0));
    return write_operand(cpu, &op, width, next_rip, result);
}

/* BT/BTS/BTR/BTC. A memory destination addresses a bit string, so a negative
 * offset reaches into the width-sized word before the operand address. */
static int run_bit_test(xpider_cpu *cpu, unsigned rex, unsigned width,
                        unsigned second, int64_t offset) {
    struct operand op;
    uint64_t next_rip, value, mask, address = 0;
    int64_t block, remainder;
    unsigned bit;
    int reg, operation;
    if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
    if (second == 0xA3 || second == 0xAB
            || second == 0xB3 || second == 0xBB) {
        offset = signed_of(cpu->regs[reg] & width_mask(width), width);
    } else {
        uint64_t immediate;
        if (!fetch_n(cpu, 1, &immediate)) return 0;
        offset = (int64_t)immediate;
    }
    next_rip = cpu->rip;
    /* 0xBA is the imm8 form of all four: the ModRM extension picks which. */
    operation = second == 0xAB ? 1 : second == 0xB3 ? 2
                : second == 0xBB ? 3 : 0;
    if (second == 0xBA) {
        if ((reg & 7) < 4) return -1;
        operation = (reg & 7) - 4;
    }
    if (op.kind == OP_REG) {
        bit = (unsigned)((uint64_t)offset & (uint64_t)(width - 1));
        value = cpu->regs[op.reg] & width_mask(width);
    } else {
        block = offset / (int64_t)width;
        remainder = offset % (int64_t)width;
        if (remainder < 0) {
            remainder += (int64_t)width;
            block -= 1;
        }
        bit = (unsigned)remainder;
        address = address_of(cpu, &op, next_rip)
                  + (uint64_t)block * (uint64_t)(width / 8);
        if (!load_n(cpu, address, width / 8, &value)) return 0;
        if (operation != 0
                && find_segment(cpu, address, width / 8,
                                XPIDER_PERM_WRITE) == NULL) {
            raise_fault(cpu, XPIDER_FAULT_WRITE, address);
            return 0;
        }
    }
    set_flag(cpu, XPIDER_FLAG_CF, (value >> bit) & 1);
    if (operation == 0) return 1;
    mask = (uint64_t)1 << bit;
    if (operation == 1) value |= mask;
    else if (operation == 2) value &= ~mask;
    else value ^= mask;
    value &= width_mask(width);
    if (op.kind == OP_REG) {
        write_reg(cpu, op.reg, value, width);
        return 1;
    }
    return store_n(cpu, address, width / 8, value);
}

/* MOVS, STOS, LODS, SCAS and CMPS. A repeated form runs exactly one element
 * per instruction and rewinds RIP, so a step limit bounds the work and the
 * machine state after every step matches the interpreter. */
static int run_string(xpider_cpu *cpu, uint64_t start, unsigned opcode,
                      unsigned rex, unsigned mandatory) {
    unsigned size = 1, bits;
    uint64_t delta, value = 0, other = 0;
    int repeat = mandatory == 0xF3 || mandatory == 0xF2;
    int byte_form = opcode == 0xA4 || opcode == 0xA6 || opcode == 0xAA
                    || opcode == 0xAC || opcode == 0xAE;
    int compares = opcode == 0xA6 || opcode == 0xA7
                   || opcode == 0xAE || opcode == 0xAF;
    if (!byte_form) size = (rex & 8) ? 8 : 4;
    bits = size * 8;
    if (repeat && cpu->regs[1] == 0) return 1;
    delta = cpu->df ? (uint64_t)0 - (uint64_t)size : (uint64_t)size;
    if (opcode == 0xA4 || opcode == 0xA5) {
        if (!load_n(cpu, cpu->regs[6], size, &value)) return 0;
        if (!store_n(cpu, cpu->regs[7], size, value)) return 0;
        cpu->regs[6] += delta;
        cpu->regs[7] += delta;
    } else if (opcode == 0xAA || opcode == 0xAB) {
        value = byte_form ? (uint64_t)read_byte_reg(cpu, 0, rex)
                          : cpu->regs[0] & width_mask(bits);
        if (!store_n(cpu, cpu->regs[7], size, value)) return 0;
        cpu->regs[7] += delta;
    } else if (opcode == 0xAC || opcode == 0xAD) {
        if (!load_n(cpu, cpu->regs[6], size, &value)) return 0;
        if (byte_form) write_byte_reg(cpu, 0, rex, (unsigned)(value & 0xFF));
        else write_reg(cpu, 0, value, bits);
        cpu->regs[6] += delta;
    } else if (opcode == 0xAE || opcode == 0xAF) {
        if (!load_n(cpu, cpu->regs[7], size, &value)) return 0;
        other = byte_form ? (uint64_t)read_byte_reg(cpu, 0, rex)
                          : cpu->regs[0] & width_mask(bits);
        arith(cpu, ARITH_CMP, other, value, bits);
        cpu->regs[7] += delta;
    } else {
        if (!load_n(cpu, cpu->regs[6], size, &value)) return 0;
        if (!load_n(cpu, cpu->regs[7], size, &other)) return 0;
        arith(cpu, ARITH_CMP, value, other, bits);
        cpu->regs[6] += delta;
        cpu->regs[7] += delta;
    }
    if (!repeat) return 1;
    cpu->regs[1] -= 1;
    if (cpu->regs[1] != 0 && compares) {
        int matched = get_flag(cpu, XPIDER_FLAG_ZF);
        if ((mandatory == 0xF3 && !matched) || (mandatory == 0xF2 && matched))
            return 1;
    }
    if (cpu->regs[1] != 0) cpu->rip = start;
    return 1;
}
static int run_one(xpider_cpu *cpu) {
    uint64_t start = cpu->rip;
    uint64_t next_rip, value, left, result, target;
    uint8_t opcode;
    unsigned rex = 0, width = 32, mandatory = 0, operand16 = 0, repeat = 0, lock = 0;
    int reg;
    int64_t offset;
    struct operand op;
    cpu->last_instruction = start;
    cpu->tsc += 1;
    {
        /* Consume REX and legacy prefixes. 0x66, 0xF2 and 0xF3 select a
         * mandatory prefix for the 0F forms; 0x64, 0x65 and 0x67 change where
         * an access lands, so only the no-op forms are accepted with one. */
        int blocking = 0, address32 = 0, segment_blocking = 0;
        for (;;) {
            uint8_t byte;
            if (!fetch8(cpu, &byte)) return 0;
            if (byte >= 0x40 && byte <= 0x4F) {
                rex = byte;
                continue;
            }
            if (byte == 0x66 || byte == 0xF2 || byte == 0xF3) {
                mandatory = byte;
                if (byte == 0x66) operand16 = 1;
                else repeat = byte;
                continue;
            }
            if (byte == 0x64 || byte == 0x65 || byte == 0x67) {
                blocking = 1;
                address32 |= byte == 0x67;
                segment_blocking |= byte == 0x64 || byte == 0x65;
                continue;
            }
            if (byte == 0xF0) { lock = 1; continue; }
            if (byte == 0x2E || byte == 0x36 || byte == 0x3E || byte == 0x26) continue;
            opcode = byte;
            break;
        }
        if (opcode == 0xD7) {
            uint64_t address = cpu->regs[3] + (cpu->regs[0] & 0xFF);
            if (lock || repeat || segment_blocking) return -1;
            if (address32) address &= UINT32_MAX;
            if (!load_n(cpu, address, 1, &value)) return 0;
            write_byte_reg(cpu, 0, 0, (unsigned)value);
            return 1;
        }
        if (blocking) {
            uint8_t second;
            if (opcode == 0x90) return 1;
            if (opcode != 0x0F) return -1;
            if (!fetch8(cpu, &second)) return 0;
            if (second != 0x1F) return -1;
            if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
            if (reg & 7) return -1;
            return 1;
        }
        if (mandatory && opcode != 0x0F && opcode != 0x90
                && !(opcode >= 0xA4 && opcode <= 0xAF
                     && opcode != 0xA8 && opcode != 0xA9))
            return -1;
    }
    if (rex & 8) width = 64;
    next_rip = cpu->rip;

    if (opcode == 0x90) return 1;
    if (opcode == 0xF4) { cpu->halted = 1; return 1; }
    if (opcode == 0xC3) {
        if (!load_n(cpu, cpu->regs[4], 8, &target)) return 0;
        cpu->regs[4] += 8;
        cpu->rip = target;
        return 1;
    }
    if (opcode >= 0xB0 && opcode <= 0xB7) {
        uint8_t immediate = 0;
        if (!fetch8(cpu, &immediate)) return 0;
        write_byte_reg(cpu, (int)(opcode & 7) | ((rex & 1) ? 8 : 0), rex, immediate);
        return 1;
    }
    if (opcode >= 0x50 && opcode <= 0x57)
        return push_value(cpu, cpu->regs[(opcode & 7) | ((rex & 1) ? 8 : 0)]) ? 1 : 0;
    if (opcode >= 0x58 && opcode <= 0x5F) {
        if (!pop_value(cpu, &value)) return 0;
        write_reg(cpu, (int)((opcode & 7) | ((rex & 1) ? 8 : 0)), value, 64);
        return 1;
    }
    if (opcode == 0x68 || opcode == 0x6A) {
        unsigned size = opcode == 0x68 ? 4 : 1;
        if (!fetch_signed(cpu, size, &offset)) return 0;
        return push_value(cpu, (uint64_t)offset) ? 1 : 0;
    }
    if (opcode == 0xEB) {
        if (!fetch_signed(cpu, 1, &offset)) return 0;
        cpu->rip += (uint64_t)offset;
        return 1;
    }
    if (opcode == 0xE9 || opcode == 0xE8) {
        if (!fetch_signed(cpu, 4, &offset)) return 0;
        next_rip = cpu->rip;
        target = next_rip + (uint64_t)offset;
        if (opcode == 0xE8 && !push_value(cpu, next_rip)) return 0;
        cpu->rip = target;
        return 1;
    }
    if (opcode >= 0x70 && opcode <= 0x7F) {
        if (!fetch_signed(cpu, 1, &offset)) return 0;
        next_rip = cpu->rip;
        if (condition_met(cpu, opcode & 0xF))
            cpu->rip = next_rip + (uint64_t)offset;
        return 1;
    }
    if (opcode >= 0xB8 && opcode <= 0xBF) {
        unsigned size = width == 64 ? 8 : 4;
        if (!fetch_n(cpu, size, &value)) return 0;
        write_reg(cpu, (int)((opcode & 7) | ((rex & 1) ? 8 : 0)), value, width);
        return 1;
    }
    if (opcode == 0xC4 || opcode == 0xC5) return lock ? -1 : run_vex(cpu, opcode);
    if (opcode == 0x0F) return run_escaped(cpu, rex, width, mandatory, operand16, repeat, lock);
    if (opcode == 0xA4 || opcode == 0xA5 || opcode == 0xA6
            || opcode == 0xA7 || opcode == 0xAA || opcode == 0xAB
            || opcode == 0xAC || opcode == 0xAD || opcode == 0xAE
            || opcode == 0xAF)
        return run_string(cpu, start, opcode, rex, mandatory);
    if (opcode == 0xA8 || opcode == 0xA9) {
        /* TEST AL/eAX/rAX with an immediate, accumulator form. */
        int byte_form = opcode == 0xA8;
        if (!fetch_signed(cpu, byte_form ? 1 : 4, &offset)) return 0;
        next_rip = cpu->rip;
        if (byte_form) {
            arith(cpu, ARITH_TEST, read_byte_reg(cpu, 0, rex),
                  (uint64_t)offset & 0xFF, 8);
        } else {
            arith(cpu, ARITH_TEST, cpu->regs[0] & width_mask(width),
                  (uint64_t)offset & width_mask(width), width);
        }
        return 1;
    }
    if (opcode == 0x98 || opcode == 0x99) {
        if (opcode == 0x98) {
            if (width >= 64) {
                value = (uint64_t)signed_of(cpu->regs[0], 32);
                write_reg(cpu, 0, value, 64);
            } else {
                write_reg(cpu, 0, (uint64_t)signed_of(cpu->regs[0], 16), 32);
            }
            return 1;
        }
        value = (cpu->regs[0] & ((uint64_t)1 << (width - 1)))
                ? width_mask(width) : 0;
        write_reg(cpu, 2, value, width);
        return 1;
    }
    if (opcode == 0x86 || opcode == 0x87) {
        unsigned current;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (opcode == 0x86) {
            if (!read_byte_operand(cpu, &op, rex, next_rip, &current)) return 0;
            value = read_byte_reg(cpu, reg, rex);
            if (!guard_operand(cpu, &op, 8, next_rip)) return 0;
            if (!write_byte_operand(cpu, &op, rex, next_rip,
                                    (unsigned)value)) return 0;
            write_byte_reg(cpu, reg, rex, current);
            return 1;
        }
        if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
        value = cpu->regs[reg] & width_mask(width);
        if (!guard_operand(cpu, &op, width, next_rip)) return 0;
        if (!write_operand(cpu, &op, width, next_rip, value)) return 0;
        write_reg(cpu, reg, left, width);
        return 1;
    }
    if (opcode == 0x8D) {
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if (op.kind == OP_REG) return -1;
        next_rip = cpu->rip;
        write_reg(cpu, reg, address_of(cpu, &op, next_rip), width);
        return 1;
    }
    if (opcode == 0x88 || opcode == 0x8A) {
        unsigned immediate;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (opcode == 0x8A) {
            if (!read_byte_operand(cpu, &op, rex, next_rip, &immediate)) return 0;
            write_byte_reg(cpu, reg, rex, immediate);
        } else if (!write_byte_operand(cpu, &op, rex, next_rip,
                                       read_byte_reg(cpu, reg, rex))) return 0;
        return 1;
    }
    if (opcode == 0x89 || opcode == 0x8B) {
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (opcode == 0x8B) {
            if (!read_operand(cpu, &op, width, next_rip, &value)) return 0;
            write_reg(cpu, reg, value, width);
        } else if (!write_operand(cpu, &op, width, next_rip,
                                  cpu->regs[reg])) return 0;
        return 1;
    }
    if (opcode == 0x63) {
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        next_rip = cpu->rip;
        if (!read_operand(cpu, &op, 32, next_rip, &value)) return 0;
        if (value & 0x80000000u) value |= ~(uint64_t)0xFFFFFFFFu;
        write_reg(cpu, reg, value, width);
        return 1;
    }
    if (opcode == 0x69 || opcode == 0x6B) {
        unsigned size = opcode == 0x69 ? 4 : 1;
        if (!decode_modrm(cpu, rex, &reg, &op)) return 0;
        if (!fetch_signed(cpu, size, &offset)) return 0;
        next_rip = cpu->rip;
        if (!read_operand(cpu, &op, width, next_rip, &left)) return 0;
        result = imul_product(cpu, left, (uint64_t)offset, width);
        write_reg(cpu, reg, result, width);
        return 1;
    }
    if ((opcode & 0xC0) == 0 && ((opcode & 7) == 4 || (opcode & 7) == 5)) {
        /* ADD/OR/AND/SUB/XOR/CMP with an immediate, accumulator form. */
        int kind = alu_kind((unsigned)(opcode >> 3));
        int byte_form = (opcode & 1) == 0;
        if (kind < 0) return -1;
        if (!fetch_signed(cpu, byte_form ? 1 : 4, &offset)) return 0;
        next_rip = cpu->rip;
        if (byte_form) {
            unsigned current = read_byte_reg(cpu, 0, rex);
            result = arith(cpu, kind, current, (uint64_t)offset & 0xFF, 8);
            if (kind != ARITH_CMP)
                write_byte_reg(cpu, 0, rex, (unsigned)result);
            return 1;
        }
        left = cpu->regs[0] & width_mask(width);
        result = arith(cpu, kind, left, (uint64_t)offset & width_mask(width),
                       width);
        if (kind != ARITH_CMP) write_reg(cpu, 0, result, width);
        return 1;
    }
    if ((opcode & 0xC4) == 0 || opcode == 0x84 || opcode == 0x85)
        return run_alu_form(cpu, opcode, rex, width);
    if (opcode == 0x80 || opcode == 0x81 || opcode == 0x83 || opcode == 0xC0
            || opcode == 0xC1 || opcode == 0xD0 || opcode == 0xD1
            || opcode == 0xD2 || opcode == 0xD3 || opcode == 0xF6
            || opcode == 0xF7 || opcode == 0xFE || opcode == 0xFF
            || opcode == 0x8F || opcode == 0xC6 || opcode == 0xC7)
        return run_group(cpu, opcode, rex, width);
    return -1;
}

long xpider_run(xpider_cpu *cpu, long max_steps) {
    long steps = 0;
    if (cpu == NULL || cpu->nsegments == 0) return 0;
    xpider_reset_fault(cpu);
    while (!cpu->halted && steps < max_steps) {
        int outcome = run_one(cpu);
        if (outcome < 0) {
            uint64_t start = cpu->last_instruction;
            /* Leave RIP on the instruction so the interpreter can retry it. */
            cpu->rip = start;
            raise_fault(cpu, outcome == -2 ? XPIDER_FAULT_DIVIDE
                                           : XPIDER_FAULT_UNSUPPORTED, start);
            break;
        }
        if (outcome == 0) break;
        steps += 1;
    }
    return steps;
}
