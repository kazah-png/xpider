/* Code generation: blocks of register operations, emitted as host code.
 *
 * This module owns the two pieces that are risky to get wrong, so that the
 * rest of the emitter can be written against them: executable memory and the
 * calling convention between the emulator and the code it runs.
 *
 * A block is a list of operations on the guest register file. The emitted
 * function loads the operands it needs from that file, works in host
 * registers, writes the result back, and returns the number of operations it
 * retired. Guest registers never alias host registers, and the emitted code
 * never touches guest memory: anything the emitter cannot express yet stays
 * with the interpreter, which remains the reference.
 *
 * Flags cross the boundary explicitly. The guest keeps five flags in one
 * word (CF, PF, ZF, SF, OF at bits 0..4); the host keeps the same five at
 * different positions. A block saves the host flags with pushfq, loads the
 * guest's into the host flags register, runs, translates back and restores
 * the host's with popfq, so a compiled block is invisible to its caller and
 * to the next block.
 *
 * The registers the emitted code uses (R8, R9, RAX, RCX, RDX) are volatile
 * under both the Windows and the System V conventions, so a block never has
 * to save a callee-saved register and the same encoder serves both platforms.
 */
#include "xpider_core.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

/* Guest register indices are byte offsets into the register file. */
#define XPIDER_REGISTER_BYTES 8

/* Host registers, all volatile on Windows and System V alike. */
#define HOST_REGS 8     /* R8: the guest register file */
#define HOST_FLAGS 9    /* R9: the guest flags word */
#define HOST_ACC 0      /* RAX: the value the operation is applied to */
#define HOST_OPERAND 1  /* RCX: the second operand */
#define HOST_SCRATCH 2  /* RDX: the flag translation */

/* Operation ids. The low byte is the operation; bit 8 asks for a 32-bit
 * operand size, which truncates the result and its flags to 32 bits the way a
 * 32-bit guest instruction does. */
#define OP_WIDTH_32 0x100u

#define OP_MOV_IMM 1u
#define OP_MOV_REG 2u
#define OP_ADD_IMM 3u
#define OP_ADD_REG 4u
#define OP_SUB_IMM 5u
#define OP_SUB_REG 6u
#define OP_AND_IMM 7u
#define OP_AND_REG 8u
#define OP_OR_IMM 9u
#define OP_OR_REG 10u
#define OP_XOR_IMM 11u
#define OP_XOR_REG 12u
#define OP_CMP_IMM 13u
#define OP_CMP_REG 14u
#define OP_SHL_IMM 15u
#define OP_SHR_IMM 16u
#define OP_SAR_IMM 17u
#define OP_INC 18u
#define OP_DEC 19u
#define OP_NOT 20u

/* Opcode and /digit for the forms the encoder shares. */
#define ALU_ADD 0x01u
#define ALU_OR 0x09u
#define ALU_AND 0x21u
#define ALU_SUB 0x29u
#define ALU_XOR 0x31u
#define ALU_CMP 0x39u

#define GROUP_ADD 0u
#define GROUP_OR 1u
#define GROUP_AND 4u
#define GROUP_SUB 5u
#define GROUP_XOR 6u
#define GROUP_CMP 7u
#define GROUP_SHL 4u
#define GROUP_SHR 5u
#define GROUP_SAR 7u
#define GROUP_INC 0u
#define GROUP_DEC 1u
#define GROUP_NOT 2u

struct xpider_block {
    void *memory;
    size_t memory_size;
    size_t code_length;
    long instructions;
};

/* A counted byte buffer. Every writer checks the capacity and latches a
 * failure instead of writing past the end. */
struct emitter {
    unsigned char *code;
    size_t capacity;
    size_t size;
    int failed;
};

#define XPIDER_BLOCK_NO_MEMORY (-1)
#define XPIDER_BLOCK_BAD_OPERATION (-2)
#define XPIDER_BLOCK_OVERFLOW (-3)

static void *executable_memory(size_t size) {
#if defined(_WIN32)
    return VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE,
                        PAGE_EXECUTE_READWRITE);
#else
    void *block = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return block == MAP_FAILED ? NULL : block;
#endif
}

static void release_executable_memory(void *block, size_t size) {
#if defined(_WIN32)
    (void)size;
    VirtualFree(block, 0, MEM_RELEASE);
#else
    munmap(block, size);
#endif
}

static void emit_byte(struct emitter *e, unsigned value) {
    if (e->failed) return;
    if (e->size >= e->capacity) {
        e->failed = 1;
        return;
    }
    e->code[e->size++] = (unsigned char)value;
}

static void emit_u32(struct emitter *e, uint32_t value) {
    int shift;
    for (shift = 0; shift < 32; shift += 8)
        emit_byte(e, (value >> shift) & 0xFFu);
}

static void emit_u64(struct emitter *e, uint64_t value) {
    int shift;
    for (shift = 0; shift < 64; shift += 8)
        emit_byte(e, (unsigned)((value >> shift) & 0xFFu));
}

/* REX prefix. "wide" selects a 64-bit operand size; the three extension bits
 * widen the register fields. It is omitted when no bit is set, which is how a
 * 32-bit form stays short. */
static void emit_rex(struct emitter *e, int wide, int r, int x, int b) {
    unsigned value = 0x40u | (wide ? 8u : 0u) | (r ? 4u : 0u) |
                     (x ? 2u : 0u) | (b ? 1u : 0u);
    if (value != 0x40u) emit_byte(e, value);
}

/* mov dst, src, register to register. */
static void emit_mov_reg_reg(struct emitter *e, int wide, int dst, int src) {
    emit_rex(e, wide, src >> 3, 0, dst >> 3);
    emit_byte(e, 0x89);
    emit_byte(e, 0xC0u | ((unsigned)(src & 7) << 3) | (unsigned)(dst & 7));
}

/* mov reg, immediate. A 32-bit form zero-extends, like the guest's. */
static void emit_mov_immediate(struct emitter *e, int wide, int reg,
                               uint64_t value) {
    emit_rex(e, wide, 0, 0, reg >> 3);
    emit_byte(e, 0xB8u + (unsigned)(reg & 7));
    if (wide) emit_u64(e, value);
    else emit_u32(e, (uint32_t)value);
}

/* mov reg, [r8 + index*8]: one guest register. */
static void emit_load_guest(struct emitter *e, int wide, int reg,
                            unsigned index) {
    emit_rex(e, wide, reg >> 3, 0, 1);
    emit_byte(e, 0x8B);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3));
    emit_byte(e, (unsigned)(index * XPIDER_REGISTER_BYTES));
}

/* mov [r8 + index*8], reg: one guest register. */
static void emit_store_guest(struct emitter *e, int wide, int reg,
                             unsigned index) {
    emit_rex(e, wide, reg >> 3, 0, 1);
    emit_byte(e, 0x89);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3));
    emit_byte(e, (unsigned)(index * XPIDER_REGISTER_BYTES));
}

/* mov reg, [r9]: the guest flags word. */
static void emit_load_flags(struct emitter *e, int reg) {
    emit_rex(e, 0, reg >> 3, 0, 1);
    emit_byte(e, 0x8B);
    emit_byte(e, ((unsigned)(reg & 7) << 3) | 0x01u);
}

/* mov [r9], reg: the guest flags word. */
static void emit_store_flags(struct emitter *e, int reg) {
    emit_rex(e, 0, reg >> 3, 0, 1);
    emit_byte(e, 0x89);
    emit_byte(e, ((unsigned)(reg & 7) << 3) | 0x01u);
}

/* The register-to-register arithmetic forms: add, or, and, sub, xor, cmp. */
static void emit_alu_reg(struct emitter *e, int wide, unsigned opcode,
                         int dst, int src) {
    emit_rex(e, wide, src >> 3, 0, dst >> 3);
    emit_byte(e, opcode);
    emit_byte(e, 0xC0u | ((unsigned)(src & 7) << 3) | (unsigned)(dst & 7));
}

/* The immediate arithmetic forms, addressed by the digit of the group. */
static void emit_alu_immediate(struct emitter *e, int wide, unsigned group,
                               int dst, uint32_t value) {
    emit_rex(e, wide, 0, 0, dst >> 3);
    emit_byte(e, 0x81);
    emit_byte(e, 0xC0u | ((group & 7) << 3) | (unsigned)(dst & 7));
    emit_u32(e, value);
}

/* shr/sar/shl by a literal count. A count of zero leaves the flags alone,
 * which is what the guest does too. */
static void emit_shift_immediate(struct emitter *e, int wide, unsigned group,
                                 int dst, unsigned count) {
    emit_rex(e, wide, 0, 0, dst >> 3);
    emit_byte(e, 0xC1);
    emit_byte(e, 0xC0u | ((group & 7) << 3) | (unsigned)(dst & 7));
    emit_byte(e, count & 0xFFu);
}

/* inc, dec and not: one operand, one group digit each. inc and dec live in
 * the FF group, which leaves the carry flag alone; not is the F7 group, which
 * leaves every flag alone. */
static void emit_unary(struct emitter *e, int wide, unsigned group, int dst) {
    emit_rex(e, wide, 0, 0, dst >> 3);
    emit_byte(e, group == GROUP_NOT ? 0xF7 : 0xFF);
    emit_byte(e, 0xC0u | ((group & 7) << 3) | (unsigned)(dst & 7));
}

/* The five flags, guest and host positions.
 *
 *   flag  guest bit  host bit  shift in  shift out
 *   CF    0          0         0         0
 *   PF    1          2         1         1
 *   ZF    2          6         4         4
 *   SF    3          7         4         4
 *   OF    4          11        7         7
 *
 * ZF and SF are adjacent in both words, so one mask moves both.
 */
#define GUEST_CF 0x01u
#define GUEST_PF 0x02u
#define GUEST_ZS 0x0Cu
#define GUEST_OF 0x10u
#define HOST_CF 0x01u
#define HOST_PF 0x04u
#define HOST_ZS 0xC0u
#define HOST_OF 0x800u
#define HOST_FLAG_BIT1 0x02u /* reserved, always set in RFLAGS */

/* A shift leaves the overflow flag alone unless the count is one, and the
 * guest keeps it that way, so the emitter stashes it in RDX around the shift
 * and puts it back without disturbing the carry, zero, sign and parity flags
 * the shift did define. */
static void emit_keep_overflow(struct emitter *e) {
    emit_byte(e, 0x9C);   /* pushfq */
    emit_byte(e, 0x5A);   /* pop rdx */
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, HOST_OF);
}

static void emit_restore_overflow(struct emitter *e) {
    emit_byte(e, 0x9C);   /* pushfq */
    emit_byte(e, 0x59);   /* pop rcx */
    emit_alu_immediate(e, 0, GROUP_AND, HOST_OPERAND, ~HOST_OF);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_byte(e, 0x51);   /* push rcx */
    emit_byte(e, 0x9D);   /* popfq */
}

/* Save the caller's RFLAGS, then load the guest's five flags into the host's
 * positions. The result is built in RCX and installed with popfq. */
static void emit_flags_in(struct emitter *e) {
    emit_byte(e, 0x9C);                              /* pushfq */
    emit_load_flags(e, HOST_ACC);                    /* mov eax, [r9] */
    emit_mov_reg_reg(e, 0, HOST_OPERAND, HOST_ACC);  /* mov ecx, eax */
    emit_alu_immediate(e, 0, GROUP_AND, HOST_OPERAND, GUEST_CF);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, GUEST_PF);
    emit_shift_immediate(e, 0, GROUP_SHL, HOST_SCRATCH, 1);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, GUEST_ZS);
    emit_shift_immediate(e, 0, GROUP_SHL, HOST_SCRATCH, 4);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, GUEST_OF);
    emit_shift_immediate(e, 0, GROUP_SHL, HOST_SCRATCH, 7);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_alu_immediate(e, 0, GROUP_OR, HOST_OPERAND, HOST_FLAG_BIT1);
    emit_byte(e, 0x51);                              /* push rcx */
    emit_byte(e, 0x9D);                              /* popfq */
}

/* The reverse translation, then the caller's flags back and the return. RAX
 * ends up holding the number of operations because the translation uses it. */
static void emit_flags_out(struct emitter *e, long retired) {
    emit_byte(e, 0x9C);                              /* pushfq */
    emit_byte(e, 0x58);                              /* pop rax */
    emit_mov_reg_reg(e, 0, HOST_OPERAND, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_OPERAND, HOST_CF);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, HOST_PF);
    emit_shift_immediate(e, 0, GROUP_SHR, HOST_SCRATCH, 1);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, HOST_ZS);
    emit_shift_immediate(e, 0, GROUP_SHR, HOST_SCRATCH, 4);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_mov_reg_reg(e, 0, HOST_SCRATCH, HOST_ACC);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, HOST_OF);
    emit_shift_immediate(e, 0, GROUP_SHR, HOST_SCRATCH, 7);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_store_flags(e, HOST_OPERAND);               /* mov [r9], ecx */
    emit_byte(e, 0x9D);                              /* popfq */
    emit_mov_immediate(e, 0, HOST_ACC, (uint64_t)retired);
    emit_byte(e, 0xC3);                              /* ret */
}

/* The entry: take the two arguments into the pair the encoder uses. */
static void emit_prologue(struct emitter *e) {
#if defined(_WIN32)
    emit_mov_reg_reg(e, 1, HOST_REGS, 1);   /* mov r8, rcx */
    emit_mov_reg_reg(e, 1, HOST_FLAGS, 2);  /* mov r9, rdx */
#else
    emit_mov_reg_reg(e, 1, HOST_REGS, 7);   /* mov r8, rdi */
    emit_mov_reg_reg(e, 1, HOST_FLAGS, 6);  /* mov r9, rsi */
#endif
    emit_flags_in(e);
}

/* One operation: load the destination, apply, store it back unless the
 * operation only sets flags. Returns 0 for an operation the emitter does not
 * cover, which leaves the block on the interpreter.
 *
 * The operand size picks the width of the load and of the arithmetic, and the
 * store is always 64 bits. A 32-bit load, and any 32-bit arithmetic result,
 * leave the upper half of the host register cleared: that is the guest's rule
 * that a 32-bit write zeroes the upper half, so storing the whole host
 * register writes the guest's result and never a stale upper half. */
static int emit_operation(struct emitter *e, const uint64_t *op) {
    unsigned id = (unsigned)(op[0] & 0xFFu);
    int wide = (op[0] & OP_WIDTH_32) == 0;
    unsigned dst = (unsigned)op[1];
    unsigned src = (unsigned)op[2];
    uint64_t imm = op[3];
    unsigned alu_opcode = 0;
    unsigned shift_group = 0;
    unsigned unary_group = 0;
    int has_shift = 0, has_unary = 0;
    int from_register, writes = 1;
    if (dst >= 16) return 0;

    if (id == OP_MOV_IMM || id == OP_MOV_REG) {
        if (id == OP_MOV_REG) {
            if (src >= 16) return 0;
            emit_load_guest(e, wide, HOST_ACC, src);
        } else {
            emit_mov_immediate(e, wide, HOST_ACC, imm);
        }
        emit_store_guest(e, 1, HOST_ACC, dst);
        return 1;
    }

    switch (id) {
    case OP_ADD_IMM: case OP_ADD_REG: alu_opcode = ALU_ADD; break;
    case OP_SUB_IMM: case OP_SUB_REG: alu_opcode = ALU_SUB; break;
    case OP_AND_IMM: case OP_AND_REG: alu_opcode = ALU_AND; break;
    case OP_OR_IMM: case OP_OR_REG: alu_opcode = ALU_OR; break;
    case OP_XOR_IMM: case OP_XOR_REG: alu_opcode = ALU_XOR; break;
    case OP_CMP_IMM: case OP_CMP_REG: alu_opcode = ALU_CMP; writes = 0; break;
    case OP_SHL_IMM: shift_group = GROUP_SHL; has_shift = 1; break;
    case OP_SHR_IMM: shift_group = GROUP_SHR; has_shift = 1; break;
    case OP_SAR_IMM: shift_group = GROUP_SAR; has_shift = 1; break;
    case OP_INC: unary_group = GROUP_INC; has_unary = 1; break;
    case OP_DEC: unary_group = GROUP_DEC; has_unary = 1; break;
    case OP_NOT: unary_group = GROUP_NOT; has_unary = 1; break;
    default: break;
    }
    if (alu_opcode != 0) {
        from_register = id == OP_ADD_REG || id == OP_SUB_REG ||
                        id == OP_AND_REG || id == OP_OR_REG ||
                        id == OP_XOR_REG || id == OP_CMP_REG;
        emit_load_guest(e, wide, HOST_ACC, dst);
        if (from_register) {
            if (src >= 16) return 0;
            emit_load_guest(e, wide, HOST_OPERAND, src);
        } else {
            emit_mov_immediate(e, wide, HOST_OPERAND, imm);
        }
        emit_alu_reg(e, wide, alu_opcode, HOST_ACC, HOST_OPERAND);
        if (writes) emit_store_guest(e, 1, HOST_ACC, dst);
        return 1;
    }
    if (has_shift) {
        unsigned count = (unsigned)imm & (wide ? 0x3Fu : 0x1Fu);
        int keep_overflow = count != 0 && count != 1;
        emit_load_guest(e, wide, HOST_ACC, dst);
        if (keep_overflow) emit_keep_overflow(e);
        emit_shift_immediate(e, wide, shift_group, HOST_ACC, count);
        if (keep_overflow) emit_restore_overflow(e);
        emit_store_guest(e, 1, HOST_ACC, dst);
        return 1;
    }
    if (has_unary) {
        emit_load_guest(e, wide, HOST_ACC, dst);
        emit_unary(e, wide, unary_group, HOST_ACC);
        emit_store_guest(e, 1, HOST_ACC, dst);
        return 1;
    }
    return 0;
}

xpider_block *xpider_block_create(void) {
    return (xpider_block *)calloc(1, sizeof(xpider_block));
}

void xpider_block_destroy(xpider_block *block) {
    if (block == NULL) return;
    if (block->memory != NULL)
        release_executable_memory(block->memory, block->memory_size);
    free(block);
}

size_t xpider_block_code_size(const xpider_block *block) {
    return block == NULL ? 0 : block->code_length;
}

long xpider_block_instructions(const xpider_block *block) {
    return block == NULL ? 0 : block->instructions;
}

/* Compile: allocate, emit the entry, every operation and the exit. A block that
 * names an operation the emitter does not cover, or a register outside the
 * file, is refused as a whole so the caller keeps it on the interpreter; there
 * is no half-compiled block to reason about. */
long xpider_block_compile(xpider_block *block, const uint64_t *ops,
                          size_t count) {
    struct emitter e;
    size_t capacity, index;
    int status = 0;
    if (block == NULL || ops == NULL || count == 0)
        return XPIDER_BLOCK_BAD_OPERATION;
    if (block->memory != NULL) {
        release_executable_memory(block->memory, block->memory_size);
        block->memory = NULL;
        block->memory_size = 0;
        block->code_length = 0;
        block->instructions = 0;
    }
    /* The longest operation is a 64-bit immediate move plus two register
     * accesses and a store, so forty bytes each leaves room to spare. */
    capacity = 4096 + count * 40;
    e.code = (unsigned char *)executable_memory(capacity);
    if (e.code == NULL) return XPIDER_BLOCK_NO_MEMORY;
    e.capacity = capacity;
    e.size = 0;
    e.failed = 0;
    emit_prologue(&e);
    for (index = 0; index < count; index++) {
        if (!emit_operation(&e, ops + index * 4)) {
            status = XPIDER_BLOCK_BAD_OPERATION;
            break;
        }
    }
    if (status == 0) emit_flags_out(&e, (long)count);
    if (status == 0 && e.failed) status = XPIDER_BLOCK_OVERFLOW;
    if (status != 0) {
        release_executable_memory(e.code, capacity);
        return status;
    }
    block->memory = e.code;
    block->memory_size = capacity;
    block->code_length = e.size;
    block->instructions = (long)count;
    return (long)count;
}

/* A block takes the register file and the flags word, both of which belong to
 * the core. The core hands them out so this module never needs to know the
 * layout of its state. */
typedef long (*xpider_block_function)(uint64_t *registers, unsigned *flags);

long xpider_block_run(xpider_cpu *cpu, const xpider_block *block) {
    xpider_block_function function;
    if (cpu == NULL || block == NULL || block->memory == NULL) return -1;
    function = (xpider_block_function)block->memory;
    return function(xpider_register_file(cpu), xpider_flags_word(cpu));
}

#define XPIDER_CODEGEN_OK 1
#define XPIDER_CODEGEN_NO_MEMORY 0
#define XPIDER_CODEGEN_BAD_EMIT (-1)
#define XPIDER_CODEGEN_WRONG_RESULT (-2)

/* The guest flag bits, as a block sees them. */
#define CHECK_ZF 0x04u
#define CHECK_PF 0x02u

/* The self-check emits a three-operation block, runs it and verifies the
 * register it writes and the flags it leaves behind. It exists so that a
 * platform where executable memory is unavailable, or where the calling
 * convention of the emitted code is wrong, fails loudly at startup instead of
 * at the first compiled block. */
int xpider_codegen_selfcheck(void) {
    uint64_t registers[16];
    unsigned flags = 0;
    xpider_block *block;
    long retired;
    int status = XPIDER_CODEGEN_OK;
    /* 38 + 2 = 40, then cmp 40, 40: equal, and 40 has even parity. */
    const uint64_t ops[] = {
        OP_MOV_IMM, 0, 0, 38,
        OP_ADD_IMM, 0, 0, 2,
        OP_CMP_IMM, 0, 0, 40,
    };
    block = xpider_block_create();
    if (block == NULL) return XPIDER_CODEGEN_BAD_EMIT;
    if (xpider_block_compile(block, ops, 3) != 3) {
        xpider_block_destroy(block);
        return XPIDER_CODEGEN_BAD_EMIT;
    }
    memset(registers, 0, sizeof registers);
    retired = ((xpider_block_function)block->memory)(registers, &flags);
    xpider_block_destroy(block);
    if (registers[0] != 40 || retired != 3) status = XPIDER_CODEGEN_WRONG_RESULT;
    if (flags != (CHECK_ZF | CHECK_PF)) status = XPIDER_CODEGEN_WRONG_RESULT;
    return status;
}
