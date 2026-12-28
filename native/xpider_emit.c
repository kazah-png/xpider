/* Code generation: blocks of guest operations, emitted as host code.
 *
 * This module owns the pieces that are risky to get wrong: executable memory,
 * the calling convention between the emulator and the code it runs, and the
 * handover of flags and faults. The rest of the emitter is written against
 * them.
 *
 * A block is a list of operations over the guest register file and the guest
 * address space. The emitted function loads the operands it needs, works in
 * host registers, writes the results back, and returns the number of
 * operations it retired. Guest registers never alias host registers.
 *
 * Memory is reached only through the core's checked accessors: the block
 * computes the address, calls the core, and leaves the fault to it. When an
 * access fails, the block stops at that operation and returns the count of the
 * ones before it, which is what the interpreter does and what RIP-on-the-
 * instruction needs.
 *
 * Flags cross the boundary explicitly. The guest keeps five flags in one word
 * (CF, PF, ZF and SF at bits 0..3, OF at bit 4); the host keeps the same five
 * at different positions. A block saves the host flags with pushfq, loads the
 * guest's, runs, translates back and restores with popfq, so a compiled block
 * is invisible to its caller.
 *
 * The emitted code keeps three pointers in callee-saved registers, because a
 * memory operation calls into the core and a call may clobber the volatile
 * ones:
 *
 *   RBX  the guest register file      R12  the core itself
 *   R13  the guest flags word         RBP  the number retired
 *   R14  the address being built      R15  the guest flags across a call
 *
 * RAX, RCX, RDX and R8..R11 are the scratch and argument registers. Nothing
 * here touches the floating-point or vector state.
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

/* Host registers. The three pointers and the counter are callee-saved so they
 * survive a call into the core; the scratch ones are volatile. */
#define HOST_REGISTERS 3   /* RBX: the guest register file */
#define HOST_CORE 12       /* R12: the xpider_cpu */
#define HOST_FLAGS 13      /* R13: the guest flags word */
#define HOST_RETIRED 5     /* RBP: operations retired so far */
#define HOST_ADDRESS 14    /* R14: the address being built */
#define HOST_SAVED_FLAGS 15 /* R15: the guest flags across a call */
#define HOST_ACC 0         /* RAX: accumulator and scratch */
#define HOST_OPERAND 1     /* RCX: second operand and argument */
#define HOST_SCRATCH 2     /* RDX: flag translation and argument */

/* Both x86-64 ABIs enter with RSP == 8 modulo 16. The six saved
 * registers use 48 bytes; reserve 72 to align RSP before each C call,
 * including Windows shadow space and the private frame slots. */
#define FRAME_BYTES 72
#define FRAME_VALUE 32     /* [rsp + 32] holds the value an accessor loaded */
#define FRAME_CALLER_FLAGS 40 /* [rsp + 40] holds the caller's RFLAGS */
#define FRAME_RIP_POINTER 48  /* [rsp + 48] holds where the next address goes */

/* One operation is five words: the operation, the destination register, the
 * base register, the immediate, and the address. The address word is read only
 * by the memory operations: it carries the index register (bits 0-3), the
 * scale as a shift (bits 4-5) and the bits that say no base or no index is
 * present. */
#define OP_WORDS 5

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
#define OP_LOAD 21u
#define OP_STORE 22u
#define OP_LEA 23u
#define OP_JCC 27u
#define OP_JMP 28u
#define OP_IMUL_REG 29u
#define OP_IMUL_IMM 30u
#define OP_LOAD_EXTEND 31u
#define OP_EXTEND_REG 32u
#define OP_GROUP3_REG 33u
#define OP_ALU_MEM 34u
#define OP_BSWAP 35u
#define OP_CMP_MEM_IMM 36u
#define OP_CMOV_REG 37u
#define OP_SET_REG 38u
#define OP_TEST_MEM_IMM 39u
#define OP_TEST_IMM 40u
#define OP_CALL_REL 41u
#define OP_RET_NEAR 42u
#define OP_ADD_MEM_IMM 43u
#define OP_INCDEC_MEM 44u
#define OP_XMM_MOVE_REG 45u
#define OP_XMM_LOAD 46u
#define OP_XMM_STORE 47u
#define OP_XMM_ALU_REG 48u
#define OP_XMM_ALU_MEM 49u
#define OP_XMM_SHIFT 50u
#define OP_XMM_SHUFFLE_REG 51u
#define OP_XMM_SHUFFLE_MEM 52u
#define OP_XMM_PACK_REG 53u
#define OP_XMM_PACK_MEM 54u
#define OP_XMM_UNPACK_REG 55u
#define OP_XMM_UNPACK_MEM 56u
#define OP_XMM_INSERT_WORD_REG 57u
#define OP_XMM_INSERT_WORD_MEM 58u
#define OP_XMM_EXTRACT_WORD 59u
#define OP_XMM_BYTE_MASK 60u
#define OP_XMM_DWORD_MASK 61u
#define OP_XMM_QWORD_MASK 62u
#define OP_XMM_FP_SHUFFLE_REG 63u
#define OP_XMM_FP_SHUFFLE_MEM 64u
#define OP_XMM_HALF_REG 65u
#define OP_XMM_HALF_LOAD 66u
#define OP_XMM_HALF_STORE 67u
#define OP_XMM_DUP_REG 68u
#define OP_XMM_DUP_MEM 69u
#define OP_XMM_PTEST_REG 70u
#define OP_XMM_PTEST_MEM 71u
#define OP_XMM_BLEND_REG 72u
#define OP_XMM_BLEND_MEM 73u
#define OP_XMM_ALIGNR_REG 74u
#define OP_XMM_ALIGNR_MEM 75u
#define OP_NOP 24u
#define OP_TEST_REG 25u
#define OP_STORE_IMM 26u

/* The address word of an operation: the index register, its scale as a shift
 * of zero to three, and the bits that say a base or an index is absent. */
#define ADDR_INDEX_MASK 0x0Fu
#define ADDR_SCALE_SHIFT 4
#define ADDR_SCALE_MASK 0x03u
#define ADDR_NO_INDEX 0x100u
#define ADDR_NO_BASE 0x200u
#define ADDR_WIDTH_SHIFT 10
#define ADDR_WIDTH_MASK 0x03u
#define ADDR_SIGN 0x1000u
#define ADDR_ALIGNED 0x4000u /* a 16-byte aligned vector access */
#define ADDR_BYTE 0x2000u   /* a one-byte access, which the width bits cannot say */
#define ADDR_KIND_SHIFT 16  /* which arithmetic operation the memory form runs */

/* Opcode and /digit for the forms the encoder shares. */
#define ALU_ADD 0x01u
#define ALU_OR 0x09u
#define ALU_AND 0x21u
#define ALU_SUB 0x29u
#define ALU_XOR 0x31u
#define ALU_CMP 0x39u
#define ALU_TEST 0x85u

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

struct xpider_block {
    void *memory;
    size_t memory_size;
    size_t code_length;
    long instructions;
    uint64_t guest_start;   /* where the block starts in the guest */
    size_t guest_bytes;     /* how many of its bytes it covers */
    int writes_rip;         /* its last operation is a branch */
};

/* A counted byte buffer. Every writer checks the capacity and latches a
 * failure instead of writing past the end. The patch list holds the spots
 * where a memory operation jumps to the exit, which is only at a known offset
 * once the exit has been emitted. */
struct emitter {
    unsigned char *code;
    size_t capacity;
    size_t size;
    int failed;
    size_t *patches;
    size_t patch_count;
    size_t patch_capacity;
    size_t window_offset;
    size_t writes_offset;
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

/* The base+offset form of a load or a store, for the register file and the
 * flags word: mod = 01, so one displacement byte. */
static void emit_load_at(struct emitter *e, int wide, int reg, int base,
                         unsigned displacement) {
    emit_rex(e, wide, reg >> 3, 0, base >> 3);
    emit_byte(e, 0x8B);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3) | (unsigned)(base & 7));
    emit_byte(e, displacement & 0xFFu);
}

static void emit_store_at(struct emitter *e, int wide, int reg, int base,
                          unsigned displacement) {
    emit_rex(e, wide, reg >> 3, 0, base >> 3);
    emit_byte(e, 0x89);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3) | (unsigned)(base & 7));
    emit_byte(e, displacement & 0xFFu);
}

/* One guest register. */
static void emit_load_guest(struct emitter *e, int wide, int reg,
                            unsigned index) {
    emit_load_at(e, wide, reg, HOST_REGISTERS, index * 8);
}

static void emit_store_guest(struct emitter *e, int wide, int reg,
                             unsigned index) {
    emit_store_at(e, wide, reg, HOST_REGISTERS, index * 8);
}

/* The guest flags word. */
static void emit_load_flags(struct emitter *e, int reg) {
    emit_load_at(e, 0, reg, HOST_FLAGS, 0);
}

static void emit_store_flags(struct emitter *e, int reg) {
    emit_store_at(e, 0, reg, HOST_FLAGS, 0);
}

/* lea reg, [base + index*2^scale + displacement]. LEA does not touch the flags,
 * which matters because the host flags register holds the guest's. */
static void emit_lea(struct emitter *e, int reg, int base, int index,
                     unsigned scale, int32_t displacement, int has_index) {
    emit_rex(e, 1, reg >> 3, has_index ? (index >> 3) : 0, base >> 3);
    emit_byte(e, 0x8D);
    if (has_index) {
        emit_byte(e, 0x80u | ((unsigned)(reg & 7) << 3) | 4u);
        emit_byte(e, (unsigned)((scale & 3u) << 6) |
                     ((unsigned)(index & 7) << 3) | (unsigned)(base & 7));
    } else {
        emit_byte(e, 0x80u | ((unsigned)(reg & 7) << 3) |
                     (unsigned)(base & 7));
    }
    emit_u32(e, (uint32_t)displacement);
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

/* mov rcx, [rsp + slot] ; mov [rcx], rax: the address of the next guest
 * instruction, which only a block that ends in a branch writes. */
static void emit_store_next_rip(struct emitter *e) {
    emit_byte(e, 0x48); emit_byte(e, 0x8B);
    emit_byte(e, 0x4C); emit_byte(e, 0x24);
    emit_byte(e, FRAME_RIP_POINTER);
    emit_byte(e, 0x48); emit_byte(e, 0x89); emit_byte(e, 0x01);
}

/* ------------------------------------------------------------ widening
 *
 * The guest spends a lot of its time widening a byte or a word into a
 * register, and a third of the instructions it executes are one of these. Two
 * operations cover them: one that widens a register, and one that reads a
 * narrow value from memory and widens it on the way in.
 */
static unsigned address_width(const uint64_t *op) {
    static const unsigned widths[4] = { 8u, 16u, 32u, 64u };
    return widths[((unsigned)op[4] >> ADDR_WIDTH_SHIFT) & ADDR_WIDTH_MASK];
}

static int address_signed(const uint64_t *op) {
    return ((unsigned)op[4] & ADDR_SIGN) != 0;
}

/* movzx dst, r/m8 is 0F B6, movzx dst, r/m16 is 0F B7, and the signed forms
 * are 0F BE and 0F BF; a 32-bit source widens with movsxd, or with a plain
 * move when the sign does not matter. */
static void emit_widen_reg(struct emitter *e, int dst, int src, unsigned width,
                           int sign) {
    if (sign) emit_rex(e, 1, dst >> 3, 0, src >> 3);
    else if (dst >= 8 || src >= 8) emit_rex(e, 0, dst >> 3, 0, src >> 3);
    if (width == 8u) {
        emit_byte(e, 0x0F);
        emit_byte(e, sign ? 0xBE : 0xB6);
    } else if (width == 16u) {
        emit_byte(e, 0x0F);
        emit_byte(e, sign ? 0xBF : 0xB7);
    } else {
        emit_byte(e, sign ? 0x63 : 0x89);
    }
    emit_byte(e, 0xC0u | ((unsigned)(dst & 7) << 3) | (unsigned)(src & 7));
}

/* The same widening straight from the host byte the address points at, which
 * is what the inlined memory path does. The result lands in RCX. */
static void emit_widen_through(struct emitter *e, int reg, unsigned width,
                               int sign) {
    if (sign) emit_rex(e, 1, 0, 0, reg >> 3);
    else if (reg >= 8) emit_rex(e, 0, 0, 0, reg >> 3);
    if (width == 8u) {
        emit_byte(e, 0x0F);
        emit_byte(e, sign ? 0xBE : 0xB6);
    } else if (width == 16u) {
        emit_byte(e, 0x0F);
        emit_byte(e, sign ? 0xBF : 0xB7);
    } else {
        emit_byte(e, sign ? 0x63 : 0x8B);
    }
    emit_byte(e, (unsigned)(reg & 7) << 3);
}

/* imul leaves the carry and overflow flags meaningful and the sign, zero and
 * parity flags undefined. The guest keeps the ones it had before the
 * instruction, which is what the core does, so the emitted sequence takes two
 * of them from after the multiply and three from before it. The caller pushes
 * the before-image with pushfq. */
static void emit_imul_flags(struct emitter *e) {
    emit_byte(e, 0x9C);                                  /* pushfq */
    emit_byte(e, 0x5A);                                  /* pop rdx: after */
    emit_byte(e, 0x59);                                  /* pop rcx: before */
    emit_alu_immediate(e, 0, GROUP_AND, HOST_SCRATCH, HOST_CF | HOST_OF);
    emit_alu_immediate(e, 0, GROUP_AND, HOST_OPERAND, HOST_PF | HOST_ZS);
    emit_alu_reg(e, 0, ALU_OR, HOST_OPERAND, HOST_SCRATCH);
    emit_alu_immediate(e, 0, GROUP_OR, HOST_OPERAND, HOST_FLAG_BIT1);
    emit_byte(e, 0x51);                                  /* push rcx */
    emit_byte(e, 0x9D);                                  /* popfq */
}

/* imul dst, src, in the operand size the operation asks for. */
static void emit_imul(struct emitter *e, int wide, int dst, int src) {
    emit_rex(e, wide, dst >> 3, 0, src >> 3);
    emit_byte(e, 0x0F);
    emit_byte(e, 0xAF);
    emit_byte(e, 0xC0u | ((unsigned)(dst & 7) << 3) | (unsigned)(src & 7));
}

/* Raise the core's store counter from the inlined path, so the caller knows
 * that the memory it mirrors has moved. Three instructions and no flags: a
 * mov, a lea, and the store back. */
static void emit_note_write(struct emitter *e, size_t writes_offset) {
    emit_byte(e, 0x4D); emit_byte(e, 0x8B);      /* mov r11, [r12 + offset] */
    emit_byte(e, 0x9C); emit_byte(e, 0x24);
    emit_u32(e, (uint32_t)writes_offset);
    emit_byte(e, 0x4D); emit_byte(e, 0x8D);      /* lea r11, [r11 + 1] */
    emit_byte(e, 0x5B); emit_byte(e, 0x01);
    emit_byte(e, 0x4D); emit_byte(e, 0x89);      /* mov [r12 + offset], r11 */
    emit_byte(e, 0x9C); emit_byte(e, 0x24);
    emit_u32(e, (uint32_t)writes_offset);
}

/* lea rbp, [rbp + 1]: count one more retired operation without touching the
 * flags the guest is carrying. */
static void emit_count_one(struct emitter *e) {
    emit_byte(e, 0x48);
    emit_byte(e, 0x8D);
    emit_byte(e, 0x6D);
    emit_byte(e, 0x01);
}

/* Save the caller's RFLAGS, then load the guest's five flags into the host's
 * positions. The result is built in RCX and installed with popfq. */
/* Read the guest's flags word and install it. Used at the entry, and again
 * after a call that changed them, which is what the multiply and divide forms
 * do: they set the carry and overflow flags themselves. */
static void emit_flags_from_core(struct emitter *e, int preserve_carry) {
    emit_load_flags(e, HOST_ACC);                    /* mov eax, [r13] */
    /* CF occupies the same bit in the core word and in saved host RFLAGS.
     * After INC/DEC take the live carry from the previous block operation. */
    emit_mov_reg_reg(e, 0, HOST_OPERAND, preserve_carry ? HOST_SAVED_FLAGS : HOST_ACC);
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

static void emit_flags_in(struct emitter *e) {
    /* The caller's RFLAGS go into the frame rather than onto the stack, so the
     * restore cannot depend on where the stack pointer is by then. */
    emit_byte(e, 0x9C);                              /* pushfq */
    emit_byte(e, 0x58);                              /* pop rax */
    emit_byte(e, 0x48); emit_byte(e, 0x89);
    emit_byte(e, 0x44); emit_byte(e, 0x24);
    emit_byte(e, FRAME_CALLER_FLAGS);                /* mov [rsp+40], rax */
    emit_flags_from_core(e, 0);
}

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

/* The reverse translation, then the caller's flags back, the frame down and the
 * return. The retired count comes from RBP, so a block that stopped early
 * reports what it actually did. */
static void emit_epilogue(struct emitter *e) {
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
    emit_store_flags(e, HOST_OPERAND);               /* mov [r13], ecx */
    emit_byte(e, 0x48); emit_byte(e, 0x8B);
    emit_byte(e, 0x44); emit_byte(e, 0x24);
    emit_byte(e, FRAME_CALLER_FLAGS);                /* mov rax, [rsp+40] */
    emit_byte(e, 0x50);                              /* push rax */
    emit_byte(e, 0x9D);                              /* popfq */
    emit_mov_reg_reg(e, 1, HOST_ACC, HOST_RETIRED);  /* mov rax, rbp */
    emit_alu_immediate(e, 1, GROUP_ADD, 4, FRAME_BYTES); /* add rsp, frame */
    emit_byte(e, 0x41); emit_byte(e, 0x5F);          /* pop r15 */
    emit_byte(e, 0x41); emit_byte(e, 0x5E);          /* pop r14 */
    emit_byte(e, 0x41); emit_byte(e, 0x5D);          /* pop r13 */
    emit_byte(e, 0x41); emit_byte(e, 0x5C);          /* pop r12 */
    emit_byte(e, 0x5D);                              /* pop rbp */
    emit_byte(e, 0x5B);                              /* pop rbx */
    emit_byte(e, 0xC3);                              /* ret */
}

/* The entry: take the three arguments into the registers the encoder uses, set
 * up the frame, and install the guest's flags. */
static void emit_prologue(struct emitter *e) {
    emit_byte(e, 0x53);                              /* push rbx */
    emit_byte(e, 0x55);                              /* push rbp */
    emit_byte(e, 0x41); emit_byte(e, 0x54);          /* push r12 */
    emit_byte(e, 0x41); emit_byte(e, 0x55);          /* push r13 */
    emit_byte(e, 0x41); emit_byte(e, 0x56);          /* push r14 */
    emit_byte(e, 0x41); emit_byte(e, 0x57);          /* push r15 */
    /* sub rsp, FRAME_BYTES: align the stack for C calls and reserve slots. */
    emit_byte(e, 0x48); emit_byte(e, 0x83); emit_byte(e, 0xEC);
    emit_byte(e, FRAME_BYTES);
#if defined(_WIN32)
    emit_mov_reg_reg(e, 1, HOST_REGISTERS, 2);  /* mov rbx, rdx */
    emit_mov_reg_reg(e, 1, HOST_CORE, 1);       /* mov r12, rcx */
    emit_mov_reg_reg(e, 1, HOST_FLAGS, 8);      /* mov r13, r8 */
    /* The fourth argument, where the next address goes, stays in the frame:
     * only a block that ends in a branch reads it. */
    emit_byte(e, 0x4C); emit_byte(e, 0x89);
    emit_byte(e, 0x4C); emit_byte(e, 0x24);
    emit_byte(e, FRAME_RIP_POINTER);            /* mov [rsp+48], r9 */
#else
    emit_mov_reg_reg(e, 1, HOST_REGISTERS, 6);  /* mov rbx, rsi */
    emit_mov_reg_reg(e, 1, HOST_CORE, 7);       /* mov r12, rdi */
    emit_mov_reg_reg(e, 1, HOST_FLAGS, 2);      /* mov r13, rdx */
    emit_byte(e, 0x48); emit_byte(e, 0x89);
    emit_byte(e, 0x4C); emit_byte(e, 0x24);
    emit_byte(e, FRAME_RIP_POINTER);            /* mov [rsp+48], rcx */
#endif
    emit_byte(e, 0x31); emit_byte(e, 0xED);      /* xor ebp, ebp */
    emit_flags_in(e);
}

/* Call into the core. The call is absolute because the library and the emitted
 * pages can sit far apart, and RAX is the one argument register no convention
 * here uses. */
static void emit_call(struct emitter *e, const void *target) {
    emit_mov_immediate(e, 1, HOST_ACC, (uint64_t)(uintptr_t)target);
    emit_byte(e, 0xFF);
    emit_byte(e, 0xD0);                              /* call rax */
}

/* The frame slot an accessor writes a loaded value into. */
static void emit_lea_frame_value(struct emitter *e, int reg) {
    emit_rex(e, 1, reg >> 3, 0, 0);
    emit_byte(e, 0x8D);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3) | 4u);
    emit_byte(e, 0x24);
    emit_byte(e, FRAME_VALUE);
}

static void emit_load_frame_value(struct emitter *e, int reg) {
    emit_rex(e, 1, reg >> 3, 0, 0);
    emit_byte(e, 0x8B);
    emit_byte(e, 0x40u | ((unsigned)(reg & 7) << 3) | 4u);
    emit_byte(e, 0x24);
    emit_byte(e, FRAME_VALUE);
}

/* The guest flags go to R15 while a call is in flight: the call clobbers the
 * host flags, and a load or a store does not change the guest's. */
static void emit_save_flags_for_call(struct emitter *e) {
    emit_byte(e, 0x9C);                     /* pushfq */
    emit_byte(e, 0x41); emit_byte(e, 0x5F); /* pop r15 */
}

static void emit_restore_flags_after_call(struct emitter *e) {
    emit_byte(e, 0x41); emit_byte(e, 0x57); /* push r15 */
    emit_byte(e, 0x9D);                     /* popfq */
}

/* The address of an operation into R14, without touching the flags: LEA does
 * the base, index, scale and displacement in one instruction. Returns 0 when
 * the operation names a register outside the file. */
static int emit_address(struct emitter *e, const uint64_t *op) {
    unsigned address = (unsigned)op[4];
    unsigned base = (unsigned)op[2];
    unsigned index = address & ADDR_INDEX_MASK;
    unsigned scale = (address >> ADDR_SCALE_SHIFT) & ADDR_SCALE_MASK;
    int has_base = (address & ADDR_NO_BASE) == 0;
    int has_index = (address & ADDR_NO_INDEX) == 0;
    int32_t displacement = (int32_t)(uint32_t)op[3];
    if (has_base && base >= 16) return 0;
    if (has_index && index >= 16) return 0;
    if (!has_base && !has_index) {
        /* An absolute address, which a decoder can also produce for a
         * RIP-relative operand once it knows where the instruction sits. */
        emit_mov_immediate(e, 1, HOST_ADDRESS, (uint64_t)op[3]);
        return 1;
    }
    if (has_base) emit_load_guest(e, 1, HOST_ADDRESS, base);
    if (!has_index) {
        emit_lea(e, HOST_ADDRESS, HOST_ADDRESS, 0, 0, displacement, 0);
        return 1;
    }
    emit_load_guest(e, 1, HOST_ACC, index);
    emit_lea(e, HOST_ADDRESS, HOST_ADDRESS, HOST_ACC, scale, displacement, 1);
    return 1;
}

/* The call, the branch and the two flag restores. On a fault the block jumps
 * to the exit with the count of the operations before this one, so the core
 * finds the fault it recorded and RIP where the interpreter would leave it. */
static void emit_access_check(struct emitter *e) {
    emit_byte(e, 0x85); emit_byte(e, 0xC0); /* test eax, eax */
    emit_byte(e, 0x75); emit_byte(e, 0x08); /* jnz over the fault path */
    emit_byte(e, 0x41); emit_byte(e, 0x57); /* push r15 */
    emit_byte(e, 0x9D);                     /* popfq */
    emit_byte(e, 0xE9);                     /* jmp exit, patched later */
}

static void emit_read_arguments(struct emitter *e, unsigned bits) {
#if defined(_WIN32)
    emit_mov_reg_reg(e, 1, 1, HOST_CORE);       /* mov rcx, r12 */
    emit_mov_reg_reg(e, 1, 2, HOST_ADDRESS);    /* mov rdx, r14 */
    emit_mov_immediate(e, 0, 8, bits);          /* mov r8d, bits */
    emit_lea_frame_value(e, 9);                 /* lea r9, [rsp+slot] */
#else
    emit_mov_reg_reg(e, 1, 7, HOST_CORE);       /* mov rdi, r12 */
    emit_mov_reg_reg(e, 1, 6, HOST_ADDRESS);    /* mov rsi, r14 */
    emit_mov_immediate(e, 0, 2, bits);          /* mov edx, bits */
    emit_lea_frame_value(e, 1);                 /* lea rcx, [rsp+slot] */
#endif
    emit_call(e, (const void *)&xpider_memory_read);
}

static void emit_immediate_memory_arguments(struct emitter *e, unsigned bits,
                                            uint64_t value) {
#if defined(_WIN32)
    emit_mov_reg_reg(e, 1, 1, HOST_CORE);       /* mov rcx, r12 */
    emit_mov_reg_reg(e, 1, 2, HOST_ADDRESS);    /* mov rdx, r14 */
    emit_mov_immediate(e, 0, 8, bits);          /* mov r8d, bits */
    emit_mov_immediate(e, 1, 9, value);         /* mov r9, value */
#else
    emit_mov_reg_reg(e, 1, 7, HOST_CORE);       /* mov rdi, r12 */
    emit_mov_reg_reg(e, 1, 6, HOST_ADDRESS);    /* mov rsi, r14 */
    emit_mov_immediate(e, 0, 2, bits);          /* mov edx, bits */
    emit_mov_immediate(e, 1, 1, value);         /* mov rcx, value */
#endif
}

static void emit_write_arguments(struct emitter *e, unsigned bits,
                                 unsigned value_reg) {
#if defined(_WIN32)
    emit_mov_reg_reg(e, 1, 1, HOST_CORE);       /* mov rcx, r12 */
    emit_mov_reg_reg(e, 1, 2, HOST_ADDRESS);    /* mov rdx, r14 */
    emit_mov_immediate(e, 0, 8, bits);          /* mov r8d, bits */
    emit_load_guest(e, 1, 9, value_reg);        /* mov r9, [rbx+value*8] */
#else
    emit_mov_reg_reg(e, 1, 7, HOST_CORE);       /* mov rdi, r12 */
    emit_mov_reg_reg(e, 1, 6, HOST_ADDRESS);    /* mov rsi, r14 */
    emit_mov_immediate(e, 0, 2, bits);          /* mov edx, bits */
    emit_load_guest(e, 1, 1, value_reg);        /* mov rcx, [rbx+value*8] */
#endif
    emit_call(e, (const void *)&xpider_memory_write);
}

/* Forward branches whose target is not known when they are emitted: the fast
 * path emits up to a handful of them before the slow path starts, and one more
 * before it ends. */
struct fixups {
    size_t at[8];
    unsigned count;
};

static void emit_conditional(struct emitter *e, unsigned char condition,
                             struct fixups *f) {
    emit_byte(e, 0x0F);
    emit_byte(e, 0x80u | (condition & 0xFu));
    if (f->count < 8) f->at[f->count++] = e->size;
    emit_u32(e, 0);
}

static void emit_jump(struct emitter *e, struct fixups *f) {
    emit_byte(e, 0xE9);
    if (f->count < 8) f->at[f->count++] = e->size;
    emit_u32(e, 0);
}

static void resolve_fixups(struct emitter *e, struct fixups *f, size_t target) {
    unsigned index;
    for (index = 0; index < f->count; index++) {
        size_t at = f->at[index];
        int32_t delta = (int32_t)(target - (at + 4));
        e->code[at + 0] = (unsigned char)(delta & 0xFF);
        e->code[at + 1] = (unsigned char)((delta >> 8) & 0xFF);
        e->code[at + 2] = (unsigned char)((delta >> 16) & 0xFF);
        e->code[at + 3] = (unsigned char)((delta >> 24) & 0xFF);
    }
    f->count = 0;
}

/* The window starts at a byte offset inside the core's state, which is why its
 * address is a LEA with a full displacement: the core is a few kilobytes. */
static void emit_window_base(struct emitter *e, size_t window_offset) {
    emit_byte(e, 0x4D);                      /* REX.WRB */
    emit_byte(e, 0x8D);                      /* lea */
    emit_byte(e, 0x9C);                      /* [r12 + disp32] */
    emit_byte(e, 0x24);
    emit_u32(e, (uint32_t)window_offset);
}

/* The window has to be valid, cover [address, address+width) and grant the
 * permission; anything else goes to the checked accessor, which reports the
 * fault. */
static void emit_window_check(struct emitter *e, size_t window_offset,
                              unsigned bits, unsigned permission,
                              int keep_out_of_code, struct fixups *to_slow) {
    emit_window_base(e, window_offset);
    emit_byte(e, 0x41);                      /* cmp byte [r11 + valid], 0 */
    emit_byte(e, 0x80);
    emit_byte(e, 0x7B);
    emit_byte(e, (unsigned)offsetof(xpider_window, valid));
    emit_byte(e, 0x00);
    emit_conditional(e, 0x4, to_slow);       /* je slow */
    emit_byte(e, 0x4D);                      /* cmp r14, [r11 + start] */
    emit_byte(e, 0x3B);
    emit_byte(e, 0x33);
    emit_conditional(e, 0x2, to_slow);       /* jb slow */
    emit_byte(e, 0x49);                      /* lea rax, [r14 + width] */
    emit_byte(e, 0x8D);
    emit_byte(e, 0x46);
    emit_byte(e, bits / 8);
    emit_byte(e, 0x49);                      /* cmp rax, [r11 + end] */
    emit_byte(e, 0x3B);
    emit_byte(e, 0x43);
    emit_byte(e, (unsigned)offsetof(xpider_window, end));
    emit_conditional(e, 0x7, to_slow);       /* ja slow */
    emit_byte(e, 0x41);                      /* test byte [r11 + permissions] */
    emit_byte(e, 0xF6);
    emit_byte(e, 0x43);
    emit_byte(e, (unsigned)offsetof(xpider_window, permissions));
    emit_byte(e, permission);
    emit_conditional(e, 0x4, to_slow);       /* jz slow */
    if (keep_out_of_code) {
        /* A store into a segment that holds code has to go through the core,
         * which is where a written code page is noticed and the blocks that
         * cover it are dropped. */
        emit_byte(e, 0x41);                  /* test byte [r11 + permissions] */
        emit_byte(e, 0xF6);
        emit_byte(e, 0x43);
        emit_byte(e, (unsigned)offsetof(xpider_window, permissions));
        emit_byte(e, XPIDER_PERM_EXEC);
        emit_conditional(e, 0x5, to_slow);   /* jnz slow */
    }
    emit_byte(e, 0x49);                      /* mov rax, [r11 + host] */
    emit_byte(e, 0x8B);
    emit_byte(e, 0x43);
    emit_byte(e, (unsigned)offsetof(xpider_window, host));
    emit_byte(e, 0x4C);                      /* mov rcx, r14 */
    emit_byte(e, 0x89);
    emit_byte(e, 0xF1);
    emit_byte(e, 0x49);                      /* sub rcx, [r11 + start] */
    emit_byte(e, 0x2B);
    emit_byte(e, 0x0B);
    emit_byte(e, 0x48);                      /* add rax, rcx */
    emit_byte(e, 0x01);
    emit_byte(e, 0xC8);
}

/* mov rcx, [rax] or mov ecx, [rax]: the host byte the window points at. */
static void emit_load_through(struct emitter *e, unsigned bits, int reg) {
    emit_rex(e, bits == 64, reg >> 3, 0, 0);
    emit_byte(e, 0x8B);
    emit_byte(e, (unsigned)(reg & 7) << 3);
}

/* mov [rax], rcx, ecx or cl. */
static void emit_store_through(struct emitter *e, unsigned bits, int reg) {
    emit_rex(e, bits == 64, reg >> 3, 0, 0);
    emit_byte(e, bits == 8 ? 0x88 : 0x89);
    emit_byte(e, (unsigned)(reg & 7) << 3);
}

static int add_patch(struct emitter *e, size_t displacement_position) {
    if (e->patch_count >= e->patch_capacity) return 0;
    e->patches[e->patch_count++] = displacement_position;
    return 1;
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
static int emit_operation(struct emitter *e, const uint64_t *op,
                          int flags_in_r15) {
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

    if (id == OP_JMP) {
        /* A terminator: the block ends here, so the address of the next
         * instruction is the one this operation computes. */
        emit_mov_immediate(e, 1, HOST_ACC, op[3]);
        emit_store_next_rip(e);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_JCC) {
        /* The host's condition codes mean the same thing as the guest's here,
         * because the flags register holds the guest's flags in the guest's
         * positions. Take the branch in the assumption that it is taken, and
         * overwrite the address when it is not. */
        unsigned condition = (unsigned)op[1] & 0xFu;
        emit_mov_immediate(e, 1, HOST_ACC, op[3]);
        emit_byte(e, 0x70u | condition);
        emit_byte(e, 10);                        /* jcc over the fall-through */
        emit_mov_immediate(e, 1, HOST_ACC, op[2]);
        emit_store_next_rip(e);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_DUP_REG || id == OP_XMM_DUP_MEM) {
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || mode > 2) return 0;
        if (id == OP_XMM_DUP_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= XPIDER_DUP_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_duplicate);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_HALF_REG || id == OP_XMM_HALF_LOAD || id == OP_XMM_HALF_STORE) {
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || mode > 1) return 0;
        if (id == OP_XMM_HALF_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
            mode |= XPIDER_HALF_REG;
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= id == OP_XMM_HALF_STORE ? XPIDER_HALF_STORE : XPIDER_HALF_LOAD;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_half_move);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_ALIGNR_REG || id == OP_XMM_ALIGNR_MEM) {
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || mode > 0xFFu) return 0;
        if (id == OP_XMM_ALIGNR_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= XPIDER_ALIGNR_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_alignr);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_BLEND_REG || id == OP_XMM_BLEND_MEM) {
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || !XPIDER_BLEND_VALID(mode)) return 0;
        if (id == OP_XMM_BLEND_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= XPIDER_BLEND_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_blend);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_SHUFFLE_REG || id == OP_XMM_SHUFFLE_MEM ||
            id == OP_XMM_FP_SHUFFLE_REG || id == OP_XMM_FP_SHUFFLE_MEM) {
        int fp = id == OP_XMM_FP_SHUFFLE_REG || id == OP_XMM_FP_SHUFFLE_MEM;
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || mode > (fp ? 0x1FFu : 0x2FFu)) return 0;
        if (id == OP_XMM_SHUFFLE_REG || id == OP_XMM_FP_SHUFFLE_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            /* Only index/scale and absent base/index flags belong below the
             * control word. No width or alignment flags change this read. */
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= fp ? XPIDER_FP_SHUFFLE_MEMORY : XPIDER_SHUFFLE_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, fp ? (const void *)&xpider_xmm_fp_shuffle
                        : (const void *)&xpider_xmm_shuffle);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_PACK_REG || id == OP_XMM_PACK_MEM ||
            id == OP_XMM_UNPACK_REG || id == OP_XMM_UNPACK_MEM) {
        int unpack = id == OP_XMM_UNPACK_REG || id == OP_XMM_UNPACK_MEM;
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || mode > (unpack ? XPIDER_UNPACK_LAST : XPIDER_PACK_SSDW)) return 0;
        if (id == OP_XMM_PACK_REG || id == OP_XMM_UNPACK_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= unpack ? XPIDER_UNPACK_MEMORY : XPIDER_PACK_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, unpack ? (const void *)&xpider_xmm_unpack : (const void *)&xpider_xmm_pack);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_INSERT_WORD_REG || id == OP_XMM_INSERT_WORD_MEM ||
            id == OP_XMM_EXTRACT_WORD || id == OP_XMM_BYTE_MASK ||
            id == OP_XMM_DWORD_MASK || id == OP_XMM_QWORD_MASK) {
        uint64_t mode = op[4] >> ADDR_KIND_SHIFT;
        if (op[0] != id || op[1] >= 16 || op[2] >= 16 || mode > 255u ||
                ((id == OP_XMM_BYTE_MASK || id == OP_XMM_DWORD_MASK ||
                  id == OP_XMM_QWORD_MASK) && mode != 0)) return 0;
        if (id == OP_XMM_INSERT_WORD_MEM) {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (!emit_address(e, op)) return 0;
            mode |= XPIDER_SCALAR_INSERT_MEM;
        } else {
            if (op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
            if (id == OP_XMM_EXTRACT_WORD) mode |= XPIDER_SCALAR_EXTRACT;
            else if (id == OP_XMM_BYTE_MASK) mode |= XPIDER_SCALAR_BYTE_MASK;
            else if (id == OP_XMM_DWORD_MASK) mode |= XPIDER_SCALAR_DWORD_MASK;
            else if (id == OP_XMM_QWORD_MASK) mode |= XPIDER_SCALAR_QWORD_MASK;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_scalar);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_SHIFT) {
        if (op[1] >= 16 || op[3] > 255 || op[4] > XPIDER_SHIFT_LAST
                || op[0] != OP_XMM_SHIFT || op[2] != 0) return 0;
        emit_mov_immediate(e, 1, HOST_ADDRESS, op[3]);
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, op[4]);
        emit_call(e, (const void *)&xpider_xmm_shift);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_PTEST_REG || id == OP_XMM_PTEST_MEM) {
        int memory = id == OP_XMM_PTEST_MEM;
        if (op[0] != id || op[1] >= 16 || op[2] >= 16) return 0;
        if (memory) {
            if ((op[4] & ~UINT64_C(0x33F)) || !emit_address(e, op)) return 0;
        } else {
            if (op[3] != 0 || op[4] != 0) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        }
        /* Unlike neutral vector helpers, PTEST overwrites the modeled flags.
         * Save live flags for the fault path; after a complete source read
         * install the helper's new flags before the very next operation. */
        emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, memory);
        emit_call(e, (const void *)&xpider_xmm_ptest);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_flags_from_core(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_ALU_REG || id == OP_XMM_ALU_MEM) {
        uint64_t kind = op[4] >> ADDR_KIND_SHIFT;
        uint64_t mode = kind;
        if (op[0] != id || op[1] >= 16 || !XPIDER_VEC_VALID(kind)) return 0;
        if (id == OP_XMM_ALU_REG) {
            if (op[2] >= 16 || op[3] != 0 || (op[4] & 0xFFFFu)) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if ((op[4] & 0xFFFFu) & ~UINT64_C(0x33F)) return 0;
            if (op[2] >= 16 || !emit_address(e, op)) return 0;
            mode |= XPIDER_VEC_MEMORY;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_alu);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_XMM_MOVE_REG || id == OP_XMM_LOAD || id == OP_XMM_STORE) {
        uint64_t mode = id == OP_XMM_MOVE_REG ? XPIDER_XMM_REG
                      : id == OP_XMM_LOAD ? XPIDER_XMM_LOAD : XPIDER_XMM_STORE;
        if (dst >= 16) return 0;
        if (id == OP_XMM_MOVE_REG) {
            if (src >= 16) return 0;
            emit_mov_immediate(e, 1, HOST_ADDRESS, src);
        } else {
            if (!emit_address(e, op)) return 0;
            if (op[4] & ADDR_ALIGNED) mode |= XPIDER_XMM_ALIGNED;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, dst, mode);
        emit_call(e, (const void *)&xpider_xmm_move);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_ADD_MEM_IMM || id == OP_INCDEC_MEM) {
        int incdec = id == OP_INCDEC_MEM;
        if (incdec && op[1] > 1) return 0;
        if (!emit_address(e, op)) return 0;
        emit_save_flags_for_call(e);
        emit_immediate_memory_arguments(e, wide ? 64u : 32u, op[1]);
        if (incdec) emit_call(e, (const void *)&xpider_incdec_memory);
        else emit_call(e, (const void *)&xpider_add_memory_immediate);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_flags_from_core(e, incdec);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_ALU_MEM || id == OP_CMP_MEM_IMM || id == OP_TEST_MEM_IMM) {
        /* add, or, and, sub, xor, cmp or test against guest memory. The
         * value is read through the window like any other access, and then the
         * operation runs in the host and sets the flags itself. */
        static const unsigned char ALU_CODE[7] = { ALU_ADD, ALU_OR, ALU_AND,
                                                  ALU_SUB, ALU_XOR, ALU_CMP, ALU_TEST };
        const unsigned cmp_memory_first = 7u;
        unsigned kind = ((unsigned)op[4] >> ADDR_KIND_SHIFT) & 7u;
        unsigned reg = (unsigned)op[1];
        unsigned bits = wide ? 64u : 32u;
        int writes = kind < 5;
        struct fixups to_slow, over_slow;
        if (id == OP_ALU_MEM && reg >= 16) return 0;
        if (!emit_address(e, op)) return 0;
        emit_save_flags_for_call(e);
        to_slow.count = 0;
        over_slow.count = 0;
        emit_window_check(e, e->window_offset, bits, XPIDER_PERM_READ, 0,
                          &to_slow);
        emit_load_through(e, bits, HOST_OPERAND);
        emit_jump(e, &over_slow);
        resolve_fixups(e, &to_slow, e->size);
        emit_read_arguments(e, bits);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_load_frame_value(e, HOST_OPERAND);
        resolve_fixups(e, &over_slow, e->size);
        if (id != OP_ALU_MEM) {
            /* The memory value is the left operand, and op[1] carries the
             * sign-extended immediate rather than a guest register. */
            emit_mov_immediate(e, wide, HOST_ACC, op[1]);
            emit_alu_reg(e, wide, id == OP_CMP_MEM_IMM ? ALU_CMP : ALU_TEST,
                         HOST_OPERAND, HOST_ACC);
        } else {
            emit_load_guest(e, wide, HOST_ACC, reg);
            if (kind == cmp_memory_first)
                emit_alu_reg(e, wide, ALU_CMP, HOST_OPERAND, HOST_ACC);
            else
                emit_alu_reg(e, wide, ALU_CODE[kind], HOST_ACC, HOST_OPERAND);
            if (writes) emit_store_guest(e, 1, HOST_ACC, reg);
        }
        emit_count_one(e);
        return 1;
    }
    if (id == OP_GROUP3_REG) {
        /* mul, imul, div and idiv in their one-operand forms. The work is the
         * core's: the operand is read here and handed over, and the core does
         * what the decoder would have done with it, faults included. That is
         * also why the flags are read back afterwards — these instructions set
         * the carry and overflow flags themselves. */
        unsigned extension = (unsigned)op[1] & 7u;
        unsigned bits = wide ? 64u : 32u;
        if (src >= 16) return 0;
        emit_load_guest(e, wide, HOST_ACC, src);
        /* The arguments follow the declaration, not the other way round:
         * (cpu, extension, value, width). */
#if defined(_WIN32)
        emit_mov_reg_reg(e, 1, 1, HOST_CORE);       /* mov rcx, r12 */
        emit_mov_immediate(e, 0, 2, extension);     /* mov edx, extension */
        emit_mov_reg_reg(e, 1, 8, HOST_ACC);        /* mov r8, rax */
        emit_mov_immediate(e, 0, 9, bits);          /* mov r9d, bits */
#else
        emit_mov_reg_reg(e, 1, 7, HOST_CORE);       /* mov rdi, r12 */
        emit_mov_immediate(e, 0, 6, extension);     /* mov esi, extension */
        emit_mov_reg_reg(e, 1, 2, HOST_ACC);        /* mov rdx, rax */
        emit_mov_immediate(e, 0, 1, bits);          /* mov ecx, bits */
#endif
        /* The call clobbers the flags, so the guest's go to R15 for the
         * duration; this form keeps its own, unlike a load or a store, which
         * is why it is not part of the group the caller saves. */
        emit_save_flags_for_call(e);
        emit_call(e, (const void *)&xpider_group3);
        /* The result has to be tested before anything reads the flags, because
         * reading them goes through RAX. On a fault the instruction changed
         * nothing, so the saved flags go back; on success the core's flags are
         * the instruction's result and are installed as they are. */
        emit_byte(e, 0x85); emit_byte(e, 0xC0);     /* test eax, eax */
        emit_byte(e, 0x75); emit_byte(e, 0x08);     /* jnz over the fault path */
        emit_byte(e, 0x41); emit_byte(e, 0x57);     /* push r15 */
        emit_byte(e, 0x9D);                         /* popfq */
        emit_byte(e, 0xE9);                         /* jmp exit, patched */
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_flags_from_core(e, 0);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_EXTEND_REG) {
        /* Widen a register: movzx, movsx or movsxd, with the source width and
         * the sign travelling in the immediate word. */
        unsigned width = (unsigned)op[3] & 0xFFu;
        int sign = ((unsigned)op[3] & 0x100u) != 0;
        if (dst >= 16 || src >= 16) return 0;
        if (width != 8u && width != 16u && width != 32u) return 0;
        emit_load_guest(e, 1, HOST_ACC, src);
        emit_widen_reg(e, HOST_ACC, HOST_ACC, width, sign);
        /* A 32-bit destination is zeroed above its own width, which the
         * widening only does for the unsigned forms. */
        if (!wide) emit_mov_reg_reg(e, 0, HOST_ACC, HOST_ACC);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_LOAD_EXTEND) {
        /* Read a narrow value from memory and widen it on the way in. The
         * window check uses the source width, because that is how many bytes
         * the access needs. */
        unsigned width = address_width(op);
        int sign = address_signed(op);
        struct fixups to_slow, over_slow;
        if (dst >= 16 || width == 64u) return 0;
        if (!emit_address(e, op)) return 0;
        if (!flags_in_r15) emit_save_flags_for_call(e);
        to_slow.count = 0;
        over_slow.count = 0;
        emit_window_check(e, e->window_offset, width, XPIDER_PERM_READ, 0,
                          &to_slow);
        emit_widen_through(e, HOST_OPERAND, width, sign);
        if (!wide) emit_mov_reg_reg(e, 0, HOST_OPERAND, HOST_OPERAND);
        emit_store_guest(e, 1, HOST_OPERAND, dst);
        emit_count_one(e);
        emit_jump(e, &over_slow);
        resolve_fixups(e, &to_slow, e->size);
        emit_read_arguments(e, width);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_load_frame_value(e, HOST_OPERAND);
        if (sign) emit_widen_reg(e, HOST_OPERAND, HOST_OPERAND, width, 1);
        if (!wide) emit_mov_reg_reg(e, 0, HOST_OPERAND, HOST_OPERAND);
        emit_store_guest(e, 1, HOST_OPERAND, dst);
        emit_count_one(e);
        resolve_fixups(e, &over_slow, e->size);
        return 1;
    }
    if (id == OP_IMUL_REG || id == OP_IMUL_IMM) {
        /* The guest's forms read one register and multiply it by another or by
         * an immediate, and write the product to the destination. Multiplication
         * is commutative, so the two register forms may be loaded in either
         * order as long as the product lands in the destination. */
        unsigned bits = wide ? 64u : 32u;
        if (src >= 16) return 0;
        emit_load_guest(e, wide, HOST_ACC, src);
        if (id == OP_IMUL_REG) emit_load_guest(e, wide, HOST_OPERAND, dst);
        else emit_mov_immediate(e, wide, HOST_OPERAND, imm);
        emit_byte(e, 0x9C);                  /* pushfq: the flags before */
        emit_imul(e, wide, HOST_ACC, HOST_OPERAND);
        emit_imul_flags(e);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        (void)bits;
        return 1;
    }
    if (id == OP_NOP) {
        /* It only has to be counted: a guest nop changes nothing else. */
        emit_count_one(e);
        return 1;
    }
    if (id == OP_LOAD || id == OP_STORE) {
        int byte_access = ((unsigned)op[4] & ADDR_BYTE) != 0;
        unsigned bits = byte_access ? 8u : (wide ? 64u : 32u);
        unsigned permission = id == OP_LOAD ? XPIDER_PERM_READ
                                            : XPIDER_PERM_WRITE;
        struct fixups to_slow, over_slow;
        if (dst >= 16 || !emit_address(e, op)) return 0;
        /* The flags only have to leave the flags register once for a run of
         * accesses: neither a load nor a store changes them, and the next
         * arithmetic operation is what needs them back. */
        if (!flags_in_r15) emit_save_flags_for_call(e);
        to_slow.count = 0;
        over_slow.count = 0;
        /* The fast path: the core's window says the address is inside a
         * segment with the right permission, so the block reads or writes the
         * host bytes itself. Everything else jumps to the accessor below,
         * which is where the faults are reported. */
        emit_window_check(e, e->window_offset, bits, permission,
                          id == OP_STORE, &to_slow);
        if (id == OP_LOAD) {
            emit_load_through(e, bits, HOST_OPERAND);
            emit_store_guest(e, 1, HOST_OPERAND, dst);
        } else {
            emit_load_guest(e, 1, HOST_OPERAND, dst);
            emit_store_through(e, bits, HOST_OPERAND);
            emit_note_write(e, e->writes_offset);
        }
        emit_count_one(e);
        emit_jump(e, &over_slow);
        /* The slow path. The accessor call leaves the flags register dirty,
         * which does not matter while they are still in R15; the fault path
         * restores them because that is where the block hands them back. */
        resolve_fixups(e, &to_slow, e->size);
        if (id == OP_LOAD) {
            emit_read_arguments(e, bits);
        } else {
            emit_write_arguments(e, bits, dst);
        }
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        if (id == OP_LOAD) {
            emit_load_frame_value(e, HOST_OPERAND);
            emit_store_guest(e, 1, HOST_OPERAND, dst);
        }
        emit_count_one(e);
        resolve_fixups(e, &over_slow, e->size);
        return 1;
    }
    if (id == OP_RET_NEAR) {
        /* Pop through the checked accessor, then commit both registers.
         * The failure exit restores flags without retiring the instruction. */
        emit_load_guest(e, 1, HOST_ADDRESS, 4); /* guest RSP */
        if (!flags_in_r15) emit_save_flags_for_call(e);
        emit_read_arguments(e, 64);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        emit_load_frame_value(e, HOST_ACC);
        emit_lea(e, HOST_ADDRESS, HOST_ADDRESS, 0, 0, 8, 0);
        emit_store_guest(e, 1, HOST_ADDRESS, 4);
        emit_store_next_rip(e);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_STORE_IMM || id == OP_CALL_REL) {
        /* A direct call writes the full return address at RSP-8, like a
         * store, but commits RSP and RIP only after that write succeeds.
         * Ordinary stores use the sign-extended immediate at qword width. */
        int call = id == OP_CALL_REL;
        int byte_store = !call && ((unsigned)op[4] & ADDR_BYTE) != 0;
        unsigned bits = call ? 64u : byte_store ? 8u : wide ? 64u : 32u;
        uint64_t value = call ? op[1] : byte_store ? (uint64_t)(op[1] & 0xFFu)
                       : wide ? (uint64_t)(int64_t)(int32_t)(uint32_t)op[1]
                              : (uint64_t)(uint32_t)op[1];
        struct fixups to_slow, over_slow;
        if (call) {
            emit_load_guest(e, 1, HOST_ADDRESS, 4); /* guest RSP */
            emit_lea(e, HOST_ADDRESS, HOST_ADDRESS, 0, 0, -8, 0);
        } else if (!emit_address(e, op)) {
            return 0;
        }
        if (!flags_in_r15) emit_save_flags_for_call(e);
        to_slow.count = 0;
        over_slow.count = 0;
        emit_window_check(e, e->window_offset, bits, XPIDER_PERM_WRITE, 1,
                          &to_slow);
        emit_mov_immediate(e, 1, HOST_OPERAND, value);
        emit_store_through(e, bits, HOST_OPERAND);
        emit_note_write(e, e->writes_offset);
        emit_jump(e, &over_slow);
        resolve_fixups(e, &to_slow, e->size);
        emit_immediate_memory_arguments(e, bits, value);
        emit_call(e, (const void *)&xpider_memory_write);
        emit_access_check(e);
        if (!add_patch(e, e->size)) return 0;
        emit_u32(e, 0);
        resolve_fixups(e, &over_slow, e->size);
        if (call) {
            emit_store_guest(e, 1, HOST_ADDRESS, 4);
            emit_mov_immediate(e, 1, HOST_ACC, op[3]);
            emit_store_next_rip(e);
        }
        emit_count_one(e);
        return 1;
    }
    if (id == OP_LEA) {
        if (dst >= 16 || !emit_address(e, op)) return 0;
        emit_store_guest(e, 1, HOST_ADDRESS, dst);
        emit_count_one(e);
        return 1;
    }
    if (dst >= 16) return 0;

    if (id == OP_SET_REG) {
        if (imm >= 32 || ((imm & 16u) && dst >= 4)) return 0;
        /* Load the full guest register, use host AL or AH to change just
         * its selected byte, then copy it back without changing any flags.
         * No REX prefix may precede the host AH form. */
        emit_load_guest(e, 1, HOST_ACC, dst);
        emit_byte(e, 0x0F);
        emit_byte(e, 0x90u | (unsigned)(imm & 15u));
        emit_byte(e, (imm & 16u) ? 0xC4u : 0xC0u);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_CMOV_REG) {
        if (src >= 16 || imm >= 16) return 0;
        /* Load the old destination at its operand width: the upper half of
         * a guest 32-bit destination becomes zero even if the move is false. */
        emit_load_guest(e, wide, HOST_ACC, dst);
        emit_load_guest(e, wide, HOST_OPERAND, src);
        emit_rex(e, wide, 0, 0, 0);
        emit_byte(e, 0x0F);
        emit_byte(e, 0x40u | (unsigned)imm);
        emit_byte(e, 0xC0u | (HOST_ACC << 3) | HOST_OPERAND);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_BSWAP) {
        emit_load_guest(e, wide, HOST_ACC, dst);
        emit_rex(e, wide, 0, 0, 0);
        emit_byte(e, 0x0F);
        emit_byte(e, 0xC8u | HOST_ACC);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        return 1;
    }
    if (id == OP_MOV_IMM || id == OP_MOV_REG) {
        if (id == OP_MOV_REG) {
            if (src >= 16) return 0;
            emit_load_guest(e, wide, HOST_ACC, src);
        } else {
            emit_mov_immediate(e, wide, HOST_ACC, imm);
        }
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
        return 1;
    }

    switch (id) {
    case OP_ADD_IMM: case OP_ADD_REG: alu_opcode = ALU_ADD; break;
    case OP_SUB_IMM: case OP_SUB_REG: alu_opcode = ALU_SUB; break;
    case OP_AND_IMM: case OP_AND_REG: alu_opcode = ALU_AND; break;
    case OP_OR_IMM: case OP_OR_REG: alu_opcode = ALU_OR; break;
    case OP_XOR_IMM: case OP_XOR_REG: alu_opcode = ALU_XOR; break;
    case OP_CMP_IMM: case OP_CMP_REG: alu_opcode = ALU_CMP; writes = 0; break;
    case OP_TEST_REG: case OP_TEST_IMM: alu_opcode = ALU_TEST; writes = 0; break;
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
                        id == OP_XOR_REG || id == OP_CMP_REG ||
                        id == OP_TEST_REG;
        emit_load_guest(e, wide, HOST_ACC, dst);
        if (from_register) {
            if (src >= 16) return 0;
            emit_load_guest(e, wide, HOST_OPERAND, src);
        } else {
            emit_mov_immediate(e, wide, HOST_OPERAND, imm);
        }
        emit_alu_reg(e, wide, alu_opcode, HOST_ACC, HOST_OPERAND);
        if (writes) emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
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
        emit_count_one(e);
        return 1;
    }
    if (has_unary) {
        emit_load_guest(e, wide, HOST_ACC, dst);
        emit_unary(e, wide, unary_group, HOST_ACC);
        emit_store_guest(e, 1, HOST_ACC, dst);
        emit_count_one(e);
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

/* Compile: allocate, emit the entry, every operation and the exit, then point
 * the fault jumps at the exit. A block that names an operation the emitter
 * does not cover, or a register outside the file, is refused as a whole so the
 * caller keeps it on the interpreter; there is no half-compiled block. */
long xpider_block_compile(xpider_block *block, const uint64_t *ops,
                          size_t count) {
    struct emitter e;
    size_t capacity, index, exit_offset;
    unsigned char *memory;
    size_t *patches;
    int status = 0;
    int flags_in_r15 = 0;
    if (block == NULL || ops == NULL || count == 0)
        return XPIDER_BLOCK_BAD_OPERATION;
    if (block->memory != NULL) {
        release_executable_memory(block->memory, block->memory_size);
        block->memory = NULL;
        block->memory_size = 0;
        block->code_length = 0;
        block->instructions = 0;
    }
    /* A memory operation carries both paths: the inlined access with its
     * window checks and the accessor call it falls back to. That is about a
     * hundred and fifty bytes, so two hundred each leaves room to spare. */
    capacity = 4096 + count * 200;
    memory = (unsigned char *)executable_memory(capacity);
    if (memory == NULL) return XPIDER_BLOCK_NO_MEMORY;
    patches = (size_t *)calloc(count, sizeof(size_t));
    if (patches == NULL) {
        release_executable_memory(memory, capacity);
        return XPIDER_BLOCK_NO_MEMORY;
    }
    e.code = memory;
    e.capacity = capacity;
    e.size = 0;
    e.failed = 0;
    e.patches = patches;
    e.patch_count = 0;
    e.patch_capacity = count;
    e.window_offset = xpider_window_offset();
    e.writes_offset = xpider_writes_offset();
    emit_prologue(&e);
    for (index = 0; index < count && status == 0; index++) {
        const uint64_t *op = ops + index * OP_WORDS;
        unsigned id = (unsigned)(op[0] & 0xFFu);
        /* Only flag-neutral accesses can share a saved copy of the flags.
         * Memory ALU operations save their own flags for the fault path and
         * leave their newly computed flags live on success. */
        int memory = id == OP_LOAD || id == OP_STORE || id == OP_STORE_IMM ||
                     id == OP_LOAD_EXTEND || id == OP_CALL_REL || id == OP_RET_NEAR ||
                     id == OP_XMM_MOVE_REG || id == OP_XMM_LOAD || id == OP_XMM_STORE ||
                     id == OP_XMM_ALU_REG || id == OP_XMM_ALU_MEM || id == OP_XMM_SHIFT ||
                     id == OP_XMM_SHUFFLE_REG || id == OP_XMM_SHUFFLE_MEM ||
                     id == OP_XMM_PACK_REG || id == OP_XMM_PACK_MEM ||
                     id == OP_XMM_UNPACK_REG || id == OP_XMM_UNPACK_MEM ||
                     id == OP_XMM_INSERT_WORD_REG || id == OP_XMM_INSERT_WORD_MEM ||
                     id == OP_XMM_EXTRACT_WORD || id == OP_XMM_BYTE_MASK ||
                     id == OP_XMM_DWORD_MASK || id == OP_XMM_QWORD_MASK ||
                     id == OP_XMM_FP_SHUFFLE_REG || id == OP_XMM_FP_SHUFFLE_MEM ||
                     id == OP_XMM_HALF_REG || id == OP_XMM_HALF_LOAD || id == OP_XMM_HALF_STORE ||
                     id == OP_XMM_DUP_REG || id == OP_XMM_DUP_MEM ||
                     id == OP_XMM_BLEND_REG || id == OP_XMM_BLEND_MEM ||
                     id == OP_XMM_ALIGNR_REG || id == OP_XMM_ALIGNR_MEM;
        if (memory && !flags_in_r15) {
            emit_save_flags_for_call(&e);
            flags_in_r15 = 1;
        } else if (!memory && flags_in_r15) {
            emit_restore_flags_after_call(&e);
            flags_in_r15 = 0;
        }
        if ((id == OP_JCC || id == OP_JMP || id == OP_CALL_REL ||
             id == OP_RET_NEAR) && index + 1 != count) {
            /* A branch ends the block: operations after it would run after the
             * guest had already moved somewhere else. */
            status = XPIDER_BLOCK_BAD_OPERATION;
            break;
        }
        if (!emit_operation(&e, op, flags_in_r15)) {
            status = XPIDER_BLOCK_BAD_OPERATION;
            break;
        }
    }
    if (status == 0 && flags_in_r15) emit_restore_flags_after_call(&e);
    if (status == 0) {
        exit_offset = e.size;
        emit_epilogue(&e);
        if (e.failed) status = XPIDER_BLOCK_OVERFLOW;
        for (index = 0; index < e.patch_count && status == 0; index++) {
            size_t at = e.patches[index];
            int32_t delta = (int32_t)(exit_offset - (at + 4));
            e.code[at + 0] = (unsigned char)(delta & 0xFF);
            e.code[at + 1] = (unsigned char)((delta >> 8) & 0xFF);
            e.code[at + 2] = (unsigned char)((delta >> 16) & 0xFF);
            e.code[at + 3] = (unsigned char)((delta >> 24) & 0xFF);
        }
    }
    free(patches);
    if (status != 0) {
        release_executable_memory(memory, capacity);
        return status;
    }
    block->memory = memory;
    block->memory_size = capacity;
    block->code_length = e.size;
    block->instructions = (long)count;
    /* A block that ends in a branch writes the guest's next address itself;
     * one that falls through leaves that to whoever runs it. */
    {
        unsigned last = (unsigned)(ops[(count - 1) * OP_WORDS] & 0xFFu);
        block->writes_rip = last == OP_JCC || last == OP_JMP ||
                            last == OP_CALL_REL || last == OP_RET_NEAR;
    }
    return (long)count;
}

/* Where the block sits in the guest, so the dispatch loop can move on when the
 * block does not end in a branch. */
void xpider_block_set_span(xpider_block *block, uint64_t start, size_t bytes) {
    if (block == NULL) return;
    block->guest_start = start;
    block->guest_bytes = bytes;
}

/* A block takes the core, the register file, the flags word and the address of
 * the guest's instruction pointer. The core hands them out, so this module
 * never needs the layout of its state. */
typedef long (*xpider_block_function)(xpider_cpu *cpu, uint64_t *registers,
                                      unsigned *flags, uint64_t *rip);

long xpider_block_run(xpider_cpu *cpu, const xpider_block *block) {
    xpider_block_function function;
    if (cpu == NULL || block == NULL || block->memory == NULL) return -1;
    function = (xpider_block_function)block->memory;
    return function(cpu, xpider_register_file(cpu), xpider_flags_word(cpu),
                    xpider_rip_pointer(cpu));
}

#define XPIDER_CODEGEN_OK 1
#define XPIDER_CODEGEN_NO_MEMORY 0
#define XPIDER_CODEGEN_BAD_EMIT (-1)
#define XPIDER_CODEGEN_WRONG_RESULT (-2)

/* The guest flag bits, as a block sees them. */
#define CHECK_ZF 0x04u
#define CHECK_PF 0x02u

/* The self-check compiles a small block, runs it and verifies the register it
 * writes and the flags it leaves behind. It exists so that a platform where
 * executable memory is unavailable, or where the calling convention of the
 * emitted code is wrong, fails loudly at startup instead of at the first
 * compiled block. */
int xpider_codegen_selfcheck(void) {
    uint64_t registers[16];
    unsigned flags = 0;
    uint64_t rip = 0;
    xpider_block *block;
    xpider_cpu *cpu;
    long retired;
    int status = XPIDER_CODEGEN_OK;
    /* 38 + 2 = 40, then cmp 40, 40: equal, and 40 has even parity. */
    const uint64_t ops[] = {
        OP_MOV_IMM, 0, 0, 38, 0,
        OP_ADD_IMM, 0, 0, 2, 0,
        OP_CMP_IMM, 0, 0, 40, 0,
    };
    block = xpider_block_create();
    if (block == NULL) return XPIDER_CODEGEN_BAD_EMIT;
    if (xpider_block_compile(block, ops, 3) != 3) {
        xpider_block_destroy(block);
        return XPIDER_CODEGEN_BAD_EMIT;
    }
    memset(registers, 0, sizeof registers);
    cpu = xpider_create_empty();
    if (cpu == NULL) {
        xpider_block_destroy(block);
        return XPIDER_CODEGEN_BAD_EMIT;
    }
    retired = ((xpider_block_function)block->memory)(cpu, registers, &flags,
                                                     &rip);
    xpider_destroy(cpu);
    xpider_block_destroy(block);
    if (registers[0] != 40 || retired != 3) status = XPIDER_CODEGEN_WRONG_RESULT;
    if (flags != (CHECK_ZF | CHECK_PF)) status = XPIDER_CODEGEN_WRONG_RESULT;
    return status;
}

/* ---------------------------------------------------------------- dispatch
 *
 * A block on its own is not faster than an interpreter: the crossing costs
 * more than the four instructions an average block holds. What makes it pay is
 * running many blocks without going back to the caller, so this is the loop
 * that does that: look the guest's current address up, run the block that
 * starts there, and go again with the address the block left behind.
 *
 * The table is a direct hash with linear probing. A miss means the caller has
 * to decode and compile that address, which is the slow path and the only one
 * that crosses back out.
 */
#define XPIDER_DISPATCH_SLOTS 16384

struct xpider_dispatch {
    uint64_t keys[XPIDER_DISPATCH_SLOTS];
    xpider_block *blocks[XPIDER_DISPATCH_SLOTS];
};

static unsigned dispatch_slot(uint64_t address) {
    /* Instructions are at least a byte apart; two low bits buy nothing. */
    return (unsigned)((address >> 2) & (XPIDER_DISPATCH_SLOTS - 1));
}

xpider_dispatch *xpider_dispatch_create(void) {
    return (xpider_dispatch *)calloc(1, sizeof(xpider_dispatch));
}

void xpider_dispatch_destroy(xpider_dispatch *dispatch) {
    free(dispatch);
}

/* Forget every block, which is what a write into code requires. */
void xpider_dispatch_reset(xpider_dispatch *dispatch) {
    if (dispatch == NULL) return;
    memset(dispatch->blocks, 0, sizeof(dispatch->blocks));
}

size_t xpider_dispatch_count(const xpider_dispatch *dispatch) {
    size_t index, used = 0;
    if (dispatch == NULL) return 0;
    for (index = 0; index < XPIDER_DISPATCH_SLOTS; index++)
        if (dispatch->blocks[index] != NULL) used += 1;
    return used;
}

int xpider_dispatch_insert(xpider_dispatch *dispatch, uint64_t address,
                           xpider_block *block) {
    unsigned index;
    if (dispatch == NULL || block == NULL) return 0;
    index = dispatch_slot(address);
    for (;;) {
        if (dispatch->blocks[index] == NULL || dispatch->keys[index] == address) {
            dispatch->keys[index] = address;
            dispatch->blocks[index] = block;
            return 1;
        }
        index = (index + 1) & (XPIDER_DISPATCH_SLOTS - 1);
    }
}

xpider_block *xpider_dispatch_find(const xpider_dispatch *dispatch,
                                   uint64_t address) {
    unsigned index;
    if (dispatch == NULL) return NULL;
    index = dispatch_slot(address);
    for (;;) {
        if (dispatch->blocks[index] == NULL) return NULL;
        if (dispatch->keys[index] == address) return dispatch->blocks[index];
        index = (index + 1) & (XPIDER_DISPATCH_SLOTS - 1);
    }
}

/* Run blocks until the guest reaches an address nothing has been compiled for,
 * a block faults, or the step budget runs out. Returns the instructions
 * retired, and leaves the guest's address where the last block put it. */
long xpider_run_blocks(xpider_cpu *cpu, const xpider_dispatch *dispatch,
                       long max_steps, uint64_t *last_start, long *last_done) {
    uint64_t *rip;
    long retired = 0;
    if (last_start != NULL) *last_start = 0;
    if (last_done != NULL) *last_done = 0;
    if (cpu == NULL || dispatch == NULL) return 0;
    rip = xpider_rip_pointer(cpu);
    if (rip == NULL) return 0;
    while (retired < max_steps && !xpider_is_halted(cpu)) {
        xpider_block *block = xpider_dispatch_find(dispatch, *rip);
        long done;
        if (block == NULL) break;
        if (block->instructions > max_steps - retired) break;
        if (last_start != NULL) *last_start = block->guest_start;
        done = xpider_block_run(cpu, block);
        if (last_done != NULL) *last_done = done;
        if (done <= 0) break;
        retired += done;
        if (done < block->instructions) break;      /* a fault, left in the core */
        if (!block->writes_rip) *rip = block->guest_start + block->guest_bytes;
    }
    return retired;
}
