/* Experimental native execution core for Xpider.
 *
 * This is not an Xbox CPU: it executes a deliberately small integer subset
 * over a caller-supplied memory window. Memory is a flat host buffer plus a
 * guest base address and optional mapped spans, so an access outside them
 * fails instead of silently reading host bytes. The ABI is the contract the
 * Python runtime speaks; anything outside the subset is reported as a fault
 * and left to the interpreter.
 */
#ifndef XPIDER_CORE_H
#define XPIDER_CORE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define XPIDER_API __declspec(dllexport)
#else
#define XPIDER_API
#endif

typedef struct xpider_cpu xpider_cpu;

#define XPIDER_MAX_SEGMENTS 64

#define XPIDER_PERM_READ 1u
#define XPIDER_PERM_WRITE 2u
#define XPIDER_PERM_EXEC 4u

#define XPIDER_FAULT_NONE 0
#define XPIDER_FAULT_FETCH 1
#define XPIDER_FAULT_READ 2
#define XPIDER_FAULT_WRITE 3
#define XPIDER_FAULT_UNSUPPORTED 4
#define XPIDER_FAULT_DIVIDE 5

XPIDER_API xpider_cpu *xpider_create(uint8_t *memory, size_t size);
XPIDER_API xpider_cpu *xpider_create_at(uint8_t *memory, size_t size, uint64_t base);
XPIDER_API void xpider_destroy(xpider_cpu *cpu);
/* A CPU with no segments; map guest regions explicitly with xpider_map_span. */
XPIDER_API xpider_cpu *xpider_create_empty(void);
/* Map [start, end) onto a host buffer of exactly that length, with
 * XPIDER_PERM_* rights. Every access must fall inside a segment that grants it.
 * Returns 1 on success. */
XPIDER_API int xpider_map_span(xpider_cpu *cpu, uint64_t start, uint64_t end,
                               uint8_t *host, size_t length,
                               unsigned permissions);
XPIDER_API void xpider_reset_fault(xpider_cpu *cpu);
XPIDER_API void xpider_set_rip(xpider_cpu *cpu, uint64_t rip);
XPIDER_API uint64_t xpider_get_rip(const xpider_cpu *cpu);
XPIDER_API void xpider_set_reg(xpider_cpu *cpu, unsigned index, uint64_t value);
XPIDER_API uint64_t xpider_get_reg(const xpider_cpu *cpu, unsigned index);
XPIDER_API void xpider_set_flags(xpider_cpu *cpu, unsigned flags);
/* Direction flag for the string instructions; the interpreter owns CLD/STD. */
XPIDER_API void xpider_set_df(xpider_cpu *cpu, int df);
/* Bulk state transfer, so a caller that runs short segments does not pay one
 * call per register. ``registers`` holds 16 values in XPIDER_REG_* order. */
XPIDER_API void xpider_load_state(xpider_cpu *cpu, const uint64_t *registers,
                                  uint64_t rip, uint64_t tsc, unsigned flags);
XPIDER_API void xpider_save_state(const xpider_cpu *cpu, uint64_t *registers,
                                  uint64_t *rip, uint64_t *tsc,
                                  unsigned *flags);
/* XMM registers as pairs of 64-bit halves, low half first. The bulk forms
 * take sixteen registers, that is 32 values. */
XPIDER_API void xpider_set_xmm(xpider_cpu *cpu, unsigned index, uint64_t low,
                               uint64_t high);
XPIDER_API void xpider_get_xmm(const xpider_cpu *cpu, unsigned index,
                               uint64_t *low, uint64_t *high);
XPIDER_API void xpider_load_xmm(xpider_cpu *cpu, const uint64_t *values);
XPIDER_API void xpider_save_xmm(const xpider_cpu *cpu, uint64_t *values);
/* The 128-bit upper half of each YMM register, same layout as XMM: the low
 * 128 bits live in the XMM file and this is what a 256-bit VEX form adds. */
XPIDER_API void xpider_set_ymm(xpider_cpu *cpu, unsigned index, uint64_t low,
                               uint64_t high);
XPIDER_API void xpider_get_ymm(const xpider_cpu *cpu, unsigned index,
                               uint64_t *low, uint64_t *high);
XPIDER_API void xpider_load_ymm(xpider_cpu *cpu, const uint64_t *values);
XPIDER_API void xpider_save_ymm(const xpider_cpu *cpu, uint64_t *values);
XPIDER_API int xpider_is_halted(const xpider_cpu *cpu);
XPIDER_API void xpider_clear_halted(xpider_cpu *cpu);
XPIDER_API uint64_t xpider_get_tsc(const xpider_cpu *cpu);
XPIDER_API void xpider_set_tsc(xpider_cpu *cpu, uint64_t tsc);
/* Compatibility aliases used by the first skeleton. */
XPIDER_API int xpider_halted(const xpider_cpu *cpu);
XPIDER_API unsigned xpider_flags(const xpider_cpu *cpu);
XPIDER_API int xpider_fault(const xpider_cpu *cpu);
XPIDER_API uint64_t xpider_fault_address(const xpider_cpu *cpu);
XPIDER_API uint64_t xpider_last_instruction(const xpider_cpu *cpu);
XPIDER_API uint64_t xpider_fault_rip(const xpider_cpu *cpu);
/* Code generation: a block is a list of operations over the guest register
 * file, compiled once into host code and run any number of times. Each
 * operation is four words: (operation, destination, source, immediate). A
 * block that names an operation the emitter does not cover is refused as a
 * whole, and the caller keeps it on the interpreter. */
typedef struct xpider_block xpider_block;

XPIDER_API xpider_block *xpider_block_create(void);
XPIDER_API void xpider_block_destroy(xpider_block *block);
XPIDER_API long xpider_block_compile(xpider_block *block, const uint64_t *ops,
                                     size_t count);
XPIDER_API long xpider_block_run(xpider_cpu *cpu, const xpider_block *block);
XPIDER_API size_t xpider_block_code_size(const xpider_block *block);
XPIDER_API void xpider_block_set_span(xpider_block *block, uint64_t start,
                                      size_t bytes);

/* The dispatch loop: many blocks in a row, without crossing back to the
 * caller between them. A miss means the caller has to compile that address. */
typedef struct xpider_dispatch xpider_dispatch;

XPIDER_API xpider_dispatch *xpider_dispatch_create(void);
XPIDER_API void xpider_dispatch_destroy(xpider_dispatch *dispatch);
XPIDER_API void xpider_dispatch_reset(xpider_dispatch *dispatch);
XPIDER_API size_t xpider_dispatch_count(const xpider_dispatch *dispatch);
XPIDER_API int xpider_dispatch_insert(xpider_dispatch *dispatch,
                                      uint64_t address, xpider_block *block);
XPIDER_API xpider_block *xpider_dispatch_find(const xpider_dispatch *dispatch,
                                              uint64_t address);
/* Returns the instructions retired. On a stop inside a block, ``last_start``
 * is that block's guest address and ``last_done`` the operations it completed
 * before it faulted, which is what the caller needs to point at the faulting
 * instruction. */
XPIDER_API long xpider_run_blocks(xpider_cpu *cpu,
                                  const xpider_dispatch *dispatch,
                                  long max_steps, uint64_t *last_start,
                                  long *last_done);
XPIDER_API long xpider_block_instructions(const xpider_block *block);
/* The data segment a block may reach without calling back into the core. The
 * core refreshes it on every checked access, and a block compares against it
 * and falls back to the accessor when the address is outside it or the rights
 * are missing, so a stale window costs a call and nothing else. */
typedef struct xpider_window {
    uint64_t start;
    uint64_t end;
    uint8_t *host;
    unsigned permissions;
    unsigned valid;
} xpider_window;

/* Where the window lives inside the core's state, which is all a block needs
 * to know about its layout. */
XPIDER_API size_t xpider_window_offset(void);

/* 1 once if a store has landed in an executable segment since the last call,
 * then cleared. A block that stores goes through the accessor for exactly this
 * reason: the caller drops any compiled code the write may have invalidated. */
XPIDER_API int xpider_take_code_written(xpider_cpu *cpu);

/* How many stores have reached guest memory since the last call, and where
 * that counter lives, so an emitted block can raise it from its inlined store
 * path without disturbing the flags. */
XPIDER_API uint64_t xpider_take_writes(xpider_cpu *cpu);
XPIDER_API size_t xpider_writes_offset(void);

/* The one-operand multiply and divide forms, for a block that has already
 * read the operand: extension 4 is mul, 5 is imul, 6 is div and 7 is idiv.
 * Returns 1 when the instruction completed and 0 when it faulted, which the
 * core has then recorded the way it records a decode fault. */
XPIDER_API int xpider_group3(xpider_cpu *cpu, unsigned extension,
                             uint64_t value, unsigned width);

/* The checked memory accessors a block calls. They report faults exactly as an
 * instruction does: the guest fault word and the faulting address are set, and
 * the call returns 0. ``width`` is in bits. */
XPIDER_API int xpider_memory_read(xpider_cpu *cpu, uint64_t address,
                                  unsigned width, uint64_t *out);
XPIDER_API int xpider_memory_write(xpider_cpu *cpu, uint64_t address,
                                   unsigned width, uint64_t value);
/* Add to 32/64-bit guest data using checked read and write. Flags commit
 * only when both accesses succeed. Executable spans use the interpreter. */
XPIDER_API int xpider_add_memory_immediate(xpider_cpu *cpu, uint64_t address,
                                           unsigned width, uint64_t immediate);
/* Increment (decrement=0) or decrement (decrement=1) guest data,
 * preserving carry and using the same checked access as immediate ADD. */
XPIDER_API int xpider_incdec_memory(xpider_cpu *cpu, uint64_t address,
                                    unsigned width, uint64_t decrement);
/* Legacy packed XMM moves. Register form names a source XMM index in
 * operand; the two memory forms use a guest address instead. */
#define XPIDER_XMM_REG 0u
#define XPIDER_XMM_LOAD 1u
#define XPIDER_XMM_STORE 2u
#define XPIDER_XMM_ALIGNED 4u
XPIDER_API int xpider_xmm_move(xpider_cpu *cpu, uint64_t operand,
                               unsigned reg, uint64_t mode);
/* Packed XMM logical/integer operations, with a register or memory
 * source. The mode combines one operation and the optional memory bit. */
#define XPIDER_VEC_XOR 0u
#define XPIDER_VEC_ADD32 1u
#define XPIDER_VEC_EQ32 2u
#define XPIDER_VEC_AND 3u
#define XPIDER_VEC_ANDN 4u
#define XPIDER_VEC_OR 5u
#define XPIDER_VEC_SUB32 6u
#define XPIDER_VEC_ADD64 7u
#define XPIDER_VEC_SUB64 8u
#define XPIDER_VEC_ADD8 9u
#define XPIDER_VEC_ADD16 10u
#define XPIDER_VEC_SUB8 11u
#define XPIDER_VEC_SUB16 12u
#define XPIDER_VEC_EQ8 13u
#define XPIDER_VEC_EQ16 14u
/* Bit 4 remains the memory flag. Extended kinds occupy bits 5 and 6. */
#define XPIDER_VEC_GT8 32u
#define XPIDER_VEC_GT16 33u
#define XPIDER_VEC_GT32 34u
#define XPIDER_VEC_MINUB 35u
#define XPIDER_VEC_MAXUB 36u
#define XPIDER_VEC_MINSW 37u
#define XPIDER_VEC_MAXSW 38u
#define XPIDER_VEC_AVG8 39u
#define XPIDER_VEC_AVG16 40u
#define XPIDER_VEC_MULLO16 41u
#define XPIDER_VEC_MULHI_U16 42u
#define XPIDER_VEC_MULHI_S16 43u
#define XPIDER_VEC_MULUDQ 44u
#define XPIDER_VEC_MADDWD 45u
#define XPIDER_VEC_SADBW 46u
#define XPIDER_VEC_LAST XPIDER_VEC_SADBW
#define XPIDER_VEC_SAT_FIRST 64u
#define XPIDER_VEC_SAT_LAST 71u
#define XPIDER_VEC_COUNT_SHIFT_FIRST 72u
#define XPIDER_VEC_COUNT_SHIFT_LAST 79u
#define XPIDER_VEC_HORIZONTAL_FIRST 96u
#define XPIDER_VEC_HORIZONTAL_LAST 101u
#define XPIDER_VEC_PMADDUBSW 102u
#define XPIDER_VEC_PSHUFB 103u
#define XPIDER_VEC_ABS8 104u
#define XPIDER_VEC_ABS16 105u
#define XPIDER_VEC_ABS32 106u
#define XPIDER_VEC_SIGN8 107u
#define XPIDER_VEC_SIGN16 108u
#define XPIDER_VEC_SIGN32 109u
#define XPIDER_VEC_MULHRSW 110u
#define XPIDER_VEC_SSE41_FIRST 129u
#define XPIDER_VEC_MULDQ 138u
#define XPIDER_VEC_EQ64 139u
#define XPIDER_VEC_GT64 140u
#define XPIDER_VEC_PACKUSDW 141u
#define XPIDER_VEC_SSE41_LAST XPIDER_VEC_PACKUSDW
/* Separate kind range: bit 4 remains the memory flag. */
#define XPIDER_VEC_WIDEN_FIRST 160u
#define XPIDER_VEC_WIDEN_LAST 171u
#define XPIDER_VEC_CVTPD2PS 173u
#define XPIDER_VEC_CVTPS2PD 174u
#define XPIDER_VEC_MINPOSUW 175u
#define XPIDER_VEC_MEMORY 16u
#define XPIDER_VEC_VALID(kind) ((kind) <= XPIDER_VEC_EQ16 || \
    ((kind) >= XPIDER_VEC_GT8 && (kind) <= XPIDER_VEC_LAST) || \
    ((kind) >= XPIDER_VEC_SAT_FIRST && (kind) <= XPIDER_VEC_COUNT_SHIFT_LAST) || \
    ((kind) >= XPIDER_VEC_HORIZONTAL_FIRST && (kind) <= XPIDER_VEC_MULHRSW) || \
    ((kind) >= XPIDER_VEC_SSE41_FIRST && (kind) <= XPIDER_VEC_SSE41_LAST) || \
    ((kind) >= XPIDER_VEC_WIDEN_FIRST && (kind) <= XPIDER_VEC_WIDEN_LAST) || \
    (kind) == XPIDER_VEC_CVTPD2PS || (kind) == XPIDER_VEC_CVTPS2PD || \
    (kind) == XPIDER_VEC_MINPOSUW)
XPIDER_API int xpider_xmm_alu(xpider_cpu *cpu, uint64_t operand,
                              unsigned reg, uint64_t mode);
/* PTEST is flag-changing and reads an aligned m128 or an XMM register. */
XPIDER_API int xpider_xmm_ptest(xpider_cpu *cpu, uint64_t operand,
                                unsigned reg, uint64_t memory);
/* Immediate SSE2 register shift; explicit kind and unmasked imm8 count. */
#define XPIDER_SHIFT_R16 0u
#define XPIDER_SHIFT_A16 1u
#define XPIDER_SHIFT_L16 2u
#define XPIDER_SHIFT_R32 3u
#define XPIDER_SHIFT_A32 4u
#define XPIDER_SHIFT_L32 5u
#define XPIDER_SHIFT_R64 6u
#define XPIDER_SHIFT_L64 7u
#define XPIDER_SHIFT_RDQ 8u
#define XPIDER_SHIFT_LDQ 9u
#define XPIDER_SHIFT_LAST XPIDER_SHIFT_LDQ
XPIDER_API int xpider_xmm_shift(xpider_cpu *cpu, uint64_t count,
                                unsigned reg, uint64_t kind);
/* Packed shuffle mode: imm8, kind in bits 8..9, memory in bit 10. */
#define XPIDER_SHUFFLE_D 0u
#define XPIDER_SHUFFLE_HW 1u
#define XPIDER_SHUFFLE_LW 2u
#define XPIDER_SHUFFLE_MEMORY 0x400u
XPIDER_API int xpider_xmm_shuffle(xpider_cpu *cpu, uint64_t operand,
                                  unsigned reg, uint64_t mode);
/* Packed FP shuffle: imm8, double lanes in bit 8, memory in bit 9. */
#define XPIDER_FP_SHUFFLE_PD 0x100u
#define XPIDER_FP_SHUFFLE_MEMORY 0x200u
XPIDER_API int xpider_xmm_fp_shuffle(xpider_cpu *cpu, uint64_t operand,
                                     unsigned reg, uint64_t mode);
/* Legacy byte alignment: imm8 and memory in bit 8. */
#define XPIDER_ALIGNR_MEMORY 0x100u
XPIDER_API int xpider_xmm_alignr(xpider_cpu *cpu, uint64_t operand,
                                 unsigned reg, uint64_t mode);
/* Legacy blend: imm8, kind 0..5 in bits 8..10, memory in bit 11.
 * Kinds 0..2 are PS/PD/W immediate; 3..5 are VB/VPS/VPD with XMM0. */
#define XPIDER_BLEND_MEMORY 0x800u
#define XPIDER_BLEND_VALID(mode) ((mode) <= 0x5FFu && \
    ((mode) < 0x300u || ((mode) & 0xFFu) == 0))
XPIDER_API int xpider_xmm_blend(xpider_cpu *cpu, uint64_t operand,
                                unsigned reg, uint64_t mode);
/* Half move: high destination/source in bit 0, operation in bits 1..2. */
#define XPIDER_HALF_REG 0u
#define XPIDER_HALF_LOAD 2u
#define XPIDER_HALF_STORE 4u
XPIDER_API int xpider_xmm_half_move(xpider_cpu *cpu, uint64_t operand,
                                   unsigned reg, uint64_t mode);
/* Packed duplication: even/odd dwords (0/1) or low qword (2), memory bit 2. */
#define XPIDER_DUP_MEMORY 4u
XPIDER_API int xpider_xmm_duplicate(xpider_cpu *cpu, uint64_t operand,
                                   unsigned reg, uint64_t mode);
/* Narrowing pack: kind in bits 0..1, memory source in bit 2. */
#define XPIDER_PACK_SSWB 0u
#define XPIDER_PACK_USWB 1u
#define XPIDER_PACK_SSDW 2u
#define XPIDER_PACK_MEMORY 4u
XPIDER_API int xpider_xmm_pack(xpider_cpu *cpu, uint64_t operand,
                               unsigned reg, uint64_t mode);
/* Interleave: low/high half in bit 2, log2(bytes per lane) in bits 0..1,
 * memory source in bit 3. */
#define XPIDER_UNPACK_HIGH 4u
#define XPIDER_UNPACK_MEMORY 8u
#define XPIDER_UNPACK_LAST 7u
XPIDER_API int xpider_xmm_unpack(xpider_cpu *cpu, uint64_t operand,
                                 unsigned reg, uint64_t mode);
/* Scalar-lane transfer: imm8 in bits 0..7, operation in bits 8..9.
 * Insertion takes a GPR index or guest address; extraction and sign masks
 * take an XMM index and write the zero-extended scalar destination.
 * For mask modes 0..2 in the low byte select bytes/dwords/qwords. */
#define XPIDER_SCALAR_INSERT_REG 0u
#define XPIDER_SCALAR_INSERT_MEM 0x100u
#define XPIDER_SCALAR_EXTRACT 0x200u
#define XPIDER_SCALAR_BYTE_MASK 0x300u
#define XPIDER_SCALAR_DWORD_MASK 0x301u
#define XPIDER_SCALAR_QWORD_MASK 0x302u
XPIDER_API int xpider_xmm_scalar(xpider_cpu *cpu, uint64_t operand,
                                 unsigned reg, uint64_t mode);
/* The three pieces of state an emitted block operates on. A block that ends in
 * a branch writes the next instruction's address here. */
XPIDER_API uint64_t *xpider_register_file(xpider_cpu *cpu);
XPIDER_API unsigned *xpider_flags_word(xpider_cpu *cpu);
XPIDER_API uint64_t *xpider_rip_pointer(xpider_cpu *cpu);

/* Code generation: 1 when the platform can allocate executable memory and
 * run the emitted sample, 0 when it cannot, negative on a wrong result. */
XPIDER_API int xpider_codegen_selfcheck(void);

/* Returns the instructions that completed. Stops on HLT, on the step limit or
 * on the first fault, which xpider_fault() then reports. */
XPIDER_API long xpider_run(xpider_cpu *cpu, long max_steps);

#define XPIDER_FLAG_CF 1u
#define XPIDER_FLAG_PF 2u
#define XPIDER_FLAG_ZF 4u
#define XPIDER_FLAG_SF 8u
#define XPIDER_FLAG_OF 16u

#endif
