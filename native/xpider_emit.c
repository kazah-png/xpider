/* Code generation: the first slice.
 *
 * This module owns the two pieces that are risky to get wrong, so that the
 * rest of the emitter can be written against them: executable memory, and the
 * calling convention between the emulator and the code it runs.
 *
 * The emitted code operates on the emulator's own register file (an array of
 * sixteen 64-bit values), never on guest memory directly, and never on the
 * host's own registers as if they were the guest's. Anything the emitter
 * cannot express yet stays with the interpreter.
 *
 * The self-check at the bottom emits a three-instruction function, runs it and
 * verifies the result. It exists so that a platform where executable memory is
 * unavailable fails loudly and early instead of at the first compiled block.
 */
#include "xpider_core.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

/* One page is enough for the blocks this slice emits; later slices grow it. */
#define XPIDER_CODE_BYTES 4096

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

/* The emitted function adds five to the first register of the array it is
 * handed. It loads the register, adds an immediate and stores it back:
 *
 *   mov rax, [rdi]      48 8B 07
 *   add rax, 5          48 83 C0 05
 *   mov [rdi], rax      48 89 07
 *   ret                 C3
 *
 * The first integer argument arrives in RCX on Windows and in RDI elsewhere,
 * so the Windows form starts by copying RCX into RDI and the rest is shared.
 */
static int emit_add_five(unsigned char *code, size_t capacity, size_t *length) {
    size_t position = 0;
#if defined(_WIN32)
    if (capacity < 13) return 0;
    code[position++] = 0x48;          /* mov rdi, rcx */
    code[position++] = 0x89;
    code[position++] = 0xCF;
#else
    if (capacity < 10) return 0;
#endif
    code[position++] = 0x48;          /* mov rax, [rdi] */
    code[position++] = 0x8B;
    code[position++] = 0x07;
    code[position++] = 0x48;          /* add rax, 5 */
    code[position++] = 0x83;
    code[position++] = 0xC0;
    code[position++] = 0x05;
    code[position++] = 0x48;          /* mov [rdi], rax */
    code[position++] = 0x89;
    code[position++] = 0x07;
    code[position++] = 0xC3;          /* ret */
    *length = position;
    return 1;
}

#define XPIDER_CODEGEN_OK 1
#define XPIDER_CODEGEN_NO_MEMORY 0
#define XPIDER_CODEGEN_BAD_EMIT (-1)
#define XPIDER_CODEGEN_WRONG_RESULT (-2)

/* Emit, run and verify the sample function. Returns 1 when the platform can
 * generate and execute code at all. */
int xpider_codegen_selfcheck(void) {
    unsigned char code[16];
    size_t length = 0;
    void *block;
    uint64_t registers[16];
    void (*function)(uint64_t *);
    if (!emit_add_five(code, sizeof code, &length)) return XPIDER_CODEGEN_BAD_EMIT;
    block = executable_memory(XPIDER_CODE_BYTES);
    if (block == NULL) return XPIDER_CODEGEN_NO_MEMORY;
    for (size_t index = 0; index < length; index++)
        ((unsigned char *)block)[index] = code[index];
    registers[0] = 7;
    function = (void (*)(uint64_t *))block;
    function(registers);
    release_executable_memory(block, XPIDER_CODE_BYTES);
    return registers[0] == 12 ? XPIDER_CODEGEN_OK : XPIDER_CODEGEN_WRONG_RESULT;
}
