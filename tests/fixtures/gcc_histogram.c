/* Build a height-field histogram and reduce it to a weighted score. */
#ifdef HOST_ORACLE
#include <stdio.h>
#endif

static unsigned int bins[16];

static __attribute__((noinline)) unsigned int bucket(unsigned int col, unsigned int row) {
    return ((col * col + row * 3u) ^ (col * row)) & 15u;
}

__attribute__((ms_abi)) unsigned int entry(void) {
    unsigned int row, col;
    for (row = 0; row < 31; ++row)
        for (col = 0; col < 23; ++col)
            ++bins[bucket(col, row)];
    unsigned int total = 0;
    for (unsigned int i = 0; i < 16; ++i)
        total += bins[i] * bins[i] * (i + 1);
    return total;
}

#ifdef HOST_ORACLE
int main(void) {
    printf("%u\n", entry());
    for (unsigned int i = 0; i < 16; ++i)
        printf("%u\n", bins[i]);
    return 0;
}
#endif
