// Testbench: random inputs, compare naive vs full output bit-exact.
#include "kyber_ntt_naive.h"
#include "kyber_ntt_full.h"
#include <stdio.h>
#include <stdlib.h>

int main() {{
    int16_t a[KYBER_N], b[KYBER_N];
    int errors = 0;
    for (int t = 0; t < 100; t++) {{
        for (int i = 0; i < KYBER_N; i++) {{
            int16_t v = (int16_t)((rand() % KYBER_Q) - KYBER_Q/2);
            a[i] = v; b[i] = v;
        }}
        kyber_ntt_naive(a);
        kyber_ntt_full(b);
        for (int i = 0; i < KYBER_N; i++) {{
            int16_t da = a[i] % KYBER_Q; if (da < 0) da += KYBER_Q;
            int16_t db = b[i] % KYBER_Q; if (db < 0) db += KYBER_Q;
            if (da != db) {{ errors++; break; }}
        }}
    }}
    printf("KYBER NTT: %s (errors=%d/100)\n", errors == 0 ? "PASS" : "FAIL", errors);
    return errors == 0 ? 0 : 1;
}}
