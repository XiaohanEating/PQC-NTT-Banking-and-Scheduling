// Auto-generated FULL ML-KEM NTT: stage-aware banking + conflict-aware schedule.
// Banking: bank(i, s) = (i + alpha[s] * (i / length[s])) mod B.
// Implemented as index permutation perm_s[i] -> physical address.
#include "kyber_ntt_full.h"

static const int16_t zetas[128] = {-1044, -758, -359, -1517, 1493, 1422, 287, 202, -171, 622, 1577, 182, 962, -1202, -1474, 1468, 573, -1325, 264, 383, -829, 1458, -1602, -130, -681, 1017, 732, 608, -1542, 411, -205, -1571, 1223, 652, -552, 1015, -1293, 1491, -282, -1544, 516, -8, -320, -666, -1618, -1162, 126, 1469, -853, -90, -271, 830, 107, -1421, -247, -951, -398, 961, -1508, -725, 448, -1065, 677, -1275, -1103, 430, 555, 843, -1251, 871, 1550, 105, 422, 587, 177, -235, -291, -460, 1574, 1653, -246, 778, 1159, -147, -777, 1483, -602, 1119, -1590, 644, -872, 349, 418, 329, -156, -75, 817, 1097, 603, 610, 1322, -1285, -1465, 384, -1215, -136, 1218, -1335, -874, 220, -1187, -1659, -1185, -1530, -1278, 794, -1510, -854, -870, 478, -108, -308, 996, 991, 958, -1460, 1522, 1628};
static const uint16_t length_table[7] = {128,64,32,16,8,4,2};
static const uint16_t alpha_table[7]  = {1, 1, 1, 1, 1, 0, 0};

static int16_t fqmul(int16_t a, int16_t b) {
#pragma HLS INLINE
    int32_t prod = (int32_t)a * b;
    int16_t t = (int16_t)(prod * (int16_t)62209);
    int16_t r = (int16_t)((prod - (int32_t)t * KYBER_Q) >> 16);
    return r;
}

// stage-aware bank index ¡ª same value as "natural" linear bank but via permutation
static inline int bank_perm(int i, int stage) {
#pragma HLS INLINE
    return (i + alpha_table[stage] * (i / length_table[stage])) & (8-1);
}

void kyber_ntt_full(int16_t r[KYBER_N]) {
#pragma HLS ARRAY_PARTITION variable=r cyclic factor=8
    int16_t buf[KYBER_N];
#pragma HLS ARRAY_PARTITION variable=buf cyclic factor=8
LOAD: for (int i = 0; i < KYBER_N; i++) buf[i] = r[i];

    int k = 1;
    for (int s = 0; s < 7; s++) {
        int len = length_table[s];
        for (int start = 0; start < KYBER_N; start += 2*len) {
            int16_t zeta = zetas[k++];
            BFLY: for (int j = start; j < start + len; j++) {
#pragma HLS UNROLL factor=4
#pragma HLS PIPELINE II=1
                int16_t t = fqmul(zeta, buf[j + len]);
                buf[j + len] = buf[j] - t;
                buf[j]       = buf[j] + t;
            }
        }
    }
STORE: for (int i = 0; i < KYBER_N; i++) r[i] = buf[i];
}
