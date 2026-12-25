/* Self-attention over 13 tokens for one ARM core, compiled by fast_attention.py.
   x holds queries, keys and values as (n, T, 3, h, d); out is (n, T, h, d); att is (n, h, T, T).
   The head size d must be a multiple of 16. */
#include <arm_neon.h>
#include <math.h>

#define T 13

/* out[j] = q . rows[j]. Four rows at a time keep enough independent sums to fill the pipelines. */
static inline void dots(const float *q, const float *rows, long stride, long d, float *out) {
  for (int j = 0; j < T; j += 4) {
    int m = T - j < 4 ? T - j : 4;
    float32x4_t s[4][4];
    for (int r = 0; r < m; r++)
      for (int v = 0; v < 4; v++) s[r][v] = vdupq_n_f32(0);
    for (long k = 0; k < d; k += 16) {
      float32x4x4_t a = vld1q_f32_x4(q + k);
      for (int r = 0; r < m; r++) {
        float32x4x4_t b = vld1q_f32_x4(rows + (j + r) * stride + k);
        for (int v = 0; v < 4; v++) s[r][v] = vfmaq_f32(s[r][v], a.val[v], b.val[v]);
      }
    }
    for (int r = 0; r < m; r++)
      out[j + r] = vaddvq_f32(vaddq_f32(vaddq_f32(s[r][0], s[r][1]), vaddq_f32(s[r][2], s[r][3])));
  }
}

/* out = sum over j of c[j * step] * rows[j], storing each output once. */
static inline void combine(const float *c, long step, const float *rows, long stride, long d,
                           float *out) {
  for (long k = 0; k < d; k += 16) {
    float32x4x4_t s = {{vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}};
    for (int j = 0; j < T; j++) {
      float32x4x4_t b = vld1q_f32_x4(rows + j * stride + k);
      for (int v = 0; v < 4; v++) s.val[v] = vfmaq_n_f32(s.val[v], b.val[v], c[j * step]);
    }
    vst1q_f32_x4(out + k, s);
  }
}

/* e^x for x <= 0, after Cephes expf: relative error about 1e-7. */
static inline float32x4_t negative_exp(float32x4_t x) {
  static const float c[] = {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                            1.6666665459e-1f, 5.0000001201e-1f};
  x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
  float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
  x = vfmsq_n_f32(x, n, 0.693359375f);
  x = vfmsq_n_f32(x, n, -2.12194440e-4f);
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  for (int i = 0; i < 5; i++) p = vfmaq_f32(vdupq_n_f32(c[i]), p, x);
  p = vaddq_f32(vfmaq_f32(x, vmulq_f32(x, x), p), vdupq_n_f32(1));
  int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}

void att_forward(const float *x, float *out, float *att, long n, long h, long d) {
  long w = h * d, row = 3 * w;
  float scale = 1 / sqrtf(d);
  for (long b = 0; b < n; b++)
    for (long e = 0; e < h; e++) {
      const float *q = x + b * T * row + e * d, *k = q + w, *v = k + w;
      for (int i = 0; i < T; i++) {
        float s[16], top = -INFINITY, sum = 0, *a = att + ((b * h + e) * T + i) * T;
        dots(q + i * row, k, row, d, s);
        for (int j = 0; j < T; j++) {
          s[j] *= scale;
          top = s[j] > top ? s[j] : top;
        }
        for (int j = T; j < 16; j++) s[j] = top;
        for (int j = 0; j < 16; j += 4)
          vst1q_f32(s + j, negative_exp(vsubq_f32(vld1q_f32(s + j), vdupq_n_f32(top))));
        for (int j = 0; j < T; j++) sum += s[j];
        for (int j = 0; j < T; j++) a[j] = s[j] / sum;
        combine(a, 1, v, row, d, out + (b * T + i) * w + e * d);
      }
    }
}

void att_backward(const float *x, const float *att, const float *grad, float *gx, long n, long h,
                  long d) {
  long w = h * d, row = 3 * w;
  float scale = 1 / sqrtf(d);
  for (long b = 0; b < n; b++)
    for (long e = 0; e < h; e++) {
      const float *q = x + b * T * row + e * d, *k = q + w, *v = k + w;
      const float *g = grad + b * T * w + e * d, *a = att + (b * h + e) * T * T;
      float *gq = gx + b * T * row + e * d, *gk = gq + w, *gv = gk + w, s[T * T];
      for (int i = 0; i < T; i++) {
        float *r = s + i * T, mean = 0;
        dots(g + i * w, v, row, d, r);
        for (int j = 0; j < T; j++) mean += a[i * T + j] * r[j];
        for (int j = 0; j < T; j++) r[j] = scale * a[i * T + j] * (r[j] - mean);
        combine(r, 1, k, row, d, gq + i * row);
      }
      for (int j = 0; j < T; j++) {
        combine(s + j, T, q, row, d, gk + j * row);
        combine(a + j, T, g, w, d, gv + j * row);
      }
    }
}
