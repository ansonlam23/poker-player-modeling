// slumbot2019 uses glibc's reentrant drand48_r, which macOS doesn't have.
// erand48 keeps its state in the array we pass, so it's reentrant too.
#ifndef DRAND48_COMPAT_H
#define DRAND48_COMPAT_H
#ifdef __APPLE__
#include <stdlib.h>

struct drand48_data {
  unsigned short x[3];
};

static inline int srand48_r(long seed, struct drand48_data *buf) {
  buf->x[0] = 0x330E;
  buf->x[1] = (unsigned short)seed;
  buf->x[2] = (unsigned short)(seed >> 16);
  return 0;
}

static inline int drand48_r(struct drand48_data *buf, double *result) {
  *result = erand48(buf->x);
  return 0;
}
#endif
#endif
