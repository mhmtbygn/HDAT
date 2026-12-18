/* Iterated maps and ODE integrators for schemes S7-S10 (compiled on first import by hdat/fastmaps.py).
   Every routine has a pure-Python twin in fastmaps.py that gives the same numbers; C is used only for speed. */
#include <math.h>

/* S7 Guesmi et al. (2016): Lorenz system, classical RK4. out holds n rows of (x, y, z). */
void lorenz_rk4(double x, double y, double z, double a, double b, double c, double h, int transient, int n, double *out) {
    for (int t = 0; t < transient + n; t++) {
        double k1x = a * (y - x), k1y = c * x - y - x * z, k1z = x * y - b * z;
        double x2 = x + h / 2 * k1x, y2 = y + h / 2 * k1y, z2 = z + h / 2 * k1z;
        double k2x = a * (y2 - x2), k2y = c * x2 - y2 - x2 * z2, k2z = x2 * y2 - b * z2;
        double x3 = x + h / 2 * k2x, y3 = y + h / 2 * k2y, z3 = z + h / 2 * k2z;
        double k3x = a * (y3 - x3), k3y = c * x3 - y3 - x3 * z3, k3z = x3 * y3 - b * z3;
        double x4 = x + h * k3x, y4 = y + h * k3y, z4 = z + h * k3z;
        double k4x = a * (y4 - x4), k4y = c * x4 - y4 - x4 * z4, k4z = x4 * y4 - b * z4;
        x += h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x);
        y += h / 6 * (k1y + 2 * k2y + 2 * k3y + k4y);
        z += h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z);
        if (t >= transient) { int i = 3 * (t - transient); out[i] = x; out[i + 1] = y; out[i + 2] = z; }
    }
}

/* S8 Alfarajat et al. (2026): coupled sine-logistic map; returns a = (x + y) / 2 after n0 discarded steps. */
void alfarajat_map(double x, double y, double th, int n0, int n, double *out) {
    const double PI = 3.14159265358979323846;
    for (int t = 0; t < n0 + n; t++) {
        double xn = sin(PI * (4 * th * x * (1 - x) + (1 - th) * sin(PI * y)));
        double yn = sin(PI * (4 * th * y * (1 - y) + (1 - th) * sin(PI * x)));
        x = xn; y = yn;
        if (t >= n0) out[t - n0] = (x + y) / 2;
    }
}

/* S9 Taqi (2026): two-dimensional map as printed (Eq. 2). out holds n rows of (x, y). */
void taqi_map(double x, double y, double r1, double r2, double s1, double s2, int n, double *out) {
    for (int t = 0; t < n; t++) {
        double xn = r1 * x * (1 - x) + s1 * y * y;
        double yn = r2 * y * (1 - y) + s2 * x * x + x * y;
        x = xn; y = yn; out[2 * t] = x; out[2 * t + 1] = y;
    }
}

/* S10 Sun, Wang and Zhao (2026): six-dimensional system, classical RK4. */
static void sun_f(const double *s, const double *d, double *o) {
    o[0] = d[0] * (s[1] - s[0]) + s[3];
    o[1] = d[1] * s[0] - s[0] * s[2] + s[3];
    o[2] = s[0] * s[1] - s[2] - s[3];
    o[3] = -d[2] * (s[0] + s[1]) + s[4];
    o[4] = -s[1] - d[3] * s[4] + s[5];
    o[5] = -d[4] * (s[0] + s[4]);
}

void sun6d_rk4(double *s0, const double *d, double h, int transient, int n, double *out) {
    double s[6], k1[6], k2[6], k3[6], k4[6], tmp[6];
    for (int i = 0; i < 6; i++) s[i] = s0[i];
    for (int t = 0; t < transient + n; t++) {
        sun_f(s, d, k1); for (int i = 0; i < 6; i++) tmp[i] = s[i] + h / 2 * k1[i];
        sun_f(tmp, d, k2); for (int i = 0; i < 6; i++) tmp[i] = s[i] + h / 2 * k2[i];
        sun_f(tmp, d, k3); for (int i = 0; i < 6; i++) tmp[i] = s[i] + h * k3[i];
        sun_f(tmp, d, k4);
        for (int i = 0; i < 6; i++) s[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        if (t >= transient) for (int i = 0; i < 6; i++) out[6 * (t - transient) + i] = s[i];
    }
}

/* Index permutations produced by sequential swaps (exact integer arithmetic; Python twins in fastmaps.py). */
/* Fisher-Yates as in S8: for i = n-1 down to 1 swap p[i] with p[floor(a[i] (i + 1))]. */
void fy_perm(const double *a, long n, long *p) {
    for (long i = 0; i < n; i++) p[i] = i;
    for (long i = n - 1; i >= 1; i--) {
        long j = (long)floor(a[i] * (double)(i + 1)); if (j > i) j = i; if (j < 0) j = 0;
        long t = p[i]; p[i] = p[j]; p[j] = t;
    }
}
/* Swap sequence as in S10: for l = 0 .. n-1 swap p[l] with p[z[l]]. */
void swap_perm(const long *z, long n, long *p) {
    for (long i = 0; i < n; i++) p[i] = i;
    for (long l = 0; l < n; l++) { long j = z[l]; long t = p[l]; p[l] = p[j]; p[j] = t; }
}

/* S12 Arioua et al. (2026): five-dimensional system (1) of the paper, classical RK4. out holds n rows of (x, y, z, u, v). */
static void ar_f(const double *s, const double *p, double *o) {
    o[0] = p[0] * (s[1] - s[0]) + s[1] * s[2];
    o[1] = p[2] * s[0] - s[0] * s[2] + s[1];
    o[2] = s[0] * s[1] - p[1] * s[2];
    o[3] = -s[1] * s[2] + p[3] * s[3];
    o[4] = s[0] * s[2] - p[4] * s[4];
}
void arioua5d_rk4(double *s0, const double *p, double h, int transient, int n, double *out) {
    double s[5], k1[5], k2[5], k3[5], k4[5], tmp[5];
    for (int i = 0; i < 5; i++) s[i] = s0[i];
    for (int t = 0; t < transient + n; t++) {
        ar_f(s, p, k1); for (int i = 0; i < 5; i++) tmp[i] = s[i] + h / 2 * k1[i];
        ar_f(tmp, p, k2); for (int i = 0; i < 5; i++) tmp[i] = s[i] + h / 2 * k2[i];
        ar_f(tmp, p, k3); for (int i = 0; i < 5; i++) tmp[i] = s[i] + h * k3[i];
        ar_f(tmp, p, k4);
        for (int i = 0; i < 5; i++) s[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        if (t >= transient) for (int i = 0; i < 5; i++) out[5 * (t - transient) + i] = s[i];
    }
}
