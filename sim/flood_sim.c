/* Hyderabad local-inertial flood simulator (guide C7.2, Bates et al. 2010), grown from reference/inertial_seed.c.

   Adds to the seed: real terrain and per-cell Manning n; SCS Curve Number runoff on cumulative rain (C7.3);
   drains as a sink (C7.9); lakes as DEM depressions with an initial stage; open (free-outflow) boundaries;
   a mass-conserving outflow limiter instead of clipping negative depth (CLAUDE.md trap 8); a Froude limiter;
   a double-precision mass balance; depth and speed output every 15 min.

   Build:  cc -O3 -o sim/flood_sim sim/flood_sim.c -lm
   Run:    sim/flood_sim <run_dir>
   <run_dir> holds params.txt and float32/uint8 raw arrays written by scripts/sim_lib.py. It gets
   depth_cm.i16, speed_cms.i16 (T x NY x NX, row-major, north-up) and result.txt (mass balance). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int NX, NY, T_RAIN, T_OUT, CLOSED = 0, DRAIN_MODE = 0;
static double DX = 150, OUT_EVERY = 900, RAIN_STEP = 900, CFL = 0.7, DT_MAX = 30, LAMBDA = 0.2, EDGE_DROP = 0.15, BACKWATER = 0.3;
static char DIR[1024];

static void *load(const char *name, size_t elem, size_t n) {
    char p[1200]; snprintf(p, sizeof p, "%s/%s", DIR, name);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
    void *a = malloc(elem * n);
    if (fread(a, elem, n, f) != n) { fprintf(stderr, "short read %s\n", p); exit(2); }
    fclose(f); return a;
}

static void params(void) {
    char p[1200], k[64]; double v; snprintf(p, sizeof p, "%s/params.txt", DIR);
    FILE *f = fopen(p, "r"); if (!f) { fprintf(stderr, "no params.txt\n"); exit(2); }
    while (fscanf(f, "%63s %lf", k, &v) == 2) {
        if (!strcmp(k, "nx")) NX = (int)v; else if (!strcmp(k, "ny")) NY = (int)v;
        else if (!strcmp(k, "t_rain")) T_RAIN = (int)v; else if (!strcmp(k, "t_out")) T_OUT = (int)v;
        else if (!strcmp(k, "dx")) DX = v; else if (!strcmp(k, "closed")) CLOSED = (int)v;
        else if (!strcmp(k, "cfl")) CFL = v; else if (!strcmp(k, "dt_max")) DT_MAX = v;
        else if (!strcmp(k, "lambda")) LAMBDA = v; else if (!strcmp(k, "edge_drop")) EDGE_DROP = v;
        else if (!strcmp(k, "drain_mode")) DRAIN_MODE = (int)v; else if (!strcmp(k, "backwater_m")) BACKWATER = v;
    }
    fclose(f);
}

static inline double scs_q(double P, double S) { double ia = LAMBDA * S; return P > ia ? (P - ia) * (P - ia) / (P - ia + S) : 0; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: flood_sim <run_dir>\n"); return 1; }
    snprintf(DIR, sizeof DIR, "%s", argv[1]);
    params();
    const size_t N = (size_t)NX * NY;
    float *z = load("bed.f32", 4, N), *n = load("manning.f32", 4, N), *cn = load("cn.f32", 4, N);
    float *drain = load("drain_mmph.f32", 4, N), *h0 = load("h0.f32", 4, N);
    float *rain = load("rain.f32", 4, (size_t)T_RAIN * N);           /* mm per rain step, per cell */
    double *h = calloc(N, 8), *qx = calloc((size_t)NY * (NX + 1), 8), *qy = calloc((size_t)(NY + 1) * NX, 8);
    double *S = malloc(N * 8), *Pc = calloc(N, 8), *Qc = calloc(N, 8), *src = calloc(N, 8), *fac = malloc(N * 8);
    double *dsink = malloc(N * 8), *hmax = calloc(N, 8);
    /* drain_mode 0: drains delete water (guide C7.9). drain_mode 1: drains carry it to the nearest receiving cell
       (nala, DEM channel or lake, index in drain_to.i32) and stop when that receiver backs up to street level. */
    int *dto = DRAIN_MODE == 1 ? load("drain_to.i32", 4, N) : NULL;
    for (size_t c = 0; c < N; c++) { h[c] = h0[c]; S[c] = 25400.0 / fmax(cn[c], 1.0) - 254.0; dsink[c] = drain[c] / 1000.0 / 3600.0; }

    char p[1200];
    snprintf(p, sizeof p, "%s/depth_cm.i16", DIR); FILE *fd = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/speed_cms.i16", DIR); FILE *fs = fopen(p, "wb");
    short *ob = malloc(N * 2);

    const double g = 9.81, A = DX * DX;
    double V0 = 0; for (size_t c = 0; c < N; c++) V0 += h[c] * A;
    double rain_in = 0, excess_in = 0, drain_out = 0, drain_moved = 0, bnd_out = 0, neg_fix = 0;
    double t = 0, t_end = T_OUT * OUT_EVERY, next_out = OUT_EVERY; long steps = 0; int rstep = -1, nout = 0;
    double max_speed_seen = 0;

    while (t < t_end - 1e-6) {
        /* ---- rain step change: runoff excess for this 15-min block, spread evenly over the block */
        int rs = (int)floor(t / RAIN_STEP + 1e-9);
        if (rs != rstep) {
            rstep = rs;
            for (size_t c = 0; c < N; c++) {
                double r = rs < T_RAIN ? rain[(size_t)rs * N + c] : 0;
                double q0 = scs_q(Pc[c], S[c]); Pc[c] += r; double q1 = scs_q(Pc[c], S[c]);
                Qc[c] = q1;
                src[c] = (q1 - q0) / 1000.0 / RAIN_STEP;   /* m/s */
                rain_in += r / 1000.0 * A;
            }
        }
        /* ---- time step (CFL on the deepest water) */
        double hm = 0.01; for (size_t c = 0; c < N; c++) if (h[c] > hm) hm = h[c];
        double dt = CFL * DX / sqrt(g * hm); if (dt > DT_MAX) dt = DT_MAX;
        double nb = fmin(next_out, (rstep + 1) * RAIN_STEP);
        if (t + dt > nb) dt = nb - t;
        if (dt < 1e-3) dt = 1e-3;

        /* ---- momentum (local inertial) on interior x faces: face i sits between cells i-1 and i */
        for (int j = 0; j < NY; j++) for (int i = 0; i <= NX; i++) {
            size_t f = (size_t)j * (NX + 1) + i;
            double za, ha, zb, hb, n2;
            if (i == 0 || i == NX) {                       /* boundary face */
                if (CLOSED) { qx[f] = 0; continue; }
                size_t c = (size_t)j * NX + (i == 0 ? 0 : NX - 1);
                if (i == 0) { zb = z[c]; hb = h[c]; za = z[c] - EDGE_DROP; ha = 0; }
                else { za = z[c]; ha = h[c]; zb = z[c] - EDGE_DROP; hb = 0; }
                n2 = (double)n[c] * n[c];
            } else {
                size_t a = (size_t)j * NX + i - 1, b = a + 1;
                za = z[a]; ha = h[a]; zb = z[b]; hb = h[b]; n2 = 0.25 * ((double)n[a] + n[b]) * ((double)n[a] + n[b]);
            }
            double ea = za + ha, eb = zb + hb, hf = fmax(ea, eb) - fmax(za, zb);
            if (hf > 1e-3) {
                double q = qx[f];
                q = (q - g * hf * dt * (eb - ea) / DX) / (1 + g * dt * n2 * fabs(q) / (hf * hf * cbrt(hf)));
                double qmax = hf * sqrt(g * hf);                      /* Froude <= 1 limiter */
                if (q > qmax) q = qmax; else if (q < -qmax) q = -qmax;
                if (i == 0 && q > 0) q = 0;                            /* boundaries: outflow only */
                if (i == NX && q < 0) q = 0;
                qx[f] = q;
            } else qx[f] = 0;
        }
        for (int j = 0; j <= NY; j++) for (int i = 0; i < NX; i++) {
            size_t f = (size_t)j * NX + i;                            /* face j sits between rows j-1 and j */
            double za, ha, zb, hb, n2;
            if (j == 0 || j == NY) {
                if (CLOSED) { qy[f] = 0; continue; }
                size_t c = (size_t)(j == 0 ? 0 : NY - 1) * NX + i;
                if (j == 0) { zb = z[c]; hb = h[c]; za = z[c] - EDGE_DROP; ha = 0; }
                else { za = z[c]; ha = h[c]; zb = z[c] - EDGE_DROP; hb = 0; }
                n2 = (double)n[c] * n[c];
            } else {
                size_t a = (size_t)(j - 1) * NX + i, b = a + NX;
                za = z[a]; ha = h[a]; zb = z[b]; hb = h[b]; n2 = 0.25 * ((double)n[a] + n[b]) * ((double)n[a] + n[b]);
            }
            double ea = za + ha, eb = zb + hb, hf = fmax(ea, eb) - fmax(za, zb);
            if (hf > 1e-3) {
                double q = qy[f];
                q = (q - g * hf * dt * (eb - ea) / DX) / (1 + g * dt * n2 * fabs(q) / (hf * hf * cbrt(hf)));
                double qmax = hf * sqrt(g * hf);
                if (q > qmax) q = qmax; else if (q < -qmax) q = -qmax;
                if (j == 0 && q > 0) q = 0;
                if (j == NY && q < 0) q = 0;
                qy[f] = q;
            } else qy[f] = 0;
        }
        /* ---- outflow limiter: a cell may not send out more water than it holds (+ this step's source) */
        for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) {
            size_t c = (size_t)j * NX + i;
            double qw = qx[(size_t)j * (NX + 1) + i], qe = qx[(size_t)j * (NX + 1) + i + 1];
            double qn = qy[(size_t)j * NX + i], qs = qy[(size_t)(j + 1) * NX + i];
            double out = (qw < 0 ? -qw : 0) + (qe > 0 ? qe : 0) + (qn < 0 ? -qn : 0) + (qs > 0 ? qs : 0);
            double avail = h[c] + src[c] * dt;
            double vol = out * dt / DX;
            fac[c] = (vol > avail && vol > 0) ? avail / vol : 1.0;
        }
        for (int j = 0; j < NY; j++) for (int i = 0; i <= NX; i++) {
            size_t f = (size_t)j * (NX + 1) + i; double q = qx[f];
            if (q > 0 && i > 0) qx[f] = q * fac[(size_t)j * NX + i - 1];
            else if (q < 0 && i < NX) qx[f] = q * fac[(size_t)j * NX + i];
        }
        for (int j = 0; j <= NY; j++) for (int i = 0; i < NX; i++) {
            size_t f = (size_t)j * NX + i; double q = qy[f];
            if (q > 0 && j > 0) qy[f] = q * fac[(size_t)(j - 1) * NX + i];
            else if (q < 0 && j < NY) qy[f] = q * fac[(size_t)j * NX + i];
        }
        /* ---- boundary outflow volume */
        if (!CLOSED) {
            for (int j = 0; j < NY; j++) bnd_out += (-qx[(size_t)j * (NX + 1)] + qx[(size_t)j * (NX + 1) + NX]) * dt * DX;
            for (int i = 0; i < NX; i++) bnd_out += (-qy[i] + qy[(size_t)NY * NX + i]) * dt * DX;
        }
        /* ---- continuity + sources and drain sink */
        for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) {
            size_t c = (size_t)j * NX + i;
            double div = (qx[(size_t)j * (NX + 1) + i] - qx[(size_t)j * (NX + 1) + i + 1] + qy[(size_t)j * NX + i] - qy[(size_t)(j + 1) * NX + i]) / DX;
            double hn = h[c] + dt * (src[c] + div);
            excess_in += src[c] * dt * A;
            if (DRAIN_MODE == 0) { double d = fmin(hn > 0 ? hn : 0, dsink[c] * dt); hn -= d; drain_out += d * A; }
            if (hn < 0) { neg_fix += -hn * A; hn = 0; }                 /* should be ~0 thanks to the limiter */
            h[c] = hn;
            if (hn > hmax[c]) hmax[c] = hn;
        }
        if (DRAIN_MODE == 1) {
            for (size_t c = 0; c < N; c++) {
                if (dsink[c] <= 0 || h[c] <= 0 || dto[c] < 0) continue;
                size_t r = (size_t)dto[c];
                double eff = (z[c] - (z[r] + h[r])) / BACKWATER;          /* outfall submerged -> no flow */
                if (eff <= 0) continue; if (eff > 1) eff = 1;
                double d = fmin(h[c], dsink[c] * dt * eff);
                h[c] -= d; h[r] += d; drain_moved += d * A;
                if (h[r] > hmax[r]) hmax[r] = h[r];
            }
        }
        t += dt; steps++;
        /* ---- output */
        if (t >= next_out - 1e-6) {
            for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) {
                size_t c = (size_t)j * NX + i; double v = h[c] * 100; ob[c] = (short)(v > 32767 ? 32767 : v + 0.5);
            }
            fwrite(ob, 2, N, fd);
            for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) {
                size_t c = (size_t)j * NX + i; double s = 0;
                if (h[c] > 0.01) {
                    double ux = 0.5 * (qx[(size_t)j * (NX + 1) + i] + qx[(size_t)j * (NX + 1) + i + 1]) / h[c];
                    double uy = 0.5 * (qy[(size_t)j * NX + i] + qy[(size_t)(j + 1) * NX + i]) / h[c];
                    s = sqrt(ux * ux + uy * uy);
                    double sc = sqrt(9.81 * h[c]); if (s > sc) s = sc;   /* report at most Froude 1, as the solver allows */
                    if (s > max_speed_seen) max_speed_seen = s;
                }
                double v = s * 100; ob[c] = (short)(v > 32767 ? 32767 : v + 0.5);
            }
            fwrite(ob, 2, N, fs);
            nout++; next_out += OUT_EVERY;
        }
    }
    fclose(fd); fclose(fs);
    double V1 = 0; for (size_t c = 0; c < N; c++) V1 += h[c] * A;
    double resid = (V1 - V0) - (excess_in - drain_out - bnd_out);
    double denom = fmax(excess_in, 1e-9);
    snprintf(p, sizeof p, "%s/result.txt", DIR); FILE *fr = fopen(p, "w");
    fprintf(fr, "steps %ld\noutputs %d\nrain_m3 %.3f\nexcess_m3 %.3f\ninfiltrated_m3 %.3f\ndrain_m3 %.3f\ndrain_moved_m3 %.3f\nboundary_out_m3 %.3f\n"
                "storage_start_m3 %.3f\nstorage_end_m3 %.3f\nresidual_m3 %.6f\nneg_fix_m3 %.6f\nmass_error_pct %.6f\nmax_speed_ms %.3f\n",
            steps, nout, rain_in, excess_in, rain_in - excess_in, drain_out, drain_moved, bnd_out, V0, V1, resid, neg_fix,
            100.0 * (fabs(resid) + neg_fix) / fmax(denom, V0 * 1e-3), max_speed_seen);
    fclose(fr);
    snprintf(p, sizeof p, "%s/hmax.f32", DIR); FILE *fm = fopen(p, "wb");
    for (size_t c = 0; c < N; c++) { float v = (float)hmax[c]; fwrite(&v, 4, 1, fm); }
    fclose(fm);
    printf("steps %ld outputs %d excess %.0f m3 drain %.0f boundary %.0f storage %.0f->%.0f residual %.3g neg_fix %.3g\n",
           steps, nout, excess_in, drain_out, bnd_out, V0, V1, resid, neg_fix);
    return 0;
}
