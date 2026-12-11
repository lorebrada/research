/*
 * kvsim: the stochastic, finite version of the saturated KV-cache admission model.
 *
 * One GPU with M tokens of KV-cache memory serves an infinite backlog of requests.
 * A request with prompt length P and output length L occupies P + 1 + j tokens at
 * decoding stage j = 0, ..., L - 1 (Ao, Dong, Luo and Simchi-Levi, arXiv:2606.15555).
 * Each iteration:
 *   1. execute: every active request advances one stage; a request at its last stage
 *      completes and frees its memory;
 *   2. evict:   while memory exceeds M, evict the least-progressed active request
 *      (smallest stage; among equals the most recently admitted) and put it at the
 *      front of the waiting queue (a binary heap finds it in logarithmic time);
 *   3. admit:   while the request at the head of the queue fits, admit it (FCFS, no
 *      skipping).
 * Eviction semantics: "restart" (the evicted request loses its progress, as in Ao et al.)
 * or "resume" (it keeps its generated tokens and is readmitted at its stage, with
 * footprint P + 1 + j, as vLLM's recompute preemption does).
 *
 * Requests are drawn uniformly at random from a table of (P, L) pairs read from a binary
 * file of int32 pairs, so a trace is resampled with replacement.
 *
 * usage: kvsim pairs.bin M iters burnin seed semantics(0=restart,1=resume) [series.bin every]
 * prints one line of JSON with the summary statistics.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double sqrt_safe(double x) { return x > 0 ? sqrt(x) : 0.0; }

typedef struct { int32_t p, l, j; int64_t t_adm, key, seq; } req_t;

/* Active requests form a binary heap ordered by least progress. Every active request advances
 * one stage per iteration, so the order by current stage j is the order by key = (stage at
 * admission) - (admission iteration), which never changes; ties go to the latest admission. */
static inline int before(const req_t *a, const req_t *b) {
    if (a->key != b->key) return a->key < b->key;
    if (a->t_adm != b->t_adm) return a->t_adm > b->t_adm;
    return a->seq > b->seq;
}
static void sift_down(req_t *h, int64_t n, int64_t i) {
    for (;;) {
        int64_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && before(&h[l], &h[m])) m = l;
        if (r < n && before(&h[r], &h[m])) m = r;
        if (m == i) return;
        req_t t = h[i]; h[i] = h[m]; h[m] = t; i = m;
    }
}
static void sift_up(req_t *h, int64_t i) {
    while (i > 0) {
        int64_t parent = (i - 1) / 2;
        if (!before(&h[i], &h[parent])) return;
        req_t t = h[i]; h[i] = h[parent]; h[parent] = t; i = parent;
    }
}
static void heapify(req_t *h, int64_t n) {
    for (int64_t i = n / 2 - 1; i >= 0; i--) sift_down(h, n, i);
}

/* double the ring buffer of waiting (evicted) requests, keeping their order */
static req_t *grow_queue(req_t *q, int64_t *qcap, int64_t *qh, int64_t qn) {
    int64_t nc = *qcap * 2;
    req_t *nq = malloc(sizeof(req_t) * nc);
    if (!nq) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (int64_t i = 0; i < qn; i++) nq[i] = q[(*qh + i) % *qcap];
    free(q);
    *qcap = nc; *qh = 0;
    return nq;
}

static uint64_t s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next_u64(void) {               /* xoshiro256** */
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return result;
}
static void seed_rng(uint64_t x) {             /* splitmix64 */
    for (int i = 0; i < 4; i++) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: kvsim pairs.bin M iters burnin seed semantics [series.bin every]\n");
        return 2;
    }
    const char *path = argv[1];
    const int64_t M = atoll(argv[2]);
    const int64_t iters = atoll(argv[3]);
    const int64_t burnin = atoll(argv[4]);
    seed_rng((uint64_t)atoll(argv[5]));
    const int resume = atoi(argv[6]);
    FILE *series = NULL; int64_t every = 0;
    if (argc >= 9) { series = fopen(argv[7], "wb"); every = atoll(argv[8]); }

    FILE *f = fopen(path, "rb");
    if (!f) { perror("pairs"); return 1; }
    fseek(f, 0, SEEK_END); long bytes = ftell(f); fseek(f, 0, SEEK_SET);
    int64_t npairs = bytes / 8;
    int32_t *pairs = malloc(bytes);
    if (fread(pairs, 1, bytes, f) != (size_t)bytes) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    for (int64_t i = 0; i < npairs; i++)
        if (pairs[2 * i] + pairs[2 * i + 1] >= M) { fprintf(stderr, "request larger than memory\n"); return 1; }

    int64_t cap = 1 << 16;
    req_t *act = malloc(sizeof(req_t) * cap); int64_t nact = 0;
    int64_t qcap = 1 << 16;                      /* ring buffer of evicted requests */
    req_t *q = malloc(sizeof(req_t) * qcap); int64_t qh = 0, qn = 0;
    req_t head; int have_head = 0;
    int64_t seq = 0;                             /* admission order, the last tie-breaker */
    int64_t used = 0;

    /* statistics over the measured window */
    int64_t done = 0, evictions = 0, admitted = 0, lost_steps = 0, recompute = 0, sum_evicted_stage = 0;
    double sum_used = 0, sum_act = 0, sum_used2 = 0;
    int64_t windows_with_evict = 0;

    for (int64_t n = 0; n < iters; n++) {
        int measure = n >= burnin;
        /* 1. execute */
        int64_t w = 0;
        for (int64_t i = 0; i < nact; i++) {
            req_t r = act[i];
            r.j += 1;
            if (r.j >= r.l) {                     /* completes */
                used -= (int64_t)r.p + r.j;       /* it held p + 1 + (j - 1) = p + j */
                if (measure) done++;
                continue;
            }
            used += 1;                            /* grows by one token */
            act[w++] = r;
        }
        if (w != nact) heapify(act, w);     /* removals from the middle break the heap order */
        nact = w;
        /* 2. evict least-progressed first */
        int64_t ev_now = 0;
        while (used > M) {
            req_t r = act[0];
            used -= (int64_t)r.p + 1 + r.j;
            act[0] = act[--nact];
            sift_down(act, nact, 0);
            if (measure) { recompute += (int64_t)r.p + (resume ? r.j : 0); sum_evicted_stage += r.j; }
            if (!resume) { if (measure) lost_steps += r.j; r.j = 0; }
            /* push to the front of the queue (before any pending head) */
            if (have_head) {                      /* the head goes back into the ring first */
                if (qn == qcap) q = grow_queue(q, &qcap, &qh, qn);
                qh = (qh - 1 + qcap) % qcap; q[qh] = head; qn++; have_head = 0;
            }
            if (qn == qcap) q = grow_queue(q, &qcap, &qh, qn);
            qh = (qh - 1 + qcap) % qcap; q[qh] = r; qn++;
            ev_now++;
        }
        if (measure) { evictions += ev_now; if (ev_now) windows_with_evict++; }
        /* 3. admit FCFS */
        for (;;) {
            if (!have_head) {
                if (qn > 0) { head = q[qh]; qh = (qh + 1) % qcap; qn--; }
                else {
                    int64_t k = (int64_t)(next_u64() % (uint64_t)npairs);
                    head.p = pairs[2 * k]; head.l = pairs[2 * k + 1]; head.j = 0;
                }
                have_head = 1;
            }
            int64_t need = (int64_t)head.p + 1 + head.j;
            if (used + need > M) break;
            head.t_adm = n;
            head.key = (int64_t)head.j - n;
            head.seq = seq++;
            if (nact == cap) { cap *= 2; act = realloc(act, sizeof(req_t) * cap); }
            act[nact] = head; sift_up(act, nact); nact++;
            used += need; have_head = 0;
            if (measure) admitted++;
        }
        if (measure) { sum_used += (double)used; sum_used2 += (double)used * used; sum_act += nact; }
        if (series && n % every == 0) {
            float rec[3] = {(float)used, (float)nact, (float)ev_now};
            fwrite(rec, sizeof(float), 3, series);
        }
    }
    int64_t win = iters - burnin;
    double mu = sum_used / win;
    printf("{\"iters\": %lld, \"completions_per_iter\": %.9g, \"evictions_per_iter\": %.9g, "
           "\"admissions_per_iter\": %.9g, \"lost_steps_per_iter\": %.9g, \"mean_used\": %.9g, "
           "\"sd_used\": %.9g, \"mean_active\": %.9g, \"frac_iters_with_eviction\": %.9g, "
           "\"recompute_tokens_per_iter\": %.9g, \"mean_evicted_stage\": %.9g}\n",
           (long long)win, (double)done / win, (double)evictions / win, (double)admitted / win,
           (double)lost_steps / win, mu, sqrt_safe(sum_used2 / win - mu * mu), sum_act / win,
           (double)windows_with_evict / win, (double)recompute / win,
           evictions ? (double)sum_evicted_stage / evictions : 0.0);
    if (series) fclose(series);
    return 0;
}
