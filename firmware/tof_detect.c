/* tof_detect.c - see tof_detect.h */
#include "tof_detect.h"

typedef struct {
    int32_t x, y, z;     /* mm */
    int16_t range;       /* mm */
    uint16_t signal;
    uint8_t sensor, zone, gate, obstacle;
} point_t;

static point_t pts[TOF_MAX_POINTS];

static const int16_t HINGES_MM[] = {500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 32000};
#define N_HINGES (sizeof(HINGES_MM) / sizeof(HINGES_MM[0]))

void tof_default_params(tof_params_t *p)
{
    p->min_range_mm = 150;
    p->max_sigma_mm = 100;
    p->h_obstacle_mm = 120;
    p->fit_window_mm = 350;
    p->fit_slope_q12 = 1106; /* 0.27 */
    p->inlier_mm = 70;
    p->min_fit_points = 6;
    p->cluster_radius_mm = 350;
    p->min_points = 2;
    p->veil_range_mm = 350;
    p->veil_signal = 300;
    p->veil_fraction_pct = 35;
    p->veil_guard_mm = 450;
    p->persist_range_mm = 200;
    p->corridor_x0_mm = 0;
    p->corridor_x1_mm = 3000;
    p->corridor_half_width_mm = 1000;
    p->max_jump_mm = 350;
}

void tof_reset(tof_state_t *s)
{
    for (int k = 0; k < TOF_MAX_SENSORS; k++)
        for (int z = 0; z < TOF_MAX_ZONES; z++)
            s->prev_mm[k][z] = TOF_NO_RANGE;
    s->hist_len = 0;
}

static int32_t iabs32(int32_t v) { return v < 0 ? -v : v; }

static int32_t hinge_u(int32_t x, int32_t xh) { return x > xh ? x - xh : 0; }

/* least-squares slope (Q12) of the hinge road model, clipped to [0, max_slope] */
static void fit_road(int n, const uint8_t *use, int16_t max_slope_q12, uint8_t min_pts,
                     int32_t *b_q12, int32_t *xh_mm)
{
    int cnt = 0;
    for (int i = 0; i < n; i++) cnt += use[i];
    *b_q12 = 0;
    *xh_mm = 32000;
    if (cnt < min_pts) return;
    int64_t best = INT64_MAX;
    for (unsigned h = 0; h < N_HINGES; h++) {
        int64_t suu = 0, suz = 0;
        for (int i = 0; i < n; i++) {
            if (!use[i]) continue;
            int64_t u = hinge_u(pts[i].x, HINGES_MM[h]);
            suu += u * u;
            suz += u * pts[i].z;
        }
        int32_t b = 0;
        if (suu > 0) {
            int64_t q = (suz * 4096) / suu;
            b = (int32_t)(q < 0 ? 0 : (q > max_slope_q12 ? max_slope_q12 : q));
        }
        int64_t sse = 0;
        for (int i = 0; i < n; i++) {
            if (!use[i]) continue;
            int64_t r = pts[i].z - (((int64_t)b * hinge_u(pts[i].x, HINGES_MM[h])) >> 12);
            sse += r * r;
        }
        if (sse < best) {
            best = sse;
            *b_q12 = b;
            *xh_mm = HINGES_MM[h];
        }
    }
}

static int32_t road_resid(const point_t *q, int32_t b, int32_t xh)
{
    return q->z - (int32_t)(((int64_t)b * hinge_u(q->x, xh)) >> 12);
}

static int16_t median_mm(const int16_t *v, int n)
{
    int16_t a[3];
    for (int i = 0; i < n; i++) a[i] = v[i];
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (a[j] < a[i]) { int16_t t = a[i]; a[i] = a[j]; a[j] = t; }
    if (n == 1) return a[0];
    if (n == 2) return (int16_t)((a[0] + a[1]) / 2);
    return a[1];
}

tof_result_t tof_step(const tof_sensor_cfg_t *cfg, uint8_t n_sensors,
                      const tof_sensor_frame_t *frames, const tof_params_t *p, tof_state_t *s)
{
    static uint8_t use[TOF_MAX_POINTS];
    tof_result_t res = {0, 0, TOF_NO_RANGE, 0, TOF_NO_RANGE, 0};
    int n = 0;
    uint8_t veil[TOF_MAX_SENSORS] = {0};
    int max_zones = 1;

    /* 1+2: gating and back-projection */
    for (uint8_t k = 0; k < n_sensors; k++) {
        const tof_sensor_cfg_t *c = &cfg[k];
        int nz = c->rows * c->cols;
        if (nz > max_zones) max_zones = nz;
        int weak_near_zones = 0;
        for (int z = 0; z < nz; z++) {
            int weak_near = 0;
            for (int j = 0; j < c->targets; j++) {
                const tof_target_t *t = &frames[k].zone[z][j];
                if (t->dist_mm == TOF_NO_RANGE || t->status == TOF_STATUS_NONE) continue;
                point_t *q = &pts[n++];
                q->x = c->pos_mm[0] + (((int32_t)t->dist_mm * c->dir_q14[z][0]) >> 14);
                q->y = c->pos_mm[1] + (((int32_t)t->dist_mm * c->dir_q14[z][1]) >> 14);
                q->z = c->pos_mm[2] + (((int32_t)t->dist_mm * c->dir_q14[z][2]) >> 14);
                q->range = t->dist_mm;
                q->signal = t->signal;
                q->sensor = k;
                q->zone = (uint8_t)z;
                q->gate = t->status == TOF_STATUS_VALID && t->dist_mm >= p->min_range_mm &&
                          t->sigma_mm <= p->max_sigma_mm;
                if (t->status == TOF_STATUS_VALID && t->dist_mm < p->veil_range_mm && t->signal < p->veil_signal)
                    weak_near = 1;
            }
            weak_near_zones += weak_near;
        }
        /* 5: near-field veil (spray, fog, dirt film) */
        veil[k] = nz > 1 && weak_near_zones * 100 >= p->veil_fraction_pct * nz;
        if (veil[k]) res.degraded = 1;
    }
    for (int i = 0; i < n; i++)
        if (veil[pts[i].sensor] && pts[i].range < p->veil_guard_mm && pts[i].signal < p->veil_signal)
            pts[i].gate = 0;

    /* 3: road model */
    for (int i = 0; i < n; i++) {
        int32_t lim = p->fit_window_mm + (int32_t)(((int64_t)p->fit_slope_q12 * hinge_u(pts[i].x, 500)) >> 12);
        use[i] = pts[i].gate && pts[i].x > 300 && pts[i].x < 4500 && pts[i].z < lim;
    }
    int32_t b, xh;
    fit_road(n, use, p->fit_slope_q12, p->min_fit_points, &b, &xh);
    int inl = 0;
    for (int i = 0; i < n; i++) {
        uint8_t u = use[i] && iabs32(road_resid(&pts[i], b, xh)) < p->inlier_mm;
        use[i] = u;
        inl += u;
    }
    if (inl >= p->min_fit_points) fit_road(n, use, p->fit_slope_q12, p->min_fit_points, &b, &xh);

    /* 4 + 6: obstacle test, corridor and persistence */
    int16_t cur[TOF_MAX_SENSORS][TOF_MAX_ZONES];
    for (int k = 0; k < TOF_MAX_SENSORS; k++)
        for (int z = 0; z < TOF_MAX_ZONES; z++) cur[k][z] = TOF_NO_RANGE;
    for (int i = 0; i < n; i++) {
        point_t *q = &pts[i];
        q->obstacle = 0;
        if (!q->gate || road_resid(q, b, xh) <= p->h_obstacle_mm) continue;
        const tof_sensor_cfg_t *c = &cfg[q->sensor];
        int r0 = q->zone / c->cols, c0 = q->zone % c->cols;
        uint8_t persistent = 0;
        for (int r = r0 - 1; r <= r0 + 1; r++)
            for (int cc = c0 - 1; cc <= c0 + 1; cc++) {
                if (r < 0 || cc < 0 || r >= c->rows || cc >= c->cols) continue;
                int16_t pr = s->prev_mm[q->sensor][r * c->cols + cc];
                if (pr != TOF_NO_RANGE && iabs32(pr - q->range) <= p->persist_range_mm) persistent = 1;
            }
        if (q->range < cur[q->sensor][q->zone]) cur[q->sensor][q->zone] = q->range;
        int in_corr = q->x >= p->corridor_x0_mm && q->x <= p->corridor_x1_mm &&
                      iabs32(q->y) <= p->corridor_half_width_mm;
        q->obstacle = in_corr && persistent;
    }
    for (int k = 0; k < TOF_MAX_SENSORS; k++)
        for (int z = 0; z < TOF_MAX_ZONES; z++) s->prev_mm[k][z] = cur[k][z];

    /* 7: clustering */
    int32_t r2 = (int32_t)p->cluster_radius_mm * p->cluster_radius_mm;
    int need = max_zones == 1 ? 1 : p->min_points;
    int32_t best = TOF_NO_RANGE;
    for (int i = 0; i < n; i++) {
        if (!pts[i].obstacle) continue;
        int support = 0;
        for (int j = 0; j < n; j++) {
            if (!pts[j].obstacle) continue;
            int32_t dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y;
            if (dx * dx + dy * dy <= r2) support++;
        }
        if (support >= need) {
            res.n_obstacle++;
            if (pts[i].x < best) best = pts[i].x;
        }
    }
    if (res.n_obstacle) {
        res.raw_present = 1;
        res.raw_distance_mm = (int16_t)best;
    }

    /* 8: 2-of-3 temporal confirmation */
    if (s->hist_len == 3) {
        s->hist_mm[0] = s->hist_mm[1];
        s->hist_mm[1] = s->hist_mm[2];
        s->hist_len = 2;
    }
    s->hist_mm[s->hist_len++] = res.raw_present ? res.raw_distance_mm : TOF_NO_RANGE;
    int16_t v[3];
    int m = 0;
    for (int i = 0; i < s->hist_len; i++)
        if (s->hist_mm[i] != TOF_NO_RANGE) v[m++] = s->hist_mm[i];
    if (m >= 2) {
        int16_t med = median_mm(v, m);
        int ok = 0;
        for (int i = 0; i < m; i++) ok += iabs32(v[i] - med) <= p->max_jump_mm;
        if (ok >= 2) {
            res.present = 1;
            res.distance_mm = med;
        }
    }
    return res;
}
