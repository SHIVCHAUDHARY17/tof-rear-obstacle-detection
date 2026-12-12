/*
 * tof_detect.h - rule-based rear obstacle detection for multizone ToF sensors.
 *
 * Fixed-point C99, no malloc, no floating point, no libc calls in the hot path.
 * All lengths are in millimetres, directions are unit vectors in Q14.
 * It is a line-by-line port of tofrear/detect_rule.py + tofrear/temporal.py.
 */
#ifndef TOF_DETECT_H
#define TOF_DETECT_H

#include <stdint.h>

#define TOF_MAX_SENSORS 2
#define TOF_MAX_ZONES 64
#define TOF_MAX_TARGETS 2
#define TOF_MAX_POINTS (TOF_MAX_SENSORS * TOF_MAX_ZONES * TOF_MAX_TARGETS)
#define TOF_NO_RANGE INT16_MAX

#define TOF_STATUS_VALID 0u
#define TOF_STATUS_WEAK 1u
#define TOF_STATUS_NONE 255u

typedef struct {
    int16_t dist_mm;   /* TOF_NO_RANGE if no target */
    uint16_t signal;   /* peak counts */
    uint16_t sigma_mm;
    uint8_t status;
} tof_target_t;

typedef struct {
    tof_target_t zone[TOF_MAX_ZONES][TOF_MAX_TARGETS];
} tof_sensor_frame_t;

typedef struct {
    int16_t pos_mm[3];                    /* mounting position, vehicle frame */
    int16_t dir_q14[TOF_MAX_ZONES][3];    /* zone centre directions */
    uint8_t rows, cols, targets;
} tof_sensor_cfg_t;

typedef struct {
    int16_t min_range_mm;      /* 150 */
    int16_t max_sigma_mm;      /* 100 */
    int16_t h_obstacle_mm;     /* 120 */
    int16_t fit_window_mm;     /* 350 */
    int16_t fit_slope_q12;     /* 0.27 * 4096 */
    int16_t inlier_mm;         /* 70 */
    uint8_t min_fit_points;    /* 6 */
    int16_t cluster_radius_mm; /* 350 */
    uint8_t min_points;        /* 2 (1 for single-zone sensors) */
    int16_t veil_range_mm;     /* 350 */
    uint16_t veil_signal;      /* 300 */
    uint8_t veil_fraction_pct; /* 35 */
    int16_t veil_guard_mm;     /* 450 */
    int16_t persist_range_mm;  /* 200 */
    int16_t corridor_x0_mm, corridor_x1_mm, corridor_half_width_mm;
    int16_t max_jump_mm;       /* 350, temporal consistency */
} tof_params_t;

typedef struct {
    int16_t prev_mm[TOF_MAX_SENSORS][TOF_MAX_ZONES];
    int16_t hist_mm[3];        /* raw distances of the last 3 frames */
    uint8_t hist_len;
} tof_state_t;

typedef struct {
    uint8_t present;           /* confirmed (2 of 3 frames) */
    uint8_t degraded;          /* a sensor sees a near-field veil */
    int16_t distance_mm;       /* confirmed distance from bumper, TOF_NO_RANGE if none */
    uint8_t raw_present;
    int16_t raw_distance_mm;
    uint16_t n_obstacle;
} tof_result_t;

void tof_default_params(tof_params_t *p);
void tof_reset(tof_state_t *s);
tof_result_t tof_step(const tof_sensor_cfg_t *cfg, uint8_t n_sensors,
                      const tof_sensor_frame_t *frames, const tof_params_t *p, tof_state_t *s);

#endif
