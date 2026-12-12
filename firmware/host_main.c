/* host_main.c - replay recorded sensor frames through the C detector.
 *
 * usage: tof_host frames.bin > results.csv
 * file format: see tofrear/export.py
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tof_detect.h"

static int rd(FILE *f, void *dst, size_t n) { return fread(dst, 1, n, f) == n; }

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s frames.bin\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 1; }
    char magic[4];
    uint8_t ns;
    if (!rd(f, magic, 4) || memcmp(magic, "TOF1", 4) || !rd(f, &ns, 1) || ns > TOF_MAX_SENSORS) {
        fprintf(stderr, "bad header\n");
        return 1;
    }
    static tof_sensor_cfg_t cfg[TOF_MAX_SENSORS];
    for (int k = 0; k < ns; k++) {
        uint8_t dims[3];
        rd(f, dims, 3);
        cfg[k].rows = dims[0]; cfg[k].cols = dims[1]; cfg[k].targets = dims[2];
        rd(f, cfg[k].pos_mm, sizeof(int16_t) * 3);
        for (int z = 0; z < dims[0] * dims[1]; z++) rd(f, cfg[k].dir_q14[z], sizeof(int16_t) * 3);
    }
    tof_params_t prm;
    tof_default_params(&prm);
    uint8_t min_points;
    rd(f, &min_points, 1);
    prm.min_points = min_points;
    uint32_t n_frames;
    rd(f, &n_frames, 4);
    tof_state_t st;
    tof_reset(&st);
    static tof_sensor_frame_t fr[TOF_MAX_SENSORS];
    printf("frame,present,distance_mm,raw_present,raw_distance_mm,degraded,n_obstacle\n");
    for (uint32_t i = 0; i < n_frames; i++) {
        uint8_t reset;
        rd(f, &reset, 1);
        if (reset) tof_reset(&st);
        for (int k = 0; k < ns; k++)
            for (int z = 0; z < cfg[k].rows * cfg[k].cols; z++)
                for (int j = 0; j < cfg[k].targets; j++) {
                    tof_target_t *t = &fr[k].zone[z][j];
                    rd(f, &t->dist_mm, 2);
                    rd(f, &t->signal, 2);
                    rd(f, &t->sigma_mm, 2);
                    rd(f, &t->status, 1);
                }
        tof_result_t r = tof_step(cfg, ns, fr, &prm, &st);
        printf("%u,%u,%d,%u,%d,%u,%u\n", i, r.present, r.distance_mm, r.raw_present, r.raw_distance_mm,
               r.degraded, r.n_obstacle);
    }
    fclose(f);
    return 0;
}
