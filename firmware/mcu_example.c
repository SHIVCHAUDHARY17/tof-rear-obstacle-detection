/* mcu_example.c - how the detector sits in a 15 Hz sensor loop on a microcontroller.
 * sensor_read() stands in for the multizone ToF driver (I2C ranging data).
 */
#include "tof_detect.h"

extern const tof_sensor_cfg_t REAR_RIG[2];
extern int sensor_read(uint8_t idx, tof_sensor_frame_t *out);   /* driver, not part of this repo */
extern void lamp_warning(uint8_t level);                          /* e.g. drive the rear lamp / CAN */

static tof_sensor_frame_t frames[2];
static tof_state_t state;
static tof_params_t params;

void detector_init(void)
{
    tof_default_params(&params);
    tof_reset(&state);
}

void detector_tick(void) /* called at 15 Hz when both sensors have new data */
{
    for (uint8_t k = 0; k < 2; k++) sensor_read(k, &frames[k]);
    tof_result_t r = tof_step(REAR_RIG, 2, frames, &params, &state);
    uint8_t level = 0;
    if (r.present) level = r.distance_mm < 600 ? 3 : (r.distance_mm < 1500 ? 2 : 1);
    lamp_warning(r.degraded ? 0xFF : level);
}
