CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Werror -pedantic

all: tof_host

tof_host: host_main.c tof_detect.c tof_detect.h
	$(CC) $(CFLAGS) -o $@ host_main.c tof_detect.c

# Size on a Cortex-M4F (needs arm-none-eabi-gcc)
size: tof_detect.c rig_config.c mcu_example.c
	arm-none-eabi-gcc -std=c99 -Os -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \
	  -ffunction-sections -fdata-sections -Wall -Wextra -c tof_detect.c rig_config.c mcu_example.c
	arm-none-eabi-size tof_detect.o rig_config.o mcu_example.o

clean:
	rm -f tof_host *.o
