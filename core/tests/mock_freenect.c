/* libfreenect falso para probar el FFI de KinectScan 3D sin hardware.
 * Imita las firmas de libfreenect.h que usa la app. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct {
    uint32_t reserved;
    int resolution;
    int format;
    int32_t bytes;
    int16_t width;
    int16_t height;
    int8_t data_bits_per_pixel;
    int8_t padding_bits_per_pixel;
    int8_t framerate;
    int8_t is_valid;
} freenect_frame_mode;

typedef void (*cb_t)(void *dev, void *data, uint32_t ts);

typedef struct { int dummy; } ctx_t;
typedef struct {
    void *user;
    cb_t depth_cb, video_cb;
    int depth_on, video_on;
    uint16_t depth[640 * 480];
    uint8_t rgb[640 * 480 * 3];
    uint32_t ts;
    double tilt;
} dev_t_;

static dev_t_ *g_dev = 0;
static int g_subdevs = 0;

int freenect_init(void **ctx, void *usb) { (void)usb; *ctx = calloc(1, sizeof(ctx_t)); return 0; }
int freenect_shutdown(void *ctx) { free(ctx); return 0; }
void freenect_set_log_level(void *ctx, int l) { (void)ctx; (void)l; }
typedef void (*log_cb_t)(void *ctx, int level, const char *msg);
void freenect_set_log_callback(void *ctx, log_cb_t cb) { if (cb) cb(ctx, 2, "mock: log de prueba"); }
int freenect_num_devices(void *ctx) { (void)ctx; return 1; }
void freenect_select_subdevices(void *ctx, int s) { (void)ctx; g_subdevs = s; }
int freenect_open_device(void *ctx, void **dev, int idx) {
    (void)ctx;
    if (idx != 0) return -1;
    g_dev = calloc(1, sizeof(dev_t_));
    *dev = g_dev;
    return 0;
}
int freenect_close_device(void *dev) { free(dev); g_dev = 0; return 0; }
void freenect_set_user(void *dev, void *u) { ((dev_t_ *)dev)->user = u; }
void *freenect_get_user(void *dev) { return ((dev_t_ *)dev)->user; }
void freenect_set_depth_callback(void *dev, cb_t cb) { ((dev_t_ *)dev)->depth_cb = cb; }
void freenect_set_video_callback(void *dev, cb_t cb) { ((dev_t_ *)dev)->video_cb = cb; }

static freenect_frame_mode mk(int res, int fmt, int bytes, int bits) {
    freenect_frame_mode m;
    memset(&m, 0, sizeof m);
    m.reserved = 0xABCD;
    m.resolution = res;
    m.format = fmt;
    m.bytes = bytes;
    m.width = 640;
    m.height = 480;
    m.data_bits_per_pixel = (int8_t)bits;
    m.framerate = 30;
    m.is_valid = (res == 1) ? 1 : 0;
    return m;
}
freenect_frame_mode freenect_find_video_mode(int res, int fmt) { return mk(res, fmt, 640 * 480 * 3, 24); }
freenect_frame_mode freenect_find_depth_mode(int res, int fmt) { return mk(res, fmt, 640 * 480 * 2, 16); }

static int check_mode(freenect_frame_mode m, int fmt) {
    /* Verifica que el struct llegó intacto por valor desde Rust. */
    return (m.reserved == 0xABCD && m.format == fmt && m.width == 640 && m.height == 480 && m.is_valid == 1) ? 0 : -1;
}
int freenect_set_video_mode(void *dev, freenect_frame_mode m) { (void)dev; return check_mode(m, 0); }
int freenect_set_depth_mode(void *dev, freenect_frame_mode m) { (void)dev; return check_mode(m, 4); }
int freenect_start_depth(void *dev) { ((dev_t_ *)dev)->depth_on = 1; return 0; }
int freenect_start_video(void *dev) { ((dev_t_ *)dev)->video_on = 1; return 0; }
int freenect_stop_depth(void *dev) { ((dev_t_ *)dev)->depth_on = 0; return 0; }
int freenect_stop_video(void *dev) { ((dev_t_ *)dev)->video_on = 0; return 0; }

int freenect_process_events_timeout(void *ctx, struct timeval *tv) {
    (void)ctx;
    if (!g_dev) return -1;
    long us = tv ? tv->tv_usec : 0;
    if (us <= 0 || us > 1000000) return -1; /* timeval mal pasado */
    dev_t_ *d = g_dev;
    d->ts++;
    const char *mode = getenv("MOCK_MODE");
    usleep(33000); /* ~30 fps */
    if (mode && strcmp(mode, "silent") == 0) return 0;
    int no_depth = mode && (strcmp(mode, "nodepth") == 0 ||
                            (strcmp(mode, "depthdies") == 0 && d->ts > 5));
    if (d->video_on && d->video_cb) {
        for (int i = 0; i < 640 * 480; i++) {
            d->rgb[i * 3] = (uint8_t)(i & 255);
            d->rgb[i * 3 + 1] = (uint8_t)(d->ts & 255);
            d->rgb[i * 3 + 2] = 7;
        }
        d->video_cb(d, d->rgb, d->ts);
    }
    if (!no_depth && d->depth_on && d->depth_cb) {
        for (int i = 0; i < 640 * 480; i++) d->depth[i] = (uint16_t)(700 + (i % 640) / 10);
        d->depth_cb(d, d->depth, d->ts);
    }
    struct timeval s = {0, 5000};
    (void)s;
    return 0;
}
int freenect_set_tilt_degs(void *dev, double a) { ((dev_t_ *)dev)->tilt = a; return 0; }
int freenect_set_led(void *dev, int o) { (void)dev; (void)o; return 0; }
double mock_last_tilt(void) { return g_dev ? g_dev->tilt : -999.0; }
