// movie:: (nnMedia) implemented with FFmpeg: an Android MediaExtractor/MediaCodec-style API.
// The game owns the objects (vtable at +0); we keep host state at +8.
//
// Extractor slots: 2 SetDataSource(const char* path), 4 GetTrackCount(int*), 5 GetTrackConfiguration(int, MediaData*),
//   6 SelectTrack(int), 9 GetSampleTrackIndex(size_t*), 10 Read(Buffer*), 11 Advance(), 12 GetSampleTime(int64*),
//   15 SetDataSource(DataSource*, const char* path) (2019 SDK only: BOTW's 2017 one ends at 13; the slots it has are
//   the same, read from both SDKs' vtables).
// Decoder slots: 2 Configure(MediaData*), 3 RegisterClientEvents(EventType*[4]), 4 GetOutputFormat(MediaData*),
//   6 Start, 9 AcquireInputBufferIndex(int*, int*), 10 GetInputBuffer(int, Buffer*),
//   11 SendInputBufferForDecode(int, int off, int size, int64 time, uint32 flags),
//   12 AcquireOutputBufferIndex(int*, int64*, uint32*, int*), 13 GetOutputBuffer(int, Buffer*),
//   15 ReleaseOutputBufferIndex(int), 18 GetOutputBufferFormat(int, MediaData*).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/time.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#ifdef __ANDROID__
#include <sched.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "../hle.h"
#include "../settings.h"

#define MOVIE_EOS 4u

// ------------------------------------------------------------------ MediaData (8-byte handle)
typedef struct { char *key; char *sval; int64_t ival; bool is_str; } MdEntry;
typedef struct { MdEntry e[32]; int n; void *codecpar; } MediaData;

static inline bool movie_ptr_ok(uint64_t a) { return a >= 0x10000ull; }

static MediaData *md(uint64_t guest) {
    if (!movie_ptr_ok(guest)) return NULL;
    MediaData **p = (MediaData **)(uintptr_t)guest;
    if (!*p) *p = calloc(1, sizeof(MediaData));
    return *p;
}
static bool g_movie_queried_nv12_stride = false;

// Allocate MediaData string values inside the 39-bit Guest Window [GUEST_LO, GUEST_HI)
// via hle_alloc so _ZNK5movie9MediaData10FindStringEPKcPS2_ never writes a TBI-tagged
// Android Scudo host pointer (0xb400007...) into guest memory.
static char *movie_guest_strdup(const char *v) {
    const char *s = v ? v : "";
    static struct { char key[64]; char *gptr; } pool[32];
    static int npool = 0;
    for (int i = 0; i < npool; i++) {
        if (!strcmp(pool[i].key, s)) return pool[i].gptr;
    }
    size_t len = strlen(s) + 1;
    char *dst = (char *)hle_alloc(len < 64 ? 64 : len);
    memcpy(dst, s, len);
    if (npool < 32 && len <= sizeof(pool[0].key)) {
        memcpy(pool[npool].key, s, len);
        pool[npool].gptr = dst;
        npool++;
    }
    return dst;
}

static void md_clear(MediaData *m) {
    if (!m) return;
    for (int i = 0; i < m->n; i++) { free(m->e[i].key); m->e[i].sval = NULL; }
    m->n = 0;
    if (m->codecpar) {
        AVCodecParameters *cp = (AVCodecParameters *)m->codecpar;
        avcodec_parameters_free(&cp);
        m->codecpar = NULL;
    }
}
static MdEntry *md_slot(MediaData *m, const char *k) {
    for (int i = 0; i < m->n; i++) if (!strcmp(m->e[i].key, k)) return &m->e[i];
    if (m->n == 32) return NULL;
    MdEntry *e = &m->e[m->n++];
    memset(e, 0, sizeof *e);
    e->key = strdup(k);
    return e;
}
static void md_set_int(MediaData *m, const char *k, int64_t v) { MdEntry *e = md_slot(m, k); if (e) { e->ival = v; e->is_str = false; } }
static void md_set_str(MediaData *m, const char *k, const char *v) {
    MdEntry *e = md_slot(m, k);
    if (e) { e->sval = movie_guest_strdup(v); e->is_str = true; }
}

HLE_FUNC("_ZN5movie9MediaDataC1Ev", md_ctor) { if (movie_ptr_ok(c->x[0])) *(uint64_t *)(uintptr_t)c->x[0] = (uint64_t)(uintptr_t)calloc(1, sizeof(MediaData)); }
HLE_FUNC("_ZN5movie9MediaDataC1ERKS0_", md_copy) {
    if (!movie_ptr_ok(c->x[0])) return;
    MediaData *src = md(c->x[1]), *dst = calloc(1, sizeof(MediaData));
    if (src) {
        for (int i = 0; i < src->n; i++) {
            dst->e[i].key = strdup(src->e[i].key);
            dst->e[i].sval = src->e[i].sval ? movie_guest_strdup(src->e[i].sval) : NULL;
            dst->e[i].ival = src->e[i].ival;
            dst->e[i].is_str = src->e[i].is_str;
        }
        dst->n = src->n;
        if (src->codecpar) {
            AVCodecParameters *cp = avcodec_parameters_alloc();
            if (cp && avcodec_parameters_copy(cp, (const AVCodecParameters *)src->codecpar) >= 0) dst->codecpar = cp;
            else if (cp) avcodec_parameters_free(&cp);
        }
    }
    *(uint64_t *)(uintptr_t)c->x[0] = (uint64_t)(uintptr_t)dst;
}
HLE_FUNC("_ZN5movie9MediaDataD1Ev", md_dtor) {
    if (!movie_ptr_ok(c->x[0])) return;
    MediaData *m = *(MediaData **)(uintptr_t)c->x[0];
    if (m) { md_clear(m); free(m); }
    *(uint64_t *)(uintptr_t)c->x[0] = 0;
}
HLE_FUNC("_ZN5movie9MediaData5ClearEv", md_clear_hle) { md_clear(md(c->x[0])); }
HLE_FUNC("_ZNK5movie9MediaData9FindInt32EPKcPi", md_find_int32) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    if (!m || !k || !movie_ptr_ok(c->x[2])) { c->x[0] = 0; return; }
    for (int i = 0; i < m->n; i++)
        if (!m->e[i].is_str && !strcmp(m->e[i].key, k)) {
            if (!strcmp(k, "nv12-y-stride") || !strcmp(k, "nv12-uv-offset"))
                g_movie_queried_nv12_stride = true;
            *(int32_t *)(uintptr_t)c->x[2] = (int32_t)m->e[i].ival;
            c->x[0] = 1;
            return;
        }
    c->x[0] = 0;
}
HLE_FUNC("_ZNK5movie9MediaData9FindInt64EPKcPl", md_find_int64) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    if (!m || !k || !movie_ptr_ok(c->x[2])) { c->x[0] = 0; return; }
    for (int i = 0; i < m->n; i++)
        if (!m->e[i].is_str && !strcmp(m->e[i].key, k)) { *(int64_t *)(uintptr_t)c->x[2] = m->e[i].ival; c->x[0] = 1; return; }
    c->x[0] = 0;
}
HLE_FUNC("_ZNK5movie9MediaData10FindStringEPKcPS2_", md_find_string) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    if (!m || !k || !movie_ptr_ok(c->x[2])) { c->x[0] = 0; return; }
    for (int i = 0; i < m->n; i++)
        if (m->e[i].is_str && !strcmp(m->e[i].key, k)) { *(uint64_t *)(uintptr_t)c->x[2] = (uint64_t)(uintptr_t)m->e[i].sval; c->x[0] = 1; return; }
    c->x[0] = 0;
}
// FindRect(key, left, top, right, bottom) (BOTW's 2017 SDK; Android's MediaFormat "crop"): the whole picture, from
// the format's width / height, when there is one
HLE_FUNC("_ZNK5movie9MediaData8FindRectEPKcPiS3_S3_S3_", md_find_rect) {
    MediaData *m = md(c->x[0]);
    if (!m) { c->x[0] = 0; return; }
    int64_t w = -1, h = -1;
    for (int i = 0; i < m->n; i++) {
        if (m->e[i].is_str) continue;
        if (!strcmp(m->e[i].key, "width")) w = m->e[i].ival;
        if (!strcmp(m->e[i].key, "height")) h = m->e[i].ival;
    }
    if (w <= 0 || h <= 0) { c->x[0] = 0; return; }
    if (movie_ptr_ok(c->x[2])) *(int32_t *)(uintptr_t)c->x[2] = 0;
    if (movie_ptr_ok(c->x[3])) *(int32_t *)(uintptr_t)c->x[3] = 0;
    if (movie_ptr_ok(c->x[4])) *(int32_t *)(uintptr_t)c->x[4] = (int32_t)w - 1;
    if (movie_ptr_ok(c->x[5])) *(int32_t *)(uintptr_t)c->x[5] = (int32_t)h - 1;
    c->x[0] = 1;
}
HLE_FUNC("_ZN5movie9MediaData8SetInt32EPKci", md_set_int32) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    if (m && k) md_set_int(m, k, (int32_t)c->x[2]);
    c->x[0] = 0;
}
HLE_FUNC("_ZN5movie9MediaData8SetInt64EPKcl", md_set_int64) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    if (m && k) md_set_int(m, k, (int64_t)c->x[2]);
    c->x[0] = 0;
}
HLE_FUNC("_ZN5movie9MediaData9SetStringEPKcS2_", md_set_string) {
    MediaData *m = md(c->x[0]);
    const char *k = movie_ptr_ok(c->x[1]) ? (const char *)(uintptr_t)c->x[1] : NULL;
    const char *v = movie_ptr_ok(c->x[2]) ? (const char *)(uintptr_t)c->x[2] : "";
    if (m && k) md_set_str(m, k, v);
    c->x[0] = 0;
}
HLE_FUNC("_ZN5movie9MediaData7SetRectEPKciiii", md_set_rect) {
    (void)c;
    c->x[0] = 0;
}

// ------------------------------------------------------------------ Buffer (8-byte handle in the 2017 SDK, 0x40 in 2019's)
typedef struct {
    uint64_t base, capacity;
    int32_t offset, size;
    int64_t i64;
    uint32_t u32;
    int32_t i32;
    uint64_t nvn_dev, nvn_sync;
} MBuffer;

static MBuffer *mbuf(uint64_t guest) {
    if (!movie_ptr_ok(guest)) return NULL;
    MBuffer **p = (MBuffer **)(uintptr_t)guest;
    if (!*p) *p = calloc(1, sizeof(MBuffer));
    return *p;
}
#define BUF(x) mbuf(x)

HLE_FUNC("_ZN5movie6BufferC1Ev", buf_ctor) { if (movie_ptr_ok(c->x[0])) *(MBuffer **)(uintptr_t)c->x[0] = calloc(1, sizeof(MBuffer)); }
HLE_FUNC("_ZN5movie6BufferC2Ev", buf_ctor_c2) { buf_ctor(c); }
HLE_FUNC("_ZN5movie6BufferC1EPvm", buf_ctor_ext) {
    if (!movie_ptr_ok(c->x[0])) return;
    MBuffer *b = calloc(1, sizeof(MBuffer));
    b->base = c->x[1];
    b->capacity = c->x[2];
    b->size = (int32_t)c->x[2];
    *(MBuffer **)(uintptr_t)c->x[0] = b;
}
HLE_FUNC("_ZN5movie6BufferC2EPvm", buf_ctor_ext_c2) { buf_ctor_ext(c); }
HLE_FUNC("_ZN5movie6BufferC1Em", buf_ctor_alloc) {
    if (!movie_ptr_ok(c->x[0])) return;
    MBuffer *b = calloc(1, sizeof(MBuffer));
    b->base = (uint64_t)(uintptr_t)hle_alloc(c->x[1] + 64);
    b->capacity = c->x[1];
    b->size = (int32_t)c->x[1];
    *(MBuffer **)(uintptr_t)c->x[0] = b;
}
HLE_FUNC("_ZN5movie6BufferC2Em", buf_ctor_alloc_c2) { buf_ctor_alloc(c); }
HLE_FUNC("_ZN5movie6BufferC1ERKS0_", buf_copy) {
    if (!movie_ptr_ok(c->x[0])) return;
    MBuffer *src = BUF(c->x[1]);
    MBuffer *b = calloc(1, sizeof(MBuffer));
    if (src) *b = *src;
    *(MBuffer **)(uintptr_t)c->x[0] = b;
}
HLE_FUNC("_ZN5movie6BufferC2ERKS0_", buf_copy_c2) { buf_copy(c); }
HLE_FUNC("_ZN5movie6BufferaSERKS0_", buf_assign) { MBuffer *d = BUF(c->x[0]), *s = BUF(c->x[1]); if (d && s) *d = *s; }
HLE_FUNC("_ZN5movie6BufferD1Ev", buf_dtor) {
    if (!movie_ptr_ok(c->x[0])) return;
    free(*(MBuffer **)(uintptr_t)c->x[0]);
    *(uint64_t *)(uintptr_t)c->x[0] = 0;
}
HLE_FUNC("_ZN5movie6BufferD2Ev", buf_dtor_d2) { buf_dtor(c); }
HLE_FUNC("_ZNK5movie6Buffer4BaseEv", buf_base) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? b->base : 0; }
HLE_FUNC("_ZNK5movie6Buffer4DataEv", buf_data) { MBuffer *b = BUF(c->x[0]); c->x[0] = (b && b->base) ? b->base + (uint64_t)(b->offset > 0 ? b->offset : 0) : 0; }
HLE_FUNC("_ZNK5movie6Buffer4SizeEv", buf_size) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? (uint32_t)b->size : 0; }
HLE_FUNC("_ZNK5movie6Buffer6OffsetEv", buf_offset) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? (uint32_t)b->offset : 0; }
HLE_FUNC("_ZNK5movie6Buffer8CapacityEv", buf_capacity) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? b->capacity : 0; }
// (BOTW's 2017 SDK: the same, not const)
HLE_FUNC("_ZN5movie6Buffer4BaseEv", buf_base_old) { buf_base(c); }
HLE_FUNC("_ZN5movie6Buffer4DataEv", buf_data_old) { buf_data(c); }
HLE_FUNC("_ZN5movie6Buffer4SizeEv", buf_size_old) { buf_size(c); }
HLE_FUNC("_ZN5movie6Buffer6OffsetEv", buf_offset_old) { buf_offset(c); }
HLE_FUNC("_ZN5movie6Buffer8CapacityEv", buf_capacity_old) { buf_capacity(c); }
HLE_FUNC("_ZN5movie6Buffer11SetCapacityEm", buf_set_cap) { MBuffer *b = BUF(c->x[0]); if (b) b->capacity = c->x[1]; }
HLE_FUNC("_ZN5movie6Buffer8SetRangeEii", buf_set_range) { MBuffer *b = BUF(c->x[0]); if (b) { b->offset = (int32_t)c->x[1]; b->size = (int32_t)c->x[2]; } }
HLE_FUNC("_ZN5movie6Buffer18SetDataAndCapacityEPvm", buf_set_data) {
    MBuffer *b = BUF(c->x[0]);
    if (!b) return;
    b->base = c->x[1];
    b->capacity = c->x[2];
}
HLE_FUNC("_ZN5movie6Buffer12SetInt64DataEl", buf_set_i64) { MBuffer *b = BUF(c->x[0]); if (b) b->i64 = (int64_t)c->x[1]; }
HLE_FUNC("_ZNK5movie6Buffer12GetInt64DataEv", buf_get_i64) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? (uint64_t)b->i64 : 0; }
HLE_FUNC("_ZN5movie6Buffer12GetInt64DataEv", buf_get_i64_old) { buf_get_i64(c); }
HLE_FUNC("_ZN5movie6Buffer13SetUint32DataEj", buf_set_u32) { MBuffer *b = BUF(c->x[0]); if (b) b->u32 = (uint32_t)c->x[1]; }
HLE_FUNC("_ZNK5movie6Buffer13GetUint32DataEv", buf_get_u32) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? b->u32 : 0; }
HLE_FUNC("_ZN5movie6Buffer13GetUint32DataEv", buf_get_u32_old) { buf_get_u32(c); }
HLE_FUNC("_ZN5movie6Buffer12SetInt32DataEi", buf_set_i32) { MBuffer *b = BUF(c->x[0]); if (b) b->i32 = (int32_t)c->x[1]; }
HLE_FUNC("_ZNK5movie6Buffer12GetInt32DataEv", buf_get_i32) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? (uint32_t)b->i32 : 0; }
HLE_FUNC("_ZN5movie6Buffer12GetInt32DataEv", buf_get_i32_old) { buf_get_i32(c); }
HLE_FUNC("_ZN5movie6Buffer9SetNvnDevEPv", buf_set_nvn_dev) { MBuffer *b = BUF(c->x[0]); if (b) b->nvn_dev = c->x[1]; }
HLE_FUNC("_ZN5movie6Buffer10SetNvnSyncEPv", buf_set_nvn_sync) { MBuffer *b = BUF(c->x[0]); if (b) b->nvn_sync = c->x[1]; }
HLE_FUNC("_ZNK5movie6Buffer9GetNvnDevEv", buf_get_nvn_dev) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? b->nvn_dev : 0; }
HLE_FUNC("_ZN5movie6Buffer9GetNvnDevEv", buf_get_nvn_dev_old) { buf_get_nvn_dev(c); }
HLE_FUNC("_ZNK5movie6Buffer10GetNvnSyncEv", buf_get_nvn_sync) { MBuffer *b = BUF(c->x[0]); c->x[0] = b ? b->nvn_sync : 0; }
HLE_FUNC("_ZN5movie6Buffer10GetNvnSyncEv", buf_get_nvn_sync_old) { buf_get_nvn_sync(c); }

HLE_FUNC("_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", movie_set_allocator) { c->x[0] = 0; }
HLE_FUNC("_ZN5movie17SetThreadPriorityEi", movie_set_thread_priority) { c->x[0] = 0; }
HLE_FUNC("_ZN5movie17GetThreadPriorityEv", movie_get_thread_priority) { c->x[0] = 16; }

// ------------------------------------------------------------------ helpers
static uint64_t make_vtable(HostFn *fns, int n, const char *prefix) {
    uint64_t *t = hle_alloc(64 * 8);
    char name[96];
    for (int i = 0; i < 64; i++) {
        snprintf(name, sizeof name, "<%s slot %d>", prefix, i);
        t[i] = hle_register(name, i < n ? fns[i] : NULL);
    }
    return (uint64_t)(uintptr_t)t;
}

// The game reads the audio and video tracks from different threads; FFmpeg's demuxer is not thread-safe.
static pthread_mutex_t ex_lock = PTHREAD_MUTEX_INITIALIZER;

static void *self_state(Cpu *c) {
    if (!movie_ptr_ok(c->x[0])) return NULL;
    return (void *)(uintptr_t)((uint64_t *)(uintptr_t)c->x[0])[1];
}

static void signal_guest_event(Cpu *c, uint64_t event) {
    if (!event) return;
    // Preserve full Cpu register state (including x8..x30, v0..v31, pc, sp, nzcv)
    // so invoking guest SignalEvent inside an HLE method never clobbers caller/thunk registers.
    Cpu saved = *c;
    c->x[0] = event;
    guest_call(c, guest_sym("_ZN2nn2os11SignalEventEPNS0_9EventTypeE"));
    *c = saved;
}

static void ok(Cpu *c) { c->x[0] = 0; }

// ------------------------------------------------------------------ Extractor
extern bool fs_romfs_find(bool dlc, const char *rel, uint64_t *off_out, uint64_t *size_out);
extern ssize_t fs_romfs_pread(bool dlc, uint64_t off, void *dst, size_t n);

typedef struct {
    bool dlc;
    uint64_t base_off;
    uint64_t size;
    int64_t pos;
} RomfsAvio;

#define EX_MAX_TRACKS 16
#define EX_Q_CAP 128

typedef struct {
    AVFormatContext *fmt;
    AVIOContext *avio;
    RomfsAvio *romfs_io;
    int map[EX_MAX_TRACKS], ntracks;  // exposed track -> stream
    uint64_t selected;  // bitmask of streams
    AVPacket *pkt;
    AVPacket *q[EX_MAX_TRACKS][EX_Q_CAP];  // per-track FIFO for DTS re-interleaving
    int q_head[EX_MAX_TRACKS];
    int q_count[EX_MAX_TRACKS];
    bool have_pkt, eof, src_eof, logged_interleave;
    bool skippable;  // the launch opening (forced on the first launch, no save yet): A / B / + ends it
} Extractor;

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return false;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        if (!strncasecmp(p, needle, nl)) return true;
    }
    return false;
}

static bool has_movie_ext(const char *name) {
    if (!name) return false;
    size_t n = strlen(name);
    return (n >= 5 && !strcasecmp(name + n - 5, ".webm")) ||
           (n >= 4 && !strcasecmp(name + n - 4, ".mp4"));
}

static int romfs_avio_read(void *opaque, uint8_t *buf, int buf_size) {
    RomfsAvio *r = (RomfsAvio *)opaque;
    if (!r || buf_size <= 0) return AVERROR_EOF;
    if (r->pos < 0 || (uint64_t)r->pos >= r->size) return AVERROR_EOF;
    uint64_t avail = r->size - (uint64_t)r->pos;
    size_t to_read = (uint64_t)buf_size < avail ? (size_t)buf_size : (size_t)avail;
    ssize_t n = fs_romfs_pread(r->dlc, r->base_off + (uint64_t)r->pos, buf, to_read);
    if (n <= 0) return AVERROR_EOF;
    r->pos += n;
    return (int)n;
}

static int64_t romfs_avio_seek(void *opaque, int64_t offset, int whence) {
    RomfsAvio *r = (RomfsAvio *)opaque;
    if (!r) return AVERROR(EINVAL);
    int w = whence & ~AVSEEK_FORCE;
    if (w == AVSEEK_SIZE) return (int64_t)r->size;
    int64_t next = r->pos;
    if (w == SEEK_SET) next = offset;
    else if (w == SEEK_CUR) next += offset;
    else if (w == SEEK_END) next = (int64_t)r->size + offset;
    else return AVERROR(EINVAL);
    if (next < 0) return AVERROR(EINVAL);
    if ((uint64_t)next > r->size) next = (int64_t)r->size;
    r->pos = next;
    return next;
}

static void ex_flush_queues(Extractor *e) {
    if (!e) return;
    for (int t = 0; t < EX_MAX_TRACKS; t++) {
        for (int k = 0; k < e->q_count[t]; k++) {
            int pos = (e->q_head[t] + k) % EX_Q_CAP;
            av_packet_free(&e->q[t][pos]);
        }
        e->q_head[t] = 0;
        e->q_count[t] = 0;
    }
    if (e->pkt && e->have_pkt) av_packet_unref(e->pkt);
    e->have_pkt = false;
    e->src_eof = false;
    e->eof = false;
}

static int64_t ex_pkt_order_us(const Extractor *e, const AVPacket *p) {
    if (!e || !e->fmt || !p || p->stream_index < 0 || (unsigned)p->stream_index >= e->fmt->nb_streams)
        return INT64_MAX;
    AVStream *s = e->fmt->streams[p->stream_index];
    int64_t ts = p->dts != AV_NOPTS_VALUE ? p->dts : p->pts;
    if (ts == AV_NOPTS_VALUE) return INT64_MAX;
    return av_rescale_q(ts, s->time_base, (AVRational){1, 1000000});
}

static void ex_close_input(Extractor *e) {
    if (!e) return;
    ex_flush_queues(e);
    if (e->fmt) avformat_close_input(&e->fmt);
    if (e->avio) {
        av_freep(&e->avio->buffer);
        avio_context_free(&e->avio);
    }
    free(e->romfs_io);
    e->romfs_io = NULL;
    av_packet_free(&e->pkt);
    e->selected = 0;
    e->ntracks = 0;
    e->logged_interleave = false;
}

static bool ex_open_romfs(Extractor *e, bool dlc, const char *rel) {
    uint64_t off = 0, sz = 0;
    if (!fs_romfs_find(dlc, rel, &off, &sz)) return false;
    RomfsAvio *rio = calloc(1, sizeof *rio);
    unsigned char *iobuf = av_malloc(262144);
    if (!rio || !iobuf) {
        free(rio);
        av_free(iobuf);
        return false;
    }
    rio->dlc = dlc;
    rio->base_off = off;
    rio->size = sz;
    AVIOContext *avio = avio_alloc_context(iobuf, 262144, 0, rio, romfs_avio_read, NULL, romfs_avio_seek);
    if (!avio) {
        free(rio);
        av_free(iobuf);
        return false;
    }
    AVFormatContext *fmt = avformat_alloc_context();
    if (!fmt) {
        av_freep(&avio->buffer);
        avio_context_free(&avio);
        free(rio);
        return false;
    }
    fmt->pb = avio;
    fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    e->romfs_io = rio;
    e->avio = avio;
    e->fmt = fmt;
    if (avformat_open_input(&e->fmt, rel, NULL, NULL) < 0 || avformat_find_stream_info(e->fmt, NULL) < 0) {
        ex_close_input(e);
        return false;
    }
    LOG("[movie] opened from %s: %s (%llu bytes)\n", dlc ? "aoc.bin" : "romfs", rel, (unsigned long long)sz);
    return true;
}

static bool g_skip_held;           // ex_fill: A / B held at the last look
static double g_skip_pressed_at;    // when they were pressed (0 = not yet)

static void ex_fill(Extractor *e) {
    if (e->skippable && !e->eof) {
        // the game skips the opening with Plus (once a save exists); A and B do too (we press Plus for it)
        extern uint64_t input_buttons_now(void);
        extern volatile int g_inject_plus;
        bool held = g_skip_held;
        double pressed_at = g_skip_pressed_at;
        uint64_t b = input_buttons_now();
        bool now = (b & ((1u << 0) | (1u << 1) | (1u << 10))) != 0;  // A / B / Plus
        if (now && !held) {
            LOG("[movie] opening: A/B/+ -> Plus (skip)\n");
            if (b & 3) g_inject_plus = 1;
            if (!pressed_at) pressed_at = av_gettime_relative() / 1e6;
        }
        held = now;
        // With no save file yet the game ignores Plus (first viewing can't be skipped): if the movie still plays
        // half a second after the press, jump to its last half second so it ends the normal way (ending the
        // stream outright makes the game restart it).
        if (pressed_at && av_gettime_relative() / 1e6 - pressed_at > 0.5 && e->fmt->duration > 1000000) {
            pressed_at = 0;
            int64_t to = e->fmt->duration - 500000;
            if (av_seek_frame(e->fmt, -1, to, AVSEEK_FLAG_BACKWARD) >= 0) {
                ex_flush_queues(e);
                LOG("[movie] opening: still playing -> seek to the end\n");
            }
            e->skippable = false;  // (done: later presses on the title / file select are the menus' own)
        }
        g_skip_held = held, g_skip_pressed_at = pressed_at;
    }
    if (e->have_pkt || e->eof) return;
    int sel_tracks = 0;
    for (int i = 0; i < e->ntracks; i++) {
        int si = e->map[i];
        if (si >= 0 && si < 64 && (e->selected & (1ull << si))) sel_tracks++;
    }
    if (sel_tracks == 0) return;

    // Buffer ahead per track until every selected track has >= 1 packet or EOF / EX_Q_CAP, then emit
    // the packet with the earliest DTS (re-interleaving ~1s chunked MP4s so one track cannot starve another).
    while (!e->src_eof) {
        bool need_more = false, any_full = false;
        for (int i = 0; i < e->ntracks; i++) {
            int si = e->map[i];
            if (si < 0 || si >= 64 || !(e->selected & (1ull << si))) continue;
            if (e->q_count[i] == 0) need_more = true;
            if (e->q_count[i] >= EX_Q_CAP) any_full = true;
        }
        if (!need_more || any_full) break;
        AVPacket *p = av_packet_alloc();
        if (!p) { e->src_eof = true; break; }
        if (av_read_frame(e->fmt, p) < 0) {
            av_packet_free(&p);
            e->src_eof = true;
            break;
        }
        int track = -1;
        if (p->stream_index >= 0 && p->stream_index < 64 && (e->selected & (1ull << p->stream_index))) {
            for (int i = 0; i < e->ntracks; i++) {
                if (e->map[i] == p->stream_index) { track = i; break; }
            }
        }
        if (track >= 0 && e->q_count[track] < EX_Q_CAP) {
            int tail = (e->q_head[track] + e->q_count[track]) % EX_Q_CAP;
            e->q[track][tail] = p;
            e->q_count[track]++;
        } else {
            av_packet_free(&p);
        }
    }

    int best_t = -1;
    int64_t best_ord = INT64_MAX;
    for (int i = 0; i < e->ntracks; i++) {
        int si = e->map[i];
        if (si < 0 || si >= 64 || !(e->selected & (1ull << si))) continue;
        if (e->q_count[i] <= 0) continue;
        int64_t us = ex_pkt_order_us(e, e->q[i][e->q_head[i]]);
        // Give audio packets a 200 ms lead bias so KTGL's 2-block ring stays pre-buffered across video decode/upload jitter.
        bool is_audio = e->fmt && (unsigned)si < e->fmt->nb_streams &&
                        e->fmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO;
        int64_t ord = is_audio ? (us - 200000) : us;
        if (best_t < 0 || ord < best_ord) {
            best_t = i;
            best_ord = ord;
        }
    }
    if (best_t >= 0) {
        if (sel_tracks > 1 && !e->logged_interleave) {
            e->logged_interleave = true;
            LOG("[movie] extractor: DTS-interleaved %d tracks (q_cap=%d, buffered=%d/%d)\n",
                sel_tracks, EX_Q_CAP, e->q_count[0], e->ntracks > 1 ? e->q_count[1] : 0);
        }
        AVPacket *fp = e->q[best_t][e->q_head[best_t]];
        e->q[best_t][e->q_head[best_t]] = NULL;
        e->q_head[best_t] = (e->q_head[best_t] + 1) % EX_Q_CAP;
        e->q_count[best_t]--;
        av_packet_unref(e->pkt);
        av_packet_move_ref(e->pkt, fp);
        av_packet_free(&fp);
        e->have_pkt = true;
    } else if (e->src_eof) {
        e->eof = true;
    }
}

static void ex_set_data_source(Cpu *c) {
    Extractor *e = self_state(c);
    if (!e) { c->x[0] = 1; return; }
    ex_close_input(e);
    const char *path = (const char *)(uintptr_t)c->x[2];
    // "content://Movie/Demo101_0.webm" -> extracted/romfs/Movie/Demo101_0.webm (any "<mount>:/" or "<mount>://")
    const char *rel = path && strstr(path, ":/") ? strstr(path, ":/") + 2 : path;
    while (rel && *rel == '/') rel++;
    bool is_dlc = path && !strncmp(path, "aoc:", 4);
    char host[1024];
    snprintf(host, sizeof host, "%s/%s", g_romfs_dir, rel ? rel : "");
    {   // the DLC's ("aoc:/Movie/..."): loose beside its data image (services/fs.c fs_aoc_image: <dir>/aoc.bin -> <dir>/romfs)
        extern const char *fs_aoc_image(void);
        const char *aoc = is_dlc ? fs_aoc_image() : NULL;
        const char *slash = aoc ? strrchr(aoc, '/') : NULL;
        if (slash) snprintf(host, sizeof host, "%.*s/romfs/%s", (int)(slash - aoc), aoc, rel ? rel : "");
    }
    LOG("[movie] open %s -> %s\n", path ? path : "(null)", host);
    if (getenv("LARECOMP_MOVIE_MISSING") && strstr(host, getenv("LARECOMP_MOVIE_MISSING")) && strrchr(host, '/'))
        snprintf(strrchr(host, '/') + 1, 16, "missing.webm");  // (test: a movie the dump lacks)
    else if (access(host, R_OK) != 0) {  // (a player's own romfs/ used in place: its names' case may differ - Android minds)
        char *slash = strrchr(host, '/');
        DIR *dir = NULL;
        if (slash) { *slash = 0; dir = opendir(host); *slash = '/'; }
        for (struct dirent *de; dir && (de = readdir(dir));)
            if (!strcasecmp(de->d_name, slash + 1)) {
                snprintf(slash + 1, sizeof host - (size_t)(slash + 1 - host), "%s", de->d_name);
                LOG("[movie] found as %s\n", host);
                break;
            }
        if (dir) closedir(dir);
    }
    bool stand_in = false;
    AVDictionary *open_opts = NULL;
    av_dict_set(&open_opts, "blocksize", "262144", 0);
    bool opened = (avformat_open_input(&e->fmt, host, NULL, &open_opts) >= 0 && avformat_find_stream_info(e->fmt, NULL) >= 0);
    av_dict_free(&open_opts);
    if (!opened) {
        if (e->fmt) avformat_close_input(&e->fmt);
        if (rel && *rel) opened = ex_open_romfs(e, is_dlc, rel);
    }
    if (!opened) {
        // A movie that isn't there crashed the game (#113: the Zora's Domain cutscene, a dump used in place): an
        // error, or no video track (tried: a null object at +0x188), are things it never sees on the Switch. In its
        // place, another movie of the same folder from its last moments: a video track that ends at once.
        char *slash = strrchr(host, '/');
        DIR *dir = NULL;
        if (slash) { *slash = 0; dir = opendir(host); *slash = '/'; }
        for (struct dirent *de; dir && (de = readdir(dir));) {
            if (!has_movie_ext(de->d_name)) continue;
            char other[1024];
            snprintf(other, sizeof other, "%.*s/%s", (int)(slash - host), host, de->d_name);
            if (avformat_open_input(&e->fmt, other, NULL, NULL) >= 0 && avformat_find_stream_info(e->fmt, NULL) >= 0) {
                LOG("[movie] cannot open %s: %s in its place, from its end\n", host, de->d_name);
                stand_in = true;
                break;
            }
            if (e->fmt) avformat_close_input(&e->fmt);
        }
        if (dir) closedir(dir);
        if (!stand_in) {
            LOG("[movie] cannot open %s, nor any movie beside it\n", host);
            c->x[0] = 1;
            return;
        }
    }
    e->pkt = av_packet_alloc();
    e->ntracks = 0;
    // the opening at launch can always be skipped (with no save yet the game forces it)
    e->skippable = rel && (str_contains_ci(rel, "movie/opening.webm") || str_contains_ci(rel, "movie/opening.mp4"));
    if (e->skippable) g_skip_pressed_at = 0;  // (a press that ended the title's attract replay isn't for this one)
    for (unsigned i = 0; i < e->fmt->nb_streams && e->ntracks < 16; i++)
        if (e->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO ||
            (e->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && g_settings.movie_audio && !getenv("LARECOMP_NO_MOVIE_AUDIO")))
            e->map[e->ntracks++] = (int)i;
    if (stand_in && e->fmt->duration > 500000)  // (from the keyframe before its last 0.3 s)
        av_seek_frame(e->fmt, -1, e->fmt->duration - 300000, AVSEEK_FLAG_BACKWARD);
    c->x[0] = 0;
}

// slot 2, SetDataSource(const char* path): the path in x1 (slot 15's is in x2)
static void ex_set_data_source_path(Cpu *c) {
    c->x[2] = c->x[1];
    ex_set_data_source(c);
}

static void ex_get_track_count(Cpu *c) {
    Extractor *e = self_state(c);
    if (movie_ptr_ok(c->x[1])) *(int32_t *)(uintptr_t)c->x[1] = (e && e->fmt) ? e->ntracks : 0;
    c->x[0] = (e && movie_ptr_ok(c->x[1])) ? 0 : 1;
}

static void ex_get_track_config(Cpu *c) {
    Extractor *e = self_state(c);
    int i = (int)c->x[1];
    MediaData *m = md(c->x[2]);
    md_clear(m);
    if (!e || !m || !e->fmt || i < 0 || i >= e->ntracks) { c->x[0] = 1; return; }
    AVStream *s = e->fmt->streams[e->map[i]];
    AVCodecParameters *p = s->codecpar;
    AVCodecParameters *cp = avcodec_parameters_alloc();
    if (cp && avcodec_parameters_copy(cp, p) >= 0) m->codecpar = cp;
    else if (cp) avcodec_parameters_free(&cp);
    if (p->codec_type == AVMEDIA_TYPE_VIDEO) {
        md_set_str(m, "mime", p->codec_id == AV_CODEC_ID_VP9 ? "video/x-vnd.on2.vp9" :
                              p->codec_id == AV_CODEC_ID_VP8 ? "video/x-vnd.on2.vp8" : "video/avc");
        md_set_int(m, "width", p->width);
        md_set_int(m, "height", p->height);
        int fps = s->avg_frame_rate.den ? s->avg_frame_rate.num / s->avg_frame_rate.den : 30;
        md_set_int(m, "frame-rate", fps ? fps : 30);
        md_set_int(m, "max-input-size", 4 << 20);
    } else {
        md_set_str(m, "mime", p->codec_id == AV_CODEC_ID_VORBIS ? "audio/vorbis" : "audio/mp4a-latm");
        md_set_int(m, "sample-rate", p->sample_rate);
        md_set_int(m, "channel-count", p->ch_layout.nb_channels);
        md_set_int(m, "max-input-size", 256 << 10);
    }
    if (e->fmt->duration > 0) md_set_int(m, "durationUs", e->fmt->duration);
    c->x[0] = 0;
}

static void ex_select_track(Cpu *c) {
    Extractor *e = self_state(c);
    int i = (int)c->x[1];
    if (i >= 0 && i < e->ntracks) e->selected |= 1ull << e->map[i];
    c->x[0] = 0;
}

static void ex_get_sample_track(Cpu *c) {
    Extractor *e = self_state(c);
    if (!e || !e->fmt) { c->x[0] = 1; return; }
    ex_fill(e);
    if (!e->have_pkt) { c->x[0] = 1; return; }
    uint64_t t = 0;
    for (int i = 0; i < e->ntracks; i++) if (e->map[i] == e->pkt->stream_index) t = (uint64_t)i;
    if (movie_ptr_ok(c->x[1])) *(uint64_t *)(uintptr_t)c->x[1] = t;
    c->x[0] = 0;
}

static void ex_read(Cpu *c) {
    Extractor *e = self_state(c);
    MBuffer *b = BUF(c->x[1]);
    if (!e || !e->fmt || !b) { c->x[0] = 1; return; }
    ex_fill(e);
    if (!e->have_pkt) { c->x[0] = 1; return; }
    uint32_t n = e->pkt->size > 0 ? (uint32_t)e->pkt->size : 0;
    if (!movie_ptr_ok(b->base)) { c->x[0] = 1; return; }
    if (n > b->capacity) { LOG("[movie] packet %u > buffer %llu\n", n, b->capacity); n = (uint32_t)b->capacity; }
    if (n && e->pkt->data) memcpy((void *)(uintptr_t)b->base, e->pkt->data, n);
    b->offset = 0;
    b->size = (int32_t)n;
    c->x[0] = 0;
}

static void ex_advance(Cpu *c) {
    Extractor *e = self_state(c);
    if (e->have_pkt) { av_packet_unref(e->pkt); e->have_pkt = false; }
    c->x[0] = 0;
}

static void ex_get_sample_time(Cpu *c) {
    Extractor *e = self_state(c);
    ex_fill(e);
    if (!e->have_pkt) { c->x[0] = 1; return; }
    AVStream *s = e->fmt->streams[e->pkt->stream_index];
    int64_t ts = e->pkt->pts != AV_NOPTS_VALUE ? e->pkt->pts : e->pkt->dts;
    *(int64_t *)(uintptr_t)c->x[1] = av_rescale_q(ts, s->time_base, (AVRational){1, 1000000});
    c->x[0] = 0;
}

// slot 8: SeekTo(int64 timeUs)
static void ex_seek(Cpu *c) {
    Extractor *e = self_state(c);
    if (!e->fmt) { c->x[0] = 1; return; }
    ex_flush_queues(e);
    av_seek_frame(e->fmt, -1, (int64_t)c->x[1], AVSEEK_FLAG_BACKWARD);
    c->x[0] = 0;
}

// slot 14: GetCachedDuration(out1, int64* durationUs) -- local files are fully cached
static void ex_cached_duration(Cpu *c) {
    Extractor *e = self_state(c);
    int64_t dur = e->fmt && e->fmt->duration > 0 ? e->fmt->duration : INT64_MAX / 4;
    if (c->x[1]) *(int64_t *)(uintptr_t)c->x[1] = 1;
    if (c->x[2]) *(int64_t *)(uintptr_t)c->x[2] = dur;
    c->x[0] = 0;
}

// Movie objects of this boot (host side; a reboot mid-movie closes them): vtables live in the HLE heap.
static uint64_t g_ex_vt, g_dec_vt;
#define MAX_MOVIE_OBJS 32
static void *g_movie_objs[2][MAX_MOVIE_OBJS];  // [0] Extractor, [1] Decoder
static pthread_mutex_t g_movie_lock = PTHREAD_MUTEX_INITIALIZER;
static void movie_track(int kind, void *p, bool add) {
    pthread_mutex_lock(&g_movie_lock);
    for (int i = 0; i < MAX_MOVIE_OBJS; i++)
        if (g_movie_objs[kind][i] == (add ? NULL : p)) { g_movie_objs[kind][i] = add ? p : NULL; break; }
    pthread_mutex_unlock(&g_movie_lock);
}

static void ex_dtor(Cpu *c) {
    Extractor *e = self_state(c);
    if (e) {
        ex_close_input(e);
        movie_track(0, e, false);
    }
    c->x[0] = 0;
}

static void movie_log_slot(Cpu *c) {
    static int n;
    if (n++ < 20) LOG("[movie] unimplemented virtual (lr=%llx)\n", c->x[30]);
    c->x[0] = 0;
}

#define EX_LOCKED(fn) \
    static void fn##_l(Cpu *c) { pthread_mutex_lock(&ex_lock); fn(c); pthread_mutex_unlock(&ex_lock); }
EX_LOCKED(ex_dtor)
EX_LOCKED(ex_get_track_count)
EX_LOCKED(ex_get_track_config)
EX_LOCKED(ex_select_track)
EX_LOCKED(ex_seek)
EX_LOCKED(ex_get_sample_track)
EX_LOCKED(ex_read)
EX_LOCKED(ex_advance)
EX_LOCKED(ex_get_sample_time)
EX_LOCKED(ex_cached_duration)
EX_LOCKED(ex_set_data_source)
EX_LOCKED(ex_set_data_source_path)

HLE_FUNC("_ZN5movie9ExtractorC1ENS_13ContainerTypeE", movie_extractor_ctor) {
    uint64_t vt = g_ex_vt;
    if (!vt) {
        HostFn f[16] = {ex_dtor_l, ex_dtor_l, ex_set_data_source_path_l, movie_log_slot, ex_get_track_count_l,
                        ex_get_track_config_l, ex_select_track_l, movie_log_slot, ex_seek_l, ex_get_sample_track_l,
                        ex_read_l, ex_advance_l, ex_get_sample_time_l, movie_log_slot, ex_cached_duration_l,
                        ex_set_data_source_l};
        vt = g_ex_vt = make_vtable(f, 16, "Extractor");
    }
    uint64_t *self = (uint64_t *)(uintptr_t)c->x[0];
    self[0] = vt;
    Extractor *e = calloc(1, sizeof(Extractor));
    self[1] = (uint64_t)(uintptr_t)e;
    movie_track(0, e, true);
}

// ------------------------------------------------------------------ Decoder
#define NIN 6
#define NOUT 12
#define NOUT_AUDIO 24
#define NOUT_MAX 24
#define NPENDING 24

typedef struct {
    int idx;
    int64_t time;
    uint32_t flags;
} OutReady;

typedef struct {
    AVCodecContext *ctx;
    AVFrame *frame;
    AVPacket *pkt;
    bool video;
    int nout;
    uint64_t events[4];  // input available, output available, format changed, error
    uint8_t *in_mem[NIN];
    uint32_t in_cap;
    bool in_busy[NIN];
    uint8_t *out_mem[NOUT_MAX];
    uint32_t out_cap, out_size[NOUT_MAX];
    bool out_busy[NOUT_MAX];
    OutReady ready[NOUT_MAX];
    int nready;
    int width, height, stride, sample_rate, channels;
    struct SwsContext *sws;
    uint8_t *rgba;
    AVFrame *pending[NPENDING];
    int64_t pending_time[NPENDING];
    int npending;
    bool eos_pending;
    int64_t eos_time;
    bool stopped;  // Stop / destroyed: no more events (see dec_stop)
    bool playing;  // a started video decoder, counted in g_movie_playing
    bool format_notified;
    bool format_acked;
    int notified_w, notified_h;
    uint32_t seen;  // the milestones logged (milestone)
    // Lock hierarchy (strict DAG, deadlock-free):
    //   codec_lock -> emit_lock -> lock
    // event_lock is a leaf lock (never combined with codec_lock/emit_lock/lock).
    pthread_mutex_t lock;
    pthread_mutex_t codec_lock;
    pthread_mutex_t emit_lock;
    pthread_mutex_t event_lock;
} Decoder;

// Each decoder's first start, input, decoded frame, output... logged once, always: a movie that freezes the game
// (the Great Plateau tower's on an Adreno 840, issue #22) shows in a user's log how far it got.
enum { MS_START = 1, MS_ACQ_IN = 2, MS_SEND = 4, MS_FRAME = 8, MS_ACQ_OUT = 16, MS_GET_OUT = 32, MS_REL_OUT = 64,
       MS_EOS = 128, MS_SEND_ERR = 256, MS_FMT_CHG = 512, MS_FMT_GET = 1024, MS_AUD_COPY = 2048 };
static bool milestone(Decoder *d, uint32_t bit) {
    if (__atomic_fetch_or(&d->seen, bit, __ATOMIC_RELAXED) & bit) return false;
    return true;
}
#define MILESTONE(d, bit, ...) \
    do { if (milestone(d, bit)) LOG("[movie] %s decoder: " __VA_ARGS__); } while (0)

// Input / output buffers live in the HLE heap, which only a reboot frees: buffers of destroyed decoders are kept
// for the next movie (the title's attract loop replays the opening, ~37 MB of buffers per showing).
static struct { uint8_t *mem; uint32_t size; } g_buf_pool[96];
static int g_nbuf_pool;
static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *buf_get(uint32_t size) {
    pthread_mutex_lock(&g_pool_lock);
    for (int i = 0; i < g_nbuf_pool; i++)
        if (g_buf_pool[i].size == size) {
            uint8_t *m = g_buf_pool[i].mem;
            g_buf_pool[i] = g_buf_pool[--g_nbuf_pool];
            pthread_mutex_unlock(&g_pool_lock);
            return m;
        }
    pthread_mutex_unlock(&g_pool_lock);
    return hle_alloc(size);
}
static void buf_put(uint8_t *m, uint32_t size) {
    if (!m) return;
    pthread_mutex_lock(&g_pool_lock);
    if (g_nbuf_pool < 96) g_buf_pool[g_nbuf_pool++].mem = m, g_buf_pool[g_nbuf_pool - 1].size = size;
    pthread_mutex_unlock(&g_pool_lock);
}

// Signal one of the game's decoder events unless the decoder was stopped. Serialized under event_lock so
// a Stop on another thread can't clear events mid-SignalEvent without stalling queue operations.
static void dec_signal(Cpu *c, Decoder *d, int i) {
    pthread_mutex_lock(&d->event_lock);
    if (!__atomic_load_n(&d->stopped, __ATOMIC_ACQUIRE) && d->events[i])
        signal_guest_event(c, d->events[i]);
    pthread_mutex_unlock(&d->event_lock);
}

typedef struct NvnTexture NvnTexture;
void renderer_upload_rgba(NvnTexture *t, const void *rgba, uint32_t w, uint32_t h, uint32_t stride);
extern NvnTexture *nvn_movie_resolve_texture(uint64_t base);
extern void nvn_sync_set_seq(uint64_t guest, uint64_t seq);

static void dec_configure(Cpu *c) {
    Decoder *d = self_state(c);
    MediaData *m = md(c->x[1]);
    AVCodecParameters *p = m ? m->codecpar : NULL;
    if (!d || !p) { LOG("[movie] Configure without codec parameters\n"); c->x[0] = 1; return; }
    const AVCodec *codec = avcodec_find_decoder(p->codec_id);
    if (!codec) { LOG("[movie] unsupported codec id %d\n", p->codec_id); c->x[0] = 1; return; }
    d->ctx = avcodec_alloc_context3(codec);
    if (!d->ctx) { c->x[0] = 1; return; }
    avcodec_parameters_to_context(d->ctx, p);
    d->ctx->thread_count = 4;
#ifdef __ANDROID__
    extern void plat_thread_allow_all(void);
    cpu_set_t prev_mask;
    bool restore_aff = (sched_getaffinity(0, sizeof prev_mask, &prev_mask) == 0);
    plat_thread_allow_all();
    int open_rc = avcodec_open2(d->ctx, codec, NULL);
    if (restore_aff) sched_setaffinity(0, sizeof prev_mask, &prev_mask);
    if (open_rc < 0) { LOG("[movie] cannot open decoder\n"); c->x[0] = 1; return; }
#else
    if (avcodec_open2(d->ctx, codec, NULL) < 0) { LOG("[movie] cannot open decoder\n"); c->x[0] = 1; return; }
#endif
    d->frame = av_frame_alloc();
    d->pkt = av_packet_alloc();
    d->video = p->codec_type == AVMEDIA_TYPE_VIDEO;
    d->nout = d->video ? NOUT : NOUT_AUDIO;
    d->width = p->width;
    d->height = p->height;
    d->stride = (p->width + 255) & ~255;
    d->sample_rate = p->sample_rate;
    d->channels = p->ch_layout.nb_channels;
    d->in_cap = d->video ? 4 << 20 : 256 << 10;
    d->out_cap = d->video ? (uint32_t)(d->stride * ((d->height + 15) & ~15) * 3 / 2) : 64 << 10;
    for (int i = 0; i < NIN; i++) d->in_mem[i] = buf_get(d->in_cap);
    for (int i = 0; i < d->nout; i++) d->out_mem[i] = buf_get(d->out_cap);
    LOG("[movie] decoder %s configured: %dx%d %d Hz %d ch\n", codec->name, d->width, d->height, d->sample_rate, d->channels);
    c->x[0] = 0;
}

static void dec_register_events(Cpu *c) {
    Decoder *d = self_state(c);
    if (!d || !movie_ptr_ok(c->x[1])) { c->x[0] = 1; return; }
    memcpy(d->events, (void *)(uintptr_t)c->x[1], sizeof d->events);
    c->x[0] = 0;
}

static void dec_output_format(Decoder *d, MediaData *m) {
    md_clear(m);
    if (d->video) {
        md_set_str(m, "mime", "video/raw");
        md_set_int(m, "width", d->width);
        md_set_int(m, "height", d->height);
        md_set_int(m, "nv12-y-stride", d->stride);
        md_set_int(m, "nv12-y-offset", 0);
        md_set_int(m, "nv12-uv-offset", d->stride * ((d->height + 15) & ~15));
        md_set_int(m, "nv12-colorspace", 0);
    } else {
        md_set_str(m, "mime", "audio/raw");
        md_set_int(m, "sample-rate", d->sample_rate);
        md_set_int(m, "channel-count", d->channels);
    }
}

static void dec_get_output_format(Cpu *c) {
    Decoder *d = self_state(c);
    dec_output_format(d, md(c->x[1]));
    if (d) {
        bool resume = false;
        bool has_ready = false;
        pthread_mutex_lock(&d->lock);
        d->format_acked = true;
        d->notified_w = d->width;
        d->notified_h = d->height;
        resume = !__atomic_load_n(&d->stopped, __ATOMIC_ACQUIRE);
        has_ready = d->nready > 0;
        pthread_mutex_unlock(&d->lock);
        MILESTONE(d, MS_FMT_GET, "GetOutputFormat queried (%dx%d)\n", d->video ? "video" : "audio", d->width, d->height);
        if (resume) {
            dec_signal(c, d, 0);
            if (has_ready) dec_signal(c, d, 1);
        }
    }
    c->x[0] = 0;
}
static void dec_get_output_buffer_format(Cpu *c) { dec_output_format(self_state(c), md(c->x[2])); c->x[0] = 0; }

// Video decoders started and not stopped: a movie is playing. The game shows one of its pictures per frame, so the
// frame rate is held at 30 meanwhile (runtime/hle/framepace.c; from SavageWindRecomp, MIT).
volatile int g_movie_playing;

static void dec_start(Cpu *c) {
    Decoder *d = self_state(c);
    pthread_mutex_lock(&d->event_lock);
    __atomic_store_n(&d->stopped, false, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&d->event_lock);
    pthread_mutex_lock(&d->lock);
    d->format_notified = false;
    d->format_acked = false;
    bool notify_fmt = d->video && d->width > 0 && d->height > 0 && d->events[2] != 0;
    if (notify_fmt) {
        d->format_notified = true;
        d->notified_w = d->width;
        d->notified_h = d->height;
    }
    if (d->video && !d->playing) d->playing = true, __atomic_add_fetch(&g_movie_playing, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&d->lock);
    MILESTONE(d, MS_START, "started\n", d->video ? "video" : "audio");
    if (notify_fmt) {
        MILESTONE(d, MS_FMT_CHG, "format changed signaled (%dx%d)\n", d->video ? "video" : "audio", d->width, d->height);
        dec_signal(c, d, 2);
    }
    dec_signal(c, d, 0);  // all input buffers are free
    c->x[0] = 0;
}

// slot 6: Stop. The game's player (0x7000912640) stops both decoders, stops its renderer threads, deletes the
// decoders and nulls its pointers to them, and only then tells its decoder thread (0x70009114b0) to exit: an event
// of ours still set by then wakes that thread into a virtual call through the null decoder (signal 11 after the
// title's attract movie, when the thread was slow to run). A stopped hardware decoder signals nothing, so stop
// signalling here and clear what is still set.
static void dec_stop(Cpu *c) {
    Decoder *d = self_state(c);
    static uint64_t clear_event;
    if (!clear_event) clear_event = guest_sym("_ZN2nn2os10ClearEventEPNS0_9EventTypeE");
    pthread_mutex_lock(&d->lock);
    if (d->playing) d->playing = false, __atomic_sub_fetch(&g_movie_playing, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&d->lock);
    pthread_mutex_lock(&d->event_lock);
    if (!__atomic_load_n(&d->stopped, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&d->stopped, true, __ATOMIC_RELEASE);
        LOG("[movie] decoder %s stopped\n", d->video ? "video" : "audio");
        Cpu saved = *c;
        for (int i = 0; i < 4; i++)
            if (d->events[i]) { c->x[0] = d->events[i]; guest_call(c, clear_event); }
        *c = saved;
    }
    pthread_mutex_unlock(&d->event_lock);
    c->x[0] = 0;
}

static uint64_t n_acq_in, n_send, n_acq_out, n_get_out, n_rel_out, n_frames;
static void movie_stats(void) {
#ifdef __ANDROID__
    // (LARECOMP_LOG_MOVIE=1 only: the title movie loops, and these lines pushed everything else out of logcat's buffer)
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_LOG_MOVIE") != NULL;
    if (!on) return;
#endif
    static uint64_t last;
    uint64_t now = n_acq_in + n_send + n_acq_out + n_rel_out;
    if (now / 200 != last / 200)
        LOG("[movie] acq_in %llu send %llu frames %llu acq_out %llu get_out %llu rel_out %llu\n", n_acq_in, n_send,
            n_frames, n_acq_out, n_get_out, n_rel_out);
    last = now;
}

static inline int dec_nout(const Decoder *d) {
    return (d && d->nout > 0 && d->nout <= NOUT_MAX) ? d->nout : NOUT;
}

static void dec_acquire_input(Cpu *c) {
    Decoder *d = self_state(c);
    n_acq_in++;
    movie_stats();
    pthread_mutex_lock(&d->lock);
    int nout = dec_nout(d);
    int out_free = 0;
    for (int i = 0; i < nout; i++) if (!d->out_busy[i]) out_free++;
    if (out_free < 2 || d->npending) { pthread_mutex_unlock(&d->lock); c->x[0] = 1; return; }  // backpressure
    int idx = -1, free_n = 0;
    for (int i = 0; i < NIN; i++)
        if (!d->in_busy[i]) { if (idx < 0) idx = i; else free_n++; }
    if (idx >= 0) d->in_busy[idx] = true;
    pthread_mutex_unlock(&d->lock);
    if (idx < 0) { c->x[0] = 1; return; }
    MILESTONE(d, MS_ACQ_IN, "first input buffer to the game\n", d->video ? "video" : "audio");
    if (movie_ptr_ok(c->x[1])) *(int32_t *)(uintptr_t)c->x[1] = idx;
    if (movie_ptr_ok(c->x[2])) *(int32_t *)(uintptr_t)c->x[2] = free_n;
    c->x[0] = 0;
}

static void dec_get_input_buffer(Cpu *c) {
    Decoder *d = self_state(c);
    int i = (int)c->x[1];
    MBuffer *b = BUF(c->x[2]);
    if (!d || !b || i < 0 || i >= NIN) { c->x[0] = 1; return; }
    memset(b, 0, sizeof *b);
    b->base = (uint64_t)(uintptr_t)d->in_mem[i];
    b->capacity = d->in_cap;
    c->x[0] = 0;
}

// NEON-accelerated U/V plane interleaving for YUV420P -> NV12.
static inline void interleave_uv_nv12(uint8_t *dst, const uint8_t *u, const uint8_t *v, int pairs) {
    int x = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (; x + 16 <= pairs; x += 16) {
        uint8x16x2_t uv = {{vld1q_u8(u + x), vld1q_u8(v + x)}};
        vst2q_u8(dst + 2 * x, uv);
    }
#endif
    for (; x < pairs; x++) {
        dst[2 * x] = u[x];
        dst[2 * x + 1] = v[x];
    }
}

// Pure frame conversion into caller-owned buffer o; requires NO locks.
static uint32_t convert_frame_to_buf(const Decoder *d, const AVFrame *f, uint8_t *o, uint32_t flags) {
    if (flags & MOVIE_EOS) return 0;
    if (d->video) {
        int h = d->height, w = d->width, uv_off = d->stride * ((h + 15) & ~15);
        for (int y = 0; y < h; y++) memcpy(o + y * d->stride, f->data[0] + y * f->linesize[0], w);
        if (f->format == AV_PIX_FMT_NV12 && f->data[1]) {
            for (int y = 0; y < h / 2; y++) memcpy(o + uv_off + y * d->stride, f->data[1] + y * f->linesize[1], w);
        } else if (f->data[1] && f->data[2]) {
            for (int y = 0; y < h / 2; y++)
                interleave_uv_nv12(o + uv_off + y * d->stride, f->data[1] + y * f->linesize[1], f->data[2] + y * f->linesize[2], w / 2);
        }
        return (uint32_t)(uv_off + d->stride * (h / 2));
    }
    // planar float / s16p / interleaved s16 -> interleaved s16
    int ch = f->ch_layout.nb_channels, n = f->nb_samples;
    int16_t *out = (int16_t *)o;
    if (ch <= 0) { ch = 1; n = 0; }
    if ((uint32_t)(n * ch * 2) > d->out_cap) n = (int)(d->out_cap / (ch * 2));
    // FFmpeg reorders Vorbis 5.1 to FL FR FC LFE BL BR; the game expects Vorbis order (FL FC FR BL BR LFE)
    // and reorders itself.
    static const int vorbis51[6] = {0, 2, 1, 4, 5, 3};
    bool native = ch == 6 && d->ctx->codec_id == AV_CODEC_ID_VORBIS;
    if (f->format == AV_SAMPLE_FMT_S16) {
        memcpy(out, f->data[0], (size_t)n * (size_t)ch * 2);
    } else if (f->format == AV_SAMPLE_FMT_S16P) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < ch; k++) {
                int src = native ? vorbis51[k] : k;
                out[i * ch + k] = ((const int16_t *)f->data[src])[i];
            }
    } else {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < ch; k++) {
                int src = native ? vorbis51[k] : k;
                float s = f->format == AV_SAMPLE_FMT_FLTP ? ((const float *)f->data[src])[i]
                        : f->format == AV_SAMPLE_FMT_FLT  ? ((const float *)f->data[0])[i * ch + src]
                        : 0.0f;
                if (s > 1.0f) s = 1.0f;
                if (s < -1.0f) s = -1.0f;
                out[i * ch + k] = (int16_t)(s * 32767.0f);
            }
    }
    return (uint32_t)(n * ch * 2);
}

// Reserve an output slot under d->lock, convert outside d->lock, then publish under d->lock.
// Caller holds emit_lock (to preserve strict output FIFO order) and must NOT hold d->lock.
static bool emit_frame_unlocked(Decoder *d, const AVFrame *f, int64_t time, uint32_t flags, bool check_pending) {
    int slot = -1;
    uint8_t *o = NULL;
    int nout = dec_nout(d);
    pthread_mutex_lock(&d->lock);
    if (check_pending && d->npending) { pthread_mutex_unlock(&d->lock); return false; }
    for (int i = 0; i < nout; i++) if (!d->out_busy[i]) { slot = i; break; }
    if (slot < 0) { pthread_mutex_unlock(&d->lock); return false; }
    d->out_busy[slot] = true;
    o = d->out_mem[slot];
    pthread_mutex_unlock(&d->lock);

    uint32_t size = o ? convert_frame_to_buf(d, f, o, flags) : 0;

    pthread_mutex_lock(&d->lock);
    d->out_size[slot] = size;
    if (d->nready < nout) d->ready[d->nready++] = (OutReady){slot, time, flags};
    pthread_mutex_unlock(&d->lock);
    return true;
}

// Emit queued frames (and a pending end-of-stream marker) into free output slots without holding d->lock across conversion.
static bool flush_pending_unlocked(Decoder *d) {
    bool any = false;
    int nout = dec_nout(d);
    pthread_mutex_lock(&d->emit_lock);
    for (;;) {
        AVFrame *pf = NULL;
        int64_t pt = 0;
        bool emit_eos = false;
        pthread_mutex_lock(&d->lock);
        int slot = -1;
        for (int i = 0; i < nout; i++) if (!d->out_busy[i]) { slot = i; break; }
        if (slot < 0) { pthread_mutex_unlock(&d->lock); break; }
        if (d->npending > 0) {
            pf = d->pending[0];
            pt = d->pending_time[0];
            memmove(d->pending, d->pending + 1, (d->npending - 1) * sizeof d->pending[0]);
            memmove(d->pending_time, d->pending_time + 1, (d->npending - 1) * sizeof d->pending_time[0]);
            d->npending--;
            d->out_busy[slot] = true;
        } else if (d->eos_pending) {
            emit_eos = true;
            pt = d->eos_time;
            d->eos_pending = false;
            d->out_busy[slot] = true;
        }
        uint8_t *o = d->out_mem[slot];
        pthread_mutex_unlock(&d->lock);

        if (!pf && !emit_eos) break;
        uint32_t size = o ? convert_frame_to_buf(d, pf, o, emit_eos ? MOVIE_EOS : 0) : 0;
        if (pf) av_frame_free(&pf);

        pthread_mutex_lock(&d->lock);
        d->out_size[slot] = size;
        if (d->nready < nout) d->ready[d->nready++] = (OutReady){slot, pt, emit_eos ? MOVIE_EOS : 0};
        pthread_mutex_unlock(&d->lock);
        any = true;
    }
    pthread_mutex_unlock(&d->emit_lock);
    return any;
}

static void dec_send_input(Cpu *c) {
    Decoder *d = self_state(c);
    n_send++;
    int idx = (int)c->x[1], off = (int)c->x[2], size = (int)c->x[3];
    int64_t time = (int64_t)c->x[4];
    uint32_t flags = (uint32_t)c->x[5];
    bool produced = false;
    bool signal_fmt = false;
    bool hold_in = false;

    pthread_mutex_lock(&d->codec_lock);
    if (size > 0 && idx >= 0 && idx < NIN && d->in_mem[idx]) {
        av_packet_unref(d->pkt);
        d->pkt->data = d->in_mem[idx] + off;
        d->pkt->size = size;
        d->pkt->pts = time;
        int r = avcodec_send_packet(d->ctx, d->pkt);
        MILESTONE(d, MS_SEND, "first packet: %d bytes, flags %x\n", d->video ? "video" : "audio", size, flags);
        if (r < 0) MILESTONE(d, MS_SEND_ERR, "the decoder refused a packet (%d)\n", d->video ? "video" : "audio", r);
    }
    if (flags & MOVIE_EOS) MILESTONE(d, MS_EOS, "end of the stream\n", d->video ? "video" : "audio");
    if (flags & MOVIE_EOS) avcodec_send_packet(d->ctx, NULL);

    while (avcodec_receive_frame(d->ctx, d->frame) == 0) {
        int64_t t = d->frame->pts != AV_NOPTS_VALUE ? d->frame->pts : time;
        if (d->video && d->frame->width > 0 && d->frame->height > 0 &&
            (!d->format_notified || d->frame->width != d->notified_w || d->frame->height != d->notified_h)) {
            pthread_mutex_lock(&d->lock);
            d->width = d->frame->width;
            d->height = d->frame->height;
            d->stride = (d->width + 255) & ~255;
            d->format_notified = true;
            d->notified_w = d->width;
            d->notified_h = d->height;
            pthread_mutex_unlock(&d->lock);
            signal_fmt = true;
        }
        pthread_mutex_lock(&d->emit_lock);
        bool emitted = emit_frame_unlocked(d, d->frame, t, 0, true);
        pthread_mutex_unlock(&d->emit_lock);
        if (!emitted) {
            pthread_mutex_lock(&d->lock);
            if (d->npending < NPENDING) {
                d->pending[d->npending] = av_frame_clone(d->frame);
                d->pending_time[d->npending++] = t;
            } else {
                LOG("[movie] output queue full, dropping frame\n");
            }
            pthread_mutex_unlock(&d->lock);
        }
        n_frames++;
        MILESTONE(d, MS_FRAME, "first frame decoded (%dx%d, format %d)\n", d->video ? "video" : "audio",
                  d->frame->width, d->frame->height, d->frame->format);
        produced = true;
    }
    if (flags & MOVIE_EOS) {
        pthread_mutex_lock(&d->lock);
        d->eos_pending = true;
        d->eos_time = time;
        pthread_mutex_unlock(&d->lock);
    }
    produced |= flush_pending_unlocked(d);

    pthread_mutex_lock(&d->lock);
    if (d->video && produced && !d->format_acked && d->events[2]) {
        signal_fmt = true;
        hold_in = true;
    }
    if (idx >= 0 && idx < NIN) d->in_busy[idx] = false;
    pthread_mutex_unlock(&d->lock);
    pthread_mutex_unlock(&d->codec_lock);

    if (signal_fmt) {
        MILESTONE(d, MS_FMT_CHG, "format changed signaled (%dx%d)\n", d->video ? "video" : "audio", d->width, d->height);
        dec_signal(c, d, 2);
    }
    if (!hold_in) dec_signal(c, d, 0);
    if (produced) dec_signal(c, d, 1);
    c->x[0] = 0;
}

static void dec_acquire_output(Cpu *c) {
    Decoder *d = self_state(c);
    n_acq_out++;
    pthread_mutex_lock(&d->lock);
    if (!d->nready) { pthread_mutex_unlock(&d->lock); c->x[0] = 1; return; }
    OutReady r = d->ready[0];
    memmove(d->ready, d->ready + 1, --d->nready * sizeof *d->ready);
    int remaining = d->nready;
    pthread_mutex_unlock(&d->lock);
    MILESTONE(d, MS_ACQ_OUT, "first output to the game\n", d->video ? "video" : "audio");
    if (movie_ptr_ok(c->x[1])) *(int32_t *)(uintptr_t)c->x[1] = r.idx;
    if (movie_ptr_ok(c->x[2])) *(int64_t *)(uintptr_t)c->x[2] = r.time;
    if (movie_ptr_ok(c->x[3])) *(uint32_t *)(uintptr_t)c->x[3] = r.flags;
    if (movie_ptr_ok(c->x[4])) *(int32_t *)(uintptr_t)c->x[4] = remaining;
    c->x[0] = 0;
}

static void dec_get_output_buffer(Cpu *c) {
    Decoder *d = self_state(c);
    n_get_out++;
    int i = (int)c->x[1];
    MBuffer *b = BUF(c->x[2]);
    int nout = dec_nout(d);
    if (!d || !b || i < 0 || i >= nout || !d->out_mem[i]) { c->x[0] = 1; return; }
    MILESTONE(d, MS_GET_OUT, "first output buffer: base %llx capacity %llu offset %d\n", d->video ? "video" : "audio",
              (unsigned long long)b->base, (unsigned long long)b->capacity, b->offset);
    if (d->video && movie_ptr_ok(b->base) && b->capacity == 8) {
        // texture output mode: the buffer points at the game's NVNtexture; write RGBA into it
        NvnTexture *t = nvn_movie_resolve_texture(b->base);
        int w = d->width, h = d->height;
        if (!t || (uint64_t)(uintptr_t)t < 0x10000ull || w <= 0 || h <= 0 || d->stride <= 0) { c->x[0] = 1; return; }
        if (!d->sws)
            d->sws = sws_getContext(w, h, AV_PIX_FMT_NV12, w, h, AV_PIX_FMT_RGBA, SWS_BILINEAR, NULL, NULL, NULL);
        if (!d->rgba) d->rgba = malloc((size_t)w * h * 4);
        if (!d->sws || !d->rgba) { c->x[0] = 1; return; }
        const uint8_t *src[2] = {d->out_mem[i], d->out_mem[i] + d->stride * ((h + 15) & ~15)};
        int src_stride[2] = {d->stride, d->stride};
        uint8_t *dst[1] = {d->rgba};
        int dst_stride[1] = {w * 4};
        sws_scale(d->sws, src, src_stride, 0, h, dst, dst_stride);
        renderer_upload_rgba(t, d->rgba, (uint32_t)w, (uint32_t)h, (uint32_t)w * 4);
        if (movie_ptr_ok(b->nvn_sync)) nvn_sync_set_seq(b->nvn_sync, 0);
        c->x[0] = 0;
        return;
    }
    if (d->video && movie_ptr_ok(b->base) && b->capacity > 8) {
        // the game's own buffer (BOTW's player: the memory pool under the texture it draws, SetDataAndCapacity +
        // SetRange, released right after): the frame is copied in. Pointing the buffer at ours left that memory as
        // it was - colored noise for the whole movie (the Great Plateau tower's, 2026-10-25).
        uint64_t room = b->capacity - (uint64_t)(b->offset > 0 ? b->offset : 0);
        uint8_t *dst = (uint8_t *)(uintptr_t)(b->base + (uint64_t)(b->offset > 0 ? b->offset : 0));
        int w = d->width ? d->width : 1280, h = d->height ? d->height : 720;
        uint64_t tight_nv12 = (uint64_t)w * h * 3 / 2;
        uint32_t n;
        if (room >= tight_nv12 && (room == tight_nv12 || !g_movie_queried_nv12_stride)) {
            n = (uint32_t)tight_nv12;
            plat_write_prepare((uint64_t)(uintptr_t)dst, n);
            // When the game did not query nv12-y-stride / nv12-uv-offset (or provided an exact w*h*1.5 buffer),
            // write tightly-packed NV12 (w*h luma rows followed immediately by w*(h/2) chroma rows).
            if (d->stride == w && ((h + 15) & ~15) == h) {
                memcpy(dst, d->out_mem[i], n);
            } else {
                const uint8_t *uv = d->out_mem[i] + (size_t)d->stride * ((h + 15) & ~15);
                for (int y = 0; y < h; y++) memcpy(dst + (size_t)y * w, d->out_mem[i] + (size_t)y * d->stride, w);
                for (int y = 0; y < h / 2; y++) memcpy(dst + (size_t)w * h + (size_t)y * w, uv + (size_t)y * d->stride, w);
            }
        } else {
            n = d->out_size[i] < room ? d->out_size[i] : (uint32_t)room;
            plat_write_prepare((uint64_t)(uintptr_t)dst, n);
            memcpy(dst, d->out_mem[i], n);
        }
        static int nlog;
        if (getenv("LARECOMP_LOG_MOVIE") && nlog++ < 4) {
            LOG("[movie] frame into the game's buffer %llx (capacity %llu, offset %d, size %d): %u bytes, stride %d\n",
                (unsigned long long)b->base, (unsigned long long)b->capacity, b->offset, b->size, n, d->stride);
            extern void nvn_log_textures_over(uint64_t lo, uint64_t hi);
            if (nlog == 1) nvn_log_textures_over(b->base, b->base + b->capacity);
        }
        b->size = (int32_t)n;
        c->x[0] = 0;
        return;
    }
    if (!d->video && movie_ptr_ok(b->base) && b->capacity > 0) {
        // Caller supplied its own PCM destination buffer (e.g. Ryza MovieAudioRenderer: SetDataAndCapacity +
        // SetRange, reads only buf.Size(), releases the output index, then copies from its own base pointer).
        uint64_t off = (uint64_t)(b->offset > 0 ? b->offset : 0);
        uint64_t room = off < b->capacity ? b->capacity - off : 0;
        uint8_t *dst = (uint8_t *)(uintptr_t)(b->base + off);
        uint32_t n = d->out_size[i] < room ? d->out_size[i] : (uint32_t)room;
        if (n > 0) {
            plat_write_prepare((uint64_t)(uintptr_t)dst, n);
            memcpy(dst, d->out_mem[i], n);
        }
        b->size = (int32_t)n;
        MILESTONE(d, MS_AUD_COPY, "copied first %u PCM bytes into guest buffer %llx (cap %llu, off %llu)\n",
                  "audio", n, (unsigned long long)b->base, (unsigned long long)b->capacity,
                  (unsigned long long)off);
        c->x[0] = 0;
        return;
    }
    memset(b, 0, sizeof *b);
    b->base = (uint64_t)(uintptr_t)d->out_mem[i];
    b->capacity = d->out_cap;
    b->size = (int32_t)d->out_size[i];
    c->x[0] = 0;
}

static void dec_release_output(Cpu *c) {
    Decoder *d = self_state(c);
    int i = (int)c->x[1];
    n_rel_out++;
    MILESTONE(d, MS_REL_OUT, "first output released\n", d->video ? "video" : "audio");
    // Mark output slot free quickly under d->lock, then flush any pending frames without blocking FFmpeg decode.
    int nout = dec_nout(d);
    pthread_mutex_lock(&d->lock);
    if (i >= 0 && i < nout) d->out_busy[i] = false;
    bool has_pending = d->npending > 0 || d->eos_pending;
    pthread_mutex_unlock(&d->lock);
    bool produced = has_pending ? flush_pending_unlocked(d) : false;
    dec_signal(c, d, 0);  // input may be accepted again
    if (produced) dec_signal(c, d, 1);
    c->x[0] = 0;
}

static void dec_dtor(Cpu *c) {
    Decoder *d = self_state(c);
    if (!d) { c->x[0] = 0; return; }
    dec_stop(c);
    int nout = dec_nout(d);
    pthread_mutex_lock(&d->codec_lock);
    pthread_mutex_lock(&d->emit_lock);
    pthread_mutex_lock(&d->lock);
    if (d->ctx) avcodec_free_context(&d->ctx);
    for (int i = 0; i < NIN; i++) buf_put(d->in_mem[i], d->in_cap), d->in_mem[i] = NULL;
    for (int i = 0; i < nout; i++) buf_put(d->out_mem[i], d->out_cap), d->out_mem[i] = NULL;
    for (int i = 0; i < d->npending; i++) av_frame_free(&d->pending[i]);
    d->npending = d->nready = 0;
    av_frame_free(&d->frame);
    av_packet_free(&d->pkt);
    if (d->sws) sws_freeContext(d->sws), d->sws = NULL;
    free(d->rgba), d->rgba = NULL;
    pthread_mutex_unlock(&d->lock);
    pthread_mutex_unlock(&d->emit_lock);
    pthread_mutex_unlock(&d->codec_lock);
    movie_track(1, d, false);  // (d itself stays: the game's object may still point at it)
    c->x[0] = 0;
}

// Reboot: close what a movie left open (decoder threads, the file), new vtables in the next boot's HLE heap.
RT_ON_RESET(movie_reset) {
    for (int i = 0; i < MAX_MOVIE_OBJS; i++) {
        Extractor *e = g_movie_objs[0][i];
        if (e) ex_close_input(e);
        Decoder *d = g_movie_objs[1][i];
        if (d && d->ctx) avcodec_free_context(&d->ctx);
        g_movie_objs[0][i] = g_movie_objs[1][i] = NULL;
    }
    g_ex_vt = g_dec_vt = 0;
    g_movie_playing = 0;
    g_nbuf_pool = 0;  // (the HLE heap starts over)
    g_movie_queried_nv12_stride = false;
    g_skip_held = false, g_skip_pressed_at = 0;
}

static void dec_get_counts(Cpu *c) {  // slot 14: GetOutputBufferSize(int *size, int *alignment) queried after Configure
    Decoder *d = self_state(c);
    if (c->x[1]) *(int32_t *)(uintptr_t)c->x[1] = d ? (int32_t)d->out_cap : 0;
    if (c->x[2]) *(int32_t *)(uintptr_t)c->x[2] = d && d->video ? 32 : 2;
    c->x[0] = 0;
}

HLE_FUNC("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", movie_decoder_ctor) {
    uint64_t vt = g_dec_vt;
    if (!vt) {
        HostFn f[19] = {dec_dtor, dec_dtor, dec_configure, dec_register_events, dec_get_output_format,
                        dec_start, dec_stop, ok, ok, dec_acquire_input, dec_get_input_buffer, dec_send_input,
                        dec_acquire_output, dec_get_output_buffer, dec_get_counts, dec_release_output, ok,
                        movie_log_slot, dec_get_output_buffer_format};
        vt = g_dec_vt = make_vtable(f, 19, "Decoder");
    }
    uint64_t *self = (uint64_t *)(uintptr_t)c->x[0];
    LOG("[movie] decoder ctor: type=%u output_format=%u mode=%u\n",
        (unsigned)c->x[1], (unsigned)c->x[2], (unsigned)c->x[3]);
    Decoder *d = calloc(1, sizeof *d);
    movie_track(1, d, true);
    pthread_mutex_init(&d->lock, NULL);
    pthread_mutex_init(&d->codec_lock, NULL);
    pthread_mutex_init(&d->emit_lock, NULL);
    pthread_mutex_init(&d->event_lock, NULL);
    self[0] = vt;
    self[1] = (uint64_t)(uintptr_t)d;
}
// BOTW's 2017 SDK: no mode / thread arguments (the constructor above doesn't use them). Its decoder's virtual methods
// are assumed to be in the same slots as the 2019 SDK's: not checked yet (docs/BOTW-PORT.md, Fase 5).
HLE_FUNC("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatE", movie_decoder_ctor_old) { movie_decoder_ctor(c); }
