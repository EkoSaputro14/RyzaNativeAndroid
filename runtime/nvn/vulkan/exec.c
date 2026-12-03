// Executes recorded NVN command lists with Vulkan (port of renderer.m; same structure, same behaviour).
#include <SDL3/SDL_cpuinfo.h>
#include <SDL3/SDL_timer.h>
#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#endif

#include "../../hle.h"
#include "../../kernel.h"
#include "shaders.h"
#include "vk.h"
#include "stall_trace.h"
uint64_t renderer_present_count(void);
#include "timing_trace.h"
#include "../renderer.h"
#include "../../settings.h"
#include "../../paths.h"
#include "ryza_forensics.h"
#include "precompute.h"
#include "watch.h"
#include "barrier_bits.h"


static inline bool ryza_guest_readable(uint64_t addr, uint64_t size) {
    return size > 0 && addr >= GUEST_LO && addr <= GUEST_HI && size <= GUEST_HI - addr;
}

static inline VkSpan vk_transient_copy_padded4(const void *src, uint64_t bytes) {
    VkSpan s = vk_transient(bytes + 4, 4);
    if (bytes) memcpy(s.ptr, src, (size_t)bytes);
    memset((uint8_t *)s.ptr + bytes, 0, 4);
    return s;
}

// LARECOMP_AB (vk_ab, below): AB() costs no call while it is not set - it is asked per constant buffer and per pass
static int ab_n = -1;  // (LARECOMP_AB's frame count; 0: no A/B)
int vk_ab(const char *what);
#define AB(what) (ab_n == 0 ? -1 : vk_ab(what))
static uint64_t hash_words(uint64_t h, const void *p, size_t n);

static uint64_t stat_draws, stat_skipped, stat_postfx_culled, stat_passes, stat_dispatches, stat_wait_ns, stat_flushes, stat_feedback_copies;
static uint64_t stat_dchained;  // (dispatches with no barrier before them: dchain)
static uint64_t stat_feedback_reads;  // (attachments sampled as they are: only read, resolve_feedback)
static uint64_t stat_inplace_breaks;  // (passes ended so a draw reads a target the pass wrote: resolve_feedback)
static uint64_t stat_upload_bytes;
static uint64_t stat_cb_bytes[2], stat_cb_n[2], stat_cb_copied, stat_cbwin;  // (LARECOMP_LOG_CBUF_BYTES: game constant buffers bound,
                                                                 // fixed [0] / dynamically indexed [1], and bytes copied)
static uint64_t stat_pipe_binds, stat_set_binds;  // (graphics draws: pipelines / descriptor sets bound)
// LARECOMP_VK_PROF=1: render-thread time per category in the fps log (exec = whole command lists, draw = draw(),
// sets = descriptor sets incl. cbuf copies, vtx = index scan + vertex copies, submit = vkQueueSubmit2)
static int prof = -1;
static uint64_t prof_dsw, prof_cbuf, prof_set_hits, prof_set_miss;  // (sets: driver writes, cbuf copies, set cache)
static uint64_t prof_exec, prof_draw, prof_sets, prof_vtx, prof_submit, prof_pre, prof_key, prof_dyn, prof_tex, prof_up, prof_gpu;
static VkQueryPool prof_qp;
static uint64_t cum_exec, cum_wait, cum_draws, cum_submits, cum_draw_prep, cum_submit_ns;  // (profiling) never reset: hitch log
#ifdef __ANDROID__
uint64_t vk_cum_wait_ns(void) { return cum_wait; }  // (the performance overlay: time spent waiting on the GPU)
#endif
static uint32_t prof_end_line[4096];  // passes ended, by the exec.c line that ended them (0: submit / present)
uint64_t prof_views_created;  // textures.c vk_image_view cache misses
uint64_t prof_up_ns = ~0ull;  // textures.c upload checks (~0: profiling off)
uint64_t prof_up_cum;  // (the same, never reset)
#define PROF_T0() uint64_t prof_t0_ = prof ? SDL_GetTicksNS() : 0
#define PROF_ADD(v) do { if (prof) v += SDL_GetTicksNS() - prof_t0_; } while (0)
static _Atomic int stat_compiles;
static _Atomic int stat_compiles_pending;
int vk_compiles_pending(void) { return atomic_load_explicit(&stat_compiles_pending, memory_order_relaxed); }
static _Atomic uint64_t cum_compiles;
static _Atomic uint64_t s_game_busy_ns_acc, s_game_busy_max_ns, s_game_busy_frames;
static _Atomic uint64_t s_sync_wait_ns_acc, s_sync_wait_count, s_frame_sync_wait_ns;
static _Atomic uint64_t s_gcopy_ns_acc;
static _Atomic uint64_t s_split_guest_ns, s_split_sync_ns, s_split_present_ns, s_split_copy_ns;
static _Atomic uint64_t s_iv_guest_ns, s_iv_sync_ns, s_iv_present_ns, s_iv_gcopy_ns;
static _Atomic uint64_t s_iv_wt_ns, s_iv_wt_fault_ns, s_iv_wt_query_ns, s_iv_wt_faults, s_iv_split_frames;
static __thread int s_sync_wait_depth;
static uint64_t stat_wait_game_ns;
static _Atomic bool s_pcache_dirty;

void vk_sync_wait_enter(void) { s_sync_wait_depth++; }
void vk_sync_wait_leave(void) { if (s_sync_wait_depth > 0) s_sync_wait_depth--; }
bool vk_in_sync_wait(void) { return s_sync_wait_depth > 0; }

void vk_record_nvn_sync_wait(uint64_t ns) {
    atomic_fetch_add(&s_sync_wait_ns_acc, ns);
    atomic_fetch_add(&s_frame_sync_wait_ns, ns);
    atomic_fetch_add(&s_sync_wait_count, 1);
}
static uint64_t op_counts[CMD_COUNT];
bool g_debug_frame;
static char stats_text[3072];
void vk_collect_dead(void);

// ================================================================== submissions
// A submission = optional upload command buffer + the main one, signalling the timeline with its number.
#ifdef __ANDROID__
#define SUBS 64  // (Increased to 64: prevents ring slot wrap-around stalls during streaming upload bursts)
#else
#define SUBS 8
#endif
enum { FENCE_IDLE = 0, FENCE_SUBMITTED = 1, FENCE_SIGNALED = 2 };
typedef struct {
    VkCommandBuffer main, upload;
    VkCommandPool cpool;  // (their own pool, reset whole when the slot is reused - begin_cb)
    bool main_begun, upload_begun, ts;  // ts: GPU timestamps written (profiling)
    bool barrier_clean;                 // mhrise-arch tight_barriers: no GPU work recorded on main since last barrier
    uint8_t dirty_mask;                 // mhrise-arch v3: bit 0 = gfx render pass writes, bit 1 = compute/transfer writes
    uint64_t seq;
    VkFence done_fence;
    uint64_t fence_seq;
    uint8_t fence_state;
    VkDescriptorPool pools[16];
    int npools, cur_pool;
} Sub;
static Sub subs[SUBS];
static int cur_sub;
static _Atomic bool g_batch_pending;
static void ss_forget(void);
static uint64_t submit_seq;  // last submitted
#ifdef __ANDROID__
// The last submission with the game's commands in it (backend_execute's), and whether some are not submitted yet.
// The game's fences (nvnQueueFenceSync) right after its submission went to the next one - the window's present,
// which waits for a window image: its waits followed the compositor (SyncWait 8-17 ms a frame) rather than its own
// GPU work, all of which is ahead of the present in the queue. LARECOMP_FENCE_PRESENT=1: as before.
static uint64_t work_seq;
static bool game_pending;
static uint64_t last_submit_ns;  // (begin_pass: LARECOMP_VK_CHUNK_US)
#endif
static pthread_mutex_t seq_lock = PTHREAD_MUTEX_INITIALIZER;
static bool in_pass;
static bool pending_frag_barrier;
static uint32_t pass_written;  // (the attachments this pass's draws wrote so far: draw_writes)
static uint32_t pass_dup_null;  // (color slots left unbound: their image is bound in another slot - begin_pass)
static const void *g_cur_rec;   // (exec_list: the record being run)
static struct { const void *rec; uint32_t aspects; } lclear[16];  // (clears the pass's load operations did: begin_pass)
static int nlclear;
static int naliases;

static _Atomic uint64_t done_seq_cache;
static _Atomic uint64_t cq_resolved_seq;
static _Atomic uint32_t wb_busy_count;
static _Atomic uint32_t wb_guest_busy_count;
static pthread_mutex_t fence_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t fence_done_seq;

static inline uint64_t done_seq_advance(uint64_t v) {
    uint64_t cur = atomic_load_explicit(&done_seq_cache, memory_order_acquire);
    while (v > cur) {
        if (atomic_compare_exchange_weak_explicit(&done_seq_cache, &cur, v, memory_order_release, memory_order_acquire))
            return v;
    }
    return cur;
}

static inline void cq_resolved_advance(uint64_t v) {
    uint64_t cur = atomic_load_explicit(&cq_resolved_seq, memory_order_acquire);
    while (v > cur) {
        if (atomic_compare_exchange_weak_explicit(&cq_resolved_seq, &cur, v, memory_order_release, memory_order_acquire))
            return;
    }
}

uint64_t vk_submitted_seq(void) {
    return __atomic_load_n(&submit_seq, __ATOMIC_ACQUIRE);
}

static _Atomic uint64_t s_sem_val_ns, s_sem_val_r_ns, s_sem_val_calls;
static _Atomic uint64_t s_sub_endp_ns, s_sub_slot_ns, s_sub_vc_ns, s_sub_endcb_ns, s_sub_qsub_ns, s_sub_qsub_p_ns, s_pres_khr_ns, s_sub_retire_ns;

void vk_note_present_khr_ns(uint64_t ns) {
    atomic_fetch_add_explicit(&s_pres_khr_ns, ns, memory_order_relaxed);
}

uint64_t vk_completed_seq_cached(void) {
    return atomic_load_explicit(&done_seq_cache, memory_order_acquire);
}

uint64_t vk_poll_seq_upto(uint64_t max_seq) {
    if (!g_vk.timeline) return 0;
    uint64_t cached = atomic_load_explicit(&done_seq_cache, memory_order_acquire);
    if (!max_seq || cached >= max_seq) return cached;
    uint64_t st0 = plat_now_ns();
    uint64_t v = cached;
    if (g_vk.dev) {
        pthread_mutex_lock(&fence_lock);
        while (fence_done_seq < max_seq) {
            int best = -1;
            uint64_t min_seq = UINT64_MAX;
            for (int i = 0; i < SUBS; i++) {
                if (subs[i].fence_state == FENCE_SUBMITTED &&
                    subs[i].fence_seq <= max_seq &&
                    subs[i].fence_seq < min_seq) {
                    min_seq = subs[i].fence_seq;
                    best = i;
                }
            }
            if (best < 0) break;
            VkResult fr = vkGetFenceStatus(g_vk.dev, subs[best].done_fence);
            if (fr == VK_SUCCESS) {
                subs[best].fence_state = FENCE_SIGNALED;
                if (min_seq > fence_done_seq) fence_done_seq = min_seq;
            } else {
                break;
            }
        }
        v = fence_done_seq;
        pthread_mutex_unlock(&fence_lock);
    }
    v = done_seq_advance(v);
    uint64_t dt = plat_now_ns() - st0;
#ifdef __ANDROID__
    {
        extern bool vk_async_is_render_thread(void);
        if (vk_async_is_render_thread()) atomic_fetch_add_explicit(&s_sem_val_r_ns, dt, memory_order_relaxed);
        else atomic_fetch_add_explicit(&s_sem_val_ns, dt, memory_order_relaxed);
    }
#else
    atomic_fetch_add_explicit(&s_sem_val_ns, dt, memory_order_relaxed);
#endif
    atomic_fetch_add_explicit(&s_sem_val_calls, 1, memory_order_relaxed);
    return v;
}

// Poll per-submission VkFence completion safely (capped below in-flight submissions on async Android).
uint64_t vk_completed_seq(void) {
    if (!g_vk.timeline) return 0;
#ifdef __ANDROID__
    extern bool vk_async_on(void);
    if (vk_async_on()) {
        uint64_t sub_cur = vk_submitted_seq();
        uint64_t cap = sub_cur > 2 ? sub_cur - 2 : 0;
        return vk_poll_seq_upto(cap);
    }
#endif
    return vk_poll_seq_upto(vk_submitted_seq());
}

void vk_take_submit_breakdown(uint64_t out[8]) {
    out[0] = atomic_exchange_explicit(&s_sub_endp_ns, 0, memory_order_relaxed);
    out[1] = atomic_exchange_explicit(&s_sub_slot_ns, 0, memory_order_relaxed);
    out[2] = atomic_exchange_explicit(&s_sub_vc_ns, 0, memory_order_relaxed);
    out[3] = atomic_exchange_explicit(&s_sub_endcb_ns, 0, memory_order_relaxed);
    out[4] = atomic_exchange_explicit(&s_sub_qsub_ns, 0, memory_order_relaxed);
    out[5] = atomic_exchange_explicit(&s_sub_retire_ns, 0, memory_order_relaxed);
    out[6] = atomic_exchange_explicit(&s_sem_val_ns, 0, memory_order_relaxed);
    out[7] = atomic_exchange_explicit(&s_sem_val_calls, 0, memory_order_relaxed);
}

void vk_take_submit_breakdown_v10(uint64_t out[11]) {
    vk_take_submit_breakdown(out);
    out[8] = atomic_exchange_explicit(&s_sub_qsub_p_ns, 0, memory_order_relaxed);
    out[9] = atomic_exchange_explicit(&s_pres_khr_ns, 0, memory_order_relaxed);
    out[10] = atomic_exchange_explicit(&s_sem_val_r_ns, 0, memory_order_relaxed);
}

// (LARECOMP_VK_PROF) waits on the GPU by cause: the caller names it in wait_why just before waiting
static __thread const char *wait_why;
static struct { const char *why; uint64_t ns, n; } wait_tab[12];
static pthread_mutex_t wait_tab_lock = PTHREAD_MUTEX_INITIALIZER;
static void wait_account(uint64_t ns) {
    const char *why = wait_why ? wait_why : "other";
    wait_why = NULL;
    pthread_mutex_lock(&wait_tab_lock);
    for (int i = 0; i < 12; i++)
        if (!wait_tab[i].why || wait_tab[i].why == why) { wait_tab[i].why = why; wait_tab[i].ns += ns; wait_tab[i].n++; break; }
    pthread_mutex_unlock(&wait_tab_lock);
}

static void cq_resolve_done(uint64_t done);
static void wb_apply(uint64_t done);

#ifdef __ANDROID__
static bool gcopy_mode;   // (no heap import: global memory copied by the CPU, gcopy_prepare)
#ifdef __ANDROID__
static bool gwin_mode;    // (heap placed, larger than a storage buffer reaches: draws get a window of it, gwin_prepare)
#endif
static VkSpan gc_span;    // this draw's / dispatch's copy, gc_size bytes (0: none)
static uint64_t gc_size;
static void gcopy_retire(uint64_t done);
static void ga_flush_dirty(void);
static void ga_invalidate(const void *p, uint64_t len);
#endif

void vk_wait_seq(uint64_t seq) {
    if (!seq) { wait_why = NULL; return; }
    // Fast userspace check: if seq is already known completed, avoid kernel vkWaitSemaphores ioctl & lock contention
    uint64_t cached = atomic_load_explicit(&done_seq_cache, memory_order_acquire);
    if (seq <= cached) {
        wait_why = NULL;
        if (seq > atomic_load_explicit(&cq_resolved_seq, memory_order_acquire)) {
            cq_resolve_done(cached);
#ifdef __ANDROID__
            gcopy_retire(cached);
#endif
        } else if (atomic_load_explicit(&wb_busy_count, memory_order_acquire) > 0) {
            wb_apply(cached);
        }
        return;
    }
    uint64_t cur = vk_poll_seq_upto(seq);
    if (seq <= cur) {
        wait_why = NULL;
        cq_resolve_done(cur);
#ifdef __ANDROID__
        gcopy_retire(cur);
#endif
        return;
    }
    VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &g_vk.timeline,
                              .pValues = &seq};
    const char *why_tag = wait_why ? wait_why : "gpu_timeline";
    uint64_t t0 = plat_now_ns();
    VkResult r = vkWaitSemaphores(g_vk.dev, &wi, 10ull * 1000000000ull);
    uint64_t dt = plat_now_ns() - t0;
    stat_wait_ns += dt;
    cum_wait += dt;
    wait_account(dt);
    if (dt >= 5000000ull)
        stall_record_wait_event(renderer_present_count(), t0, t0 + dt, "vk-gpu", why_tag, 0, "gpu_timeline", NULL);
#ifdef __ANDROID__
    if (vk_timing_trace_on()) vk_timing_trace_wait(VK_TIMING_TIMELINE, dt);
#endif
    if (r == VK_TIMEOUT) LOG("[vk] GPU did not finish submission %llu within 10 s (device lost?)\n", (unsigned long long)seq);
    else if (r == VK_SUCCESS) {
        done_seq_advance(seq);
        cq_resolve_done(seq);  // (the game reads its timing counters after waiting)
#ifdef __ANDROID__
        gcopy_retire(seq);
#endif
    } else {
        extern void vk_devlost_dump(void);
        vk_devlost_dump();
        vk_device_fault_report();
        FATAL("vkWaitSemaphores: %d (device lost)\n", r);
    }
}

uint64_t vk_pending_seq(void) { return submit_seq + 1; }
// The submission holding the last draw or dispatch that stores to global memory - the game's own memory on the GPU
// (vk_heap_place): what the CPU may read after a fence (nvnSyncWait's sync lag waits for it). Render thread writes.
static _Atomic uint64_t g_gmem_store_seq;
uint64_t vk_last_gmem_store_seq(void) { return atomic_load(&g_gmem_store_seq); }
static void note_gmem_store(int stage);  // (below: it reads the bound storage buffers)

// ---- the game's GPU timing counters (nvnCommandBufferReportCounter, two per frame)
// The game times its GPU work with these and drops to 30 fps when frames look slow. They used to get the host clock
// at translation time, so our command translation counted as GPU time: busy scenes (outdoors, ~400 draws) looked slow
// and the game locked itself at 30 even on fast GPUs, at any resolution. Now each counter also records a GPU
// timestamp at its place in the command stream; once that submission is done (the game waits on its fence before
// reading - on the Switch the GPU writes them too) the GPU time replaces the provisional host value, in the host
// clock's terms (offset calibrated at each resolve: a timestamp can't be later than the moment its submission is seen
// done). LARECOMP_VK_COUNTER=cpu: host clock only; =frozen: one value per presented frame (test); =legacy: the host
// clock in ns instead of GPU ticks, as before (test: reproduces the locked 30).
#define CQ_MAX 64
#ifdef __ANDROID__
// (Android) The game's pair of counters spans several of our submissions, and the GPU idles between them while the
// CPU translates the next: that idle counted as GPU time (copy mode outdoors: ~15 ms a pair, the game's 30 fps
// mode). So each submission's start and end are timestamped too (queries CQ_MAX, CQ_MAX + 1), and a pair's end
// counter gets its start's value plus the GPU's busy time in between - the time the Switch's GPU would show. Our
// own slowness is the pacer's business (vk_pace_frame: busy time per presented frame). LARECOMP_COUNTER_IDLE=1: as
// before.
#define CQ_QUERIES (CQ_MAX + 2)
static _Atomic uint64_t gpu_busy_total;  // (GPU ns working, all submissions so far: ADPF's GPU time per frame)
static double g_pace_gpu_ms;  // (the last presented frame's GPU busy time: LARECOMP_LOG_PACE)
#else
#define CQ_QUERIES CQ_MAX
#endif
typedef struct {
    VkQueryPool pool; uint32_t n; uint64_t seq; uint64_t *out[CQ_MAX]; bool ts;
#ifdef __ANDROID__
    uint64_t frame[CQ_MAX], host_ns[CQ_MAX];  // opt-in diagnostics: identity at command execution, not query resolution
    bool presentation;
#endif
} CounterQ;
static CounterQ cq[SUBS];
static pthread_mutex_t cq_lock = PTHREAD_MUTEX_INITIALIZER;
static int64_t cq_offset;  // host ns - GPU ns (the smallest seen)
// Counter timestamps are in the Switch GPU's ticks (614.4 MHz): the game converts the difference to ns itself
// (x 625 / 384). Writing ns made every GPU time look 1.63x as long.
static uint64_t ns_to_gpu_ticks(uint64_t ns) { return (uint64_t)((unsigned __int128)ns * 384 / 625); }
static bool cq_calibrated;

#ifdef __ANDROID__
// ---- LARECOMP_FRAME_TIMELINE=<frame>: four frames from that one, every step in time order - the game's lists, fences,
// waits and presents, the render thread's translation and submissions, the GPU's start and end of each submission (its
// clock moved onto the CPU's: cq_offset) - in ms from the first. Where a frame's time goes between the three.
uint64_t renderer_present_count(void);
typedef struct { int64_t t; const char *what; uint64_t a, b; } TlEv;
static TlEv tl_ev[8192];
static int tl_n;
static long tl_from = -2;
static pthread_mutex_t tl_lock = PTHREAD_MUTEX_INITIALIZER;
static int tl_cmp(const void *x, const void *y) {
    const TlEv *p = x, *q = y;
    return p->t < q->t ? -1 : p->t > q->t;
}
static void tl_add(int64_t t, const char *what, uint64_t a, uint64_t b) {
    if (tl_from == -2) tl_from = getenv("LARECOMP_FRAME_TIMELINE") ? atol(getenv("LARECOMP_FRAME_TIMELINE")) : -1;
    if (tl_from < 0) return;
    uint64_t f = renderer_present_count();
    if ((long)f < tl_from) return;
    pthread_mutex_lock(&tl_lock);
    if ((long)f >= tl_from + 6 && tl_n) {  // (two frames' margin for the GPU's late timestamps)
        qsort(tl_ev, tl_n, sizeof *tl_ev, tl_cmp);
        LOG("[timeline] frames %ld-%ld, %d events (ms from the first)\n", tl_from, tl_from + 3, tl_n);
        for (int i = 0; i < tl_n; i++)
            LOG("[timeline] %8.3f %s %llu %llu\n", (tl_ev[i].t - tl_ev[0].t) / 1e6, tl_ev[i].what,
                (unsigned long long)tl_ev[i].a, (unsigned long long)tl_ev[i].b);
        tl_n = 0;
        tl_from = -1;
    } else if ((long)f < tl_from + 4 && tl_n < 8192) {
        tl_ev[tl_n++] = (TlEv){t, what, a, b};
    }
    pthread_mutex_unlock(&tl_lock);
}
void vk_tl(const char *what, uint64_t a, uint64_t b) { tl_add((int64_t)plat_now_ns(), what, a, b); }
#endif
static int counter_mode = -1;  // 0 cpu, 1 frozen, 2 gpu
static uint64_t stat_counters_gpu;

static int vk_counter_mode(void) {
    if (counter_mode < 0) {
        const char *e = getenv("LARECOMP_VK_COUNTER");
        counter_mode = e && !strcmp(e, "cpu") ? 0 : e && !strcmp(e, "frozen") ? 1 : e && !strcmp(e, "legacy") ? 3 : 2;
        if (counter_mode == 2 && !g_vk.props.limits.timestampComputeAndGraphics) counter_mode = 0;
    }
    return counter_mode;
}

// ---- frame pacing: the game's own 30 fps mode when we can't hold 60
// The game advances its world one fixed step per frame in its 60 fps mode, and two steps per frame in its 30 fps mode
// (measured: Link walks twice as far per frame there) - so a 60-mode frame that takes 20 ms plays in slow motion, while
// the 30 mode plays at full speed. The game picks its mode from these counters (GPU time per frame), as on the Switch;
// but our frames can be slow for reasons its GPU time doesn't show (command translation, a slower CPU). So each
// presented frame's busy time is measured (present to present, minus the time the presenting thread was blocked in
// kernel waits and sleeps: idle - the game waits for vsync through its own threads); when
// frames don't fit 60 (12 of the last 60 over 16.2 ms), the counters report a frame of at least PACE_SLOW_NS: the game
// takes its 30 fps mode, at full speed. Back to the real times after 2 s with headroom (busy under 13 ms on average,
// at most 2 of the last 60 frames over). The game itself also tries 60 again now and then.
// LARECOMP_PACE=0: off.
#define PACE_SLOW_NS 20000000ull
extern __thread uint64_t g_blocked_ns;  // kernel.c: this thread's time blocked in waits / sleeps
// Written by the game's presenting thread, read while resolving GPU counters on the render thread.
static _Atomic bool pace_slow;
static uint64_t stat_pace_over;
static _Atomic int pace_on = -1;

// The last presented frame's GPU busy time in ms, -1 unknown (Video > Internal resolution > Dynamic: output_scale.c)
double vk_frame_gpu_ms(void) {
#ifdef __ANDROID__
    return g_pace_gpu_ms > 0 ? g_pace_gpu_ms : -1;
#else
    return -1;
#endif
}

void vk_pace_frame(void) {
    if (atomic_load_explicit(&wb_busy_count, memory_order_acquire) > 0) {
        uint64_t v = vk_completed_seq();
        if (v) wb_apply(v);
    }
    if (pace_on < 0) { const char *e = getenv("LARECOMP_PACE"); pace_on = !e || atoi(e) != 0; }
    static uint64_t last, last_wait;
    static uint8_t over[60];
    static int idx, nover, calm;
    static double avg;  // busy ms, moving average (~20 frames)
#ifdef __ANDROID__
    static uint64_t slow_since, probe_at, probe_wait = 10000000000ull;
    static int last_mode = -1, last_resolution = -1;
    // A failed trial describes the old workload. Reconsider Auto immediately when the user changes resolution
    // or returns from a fixed FPS mode; otherwise its old exponential backoff can keep the new workload at 30
    // for up to 80 seconds. Keep ordinary hitches from restarting trials (and causing repeated oscillation).
    bool changed = last_mode != g_settings.fps_mode || last_resolution != g_settings.res_mode;
    last_mode = g_settings.fps_mode;
    last_resolution = g_settings.res_mode;
    if (changed) {
        memset(over, 0, sizeof over);
        idx = nover = calm = 0;
        avg = 0;
        slow_since = probe_at = 0;
        probe_wait = 10000000000ull;
        pace_slow = pace_on && (g_settings.fps_mode == 1 || g_settings.fps_mode == 3);
        last = 0;  // discard the transition frame's timing, including menu time and resource reallocation
        LOG("[pace] settings changed: fresh %s pacing history\n", g_settings.fps_mode ? "fixed" : "auto");
    }
#endif
    uint64_t now = plat_now_ns(), w = g_blocked_ns;
    uint64_t p = now - last, wt = w - last_wait;
    bool first = !last;
    last = now, last_wait = w;
#ifdef __ANDROID__
    if (!first) {
        uint64_t gb_ns = p > wt ? p - wt : 0;
        stall_note_guest_window(gb_ns);
    }
#endif
    if (first || p > 1000000000ull) return;  // (Keep reporting ADPF for frames up to 1000 ms so <15 FPS never starves governor)
    double busy = (p > wt ? p - wt : 0) / 1e6;
#ifdef __ANDROID__
    // LARECOMP_VK_ASYNC: the frame is two threads' work - the game's (busy) and the render thread's (its last frame)
    extern bool vk_async_on(void);
    extern uint64_t vk_async_frame_work_ns(void);
    double render_busy = vk_async_on() ? vk_async_frame_work_ns() / 1e6 : 0;
    double game_busy = busy;
    uint64_t game_busy_ns = (uint64_t)(game_busy * 1e6);
    atomic_fetch_add(&s_game_busy_ns_acc, game_busy_ns);
    atomic_fetch_add(&s_game_busy_frames, 1);
    uint64_t prev_max = atomic_load(&s_game_busy_max_ns);
    while (game_busy_ns > prev_max && !atomic_compare_exchange_weak(&s_game_busy_max_ns, &prev_max, game_busy_ns)) {}
    {
        extern int g_exec_mode;
        extern uint64_t g_bench_native_ns, g_bench_recomp_ns;
        __atomic_fetch_add(g_exec_mode == EXEC_NATIVE ? &g_bench_native_ns : &g_bench_recomp_ns,
                           game_busy_ns, __ATOMIC_RELAXED);
    }
    if (render_busy > busy) busy = render_busy;
#endif
#ifdef __ANDROID__
    // (ADPF: clocks for 60 fps even in the 30 fps mode - with that mode's 33 ms as the target, a 21 ms frame looked
    // comfortable, the clocks stayed low and so did the mode)
    static int follow = -1;  // LARECOMP_ADPF_FOLLOW=1: the old target (the mode's own)
    if (follow < 0) follow = getenv("LARECOMP_ADPF_FOLLOW") != NULL;
    {   // LARECOMP_ADPF_GPU=1 (a test): the GPU's time too (API 35+), so its governor would raise its clock for 60 fps
        // as well. Accepted on the Snapdragon 8 Elite (2026-10-16) but nothing measurable changed: off by default.
        static int no_gpu = -1;
        if (no_gpu < 0) no_gpu = getenv("LARECOMP_ADPF_GPU") == NULL;
        static uint64_t last_busy;
        uint64_t total = gpu_busy_total, gpu = total - last_busy;
        last_busy = total;
        g_pace_gpu_ms = gpu / 1e6;
        extern uint64_t vk_async_frame_cpu_ns(void);
        double hint_busy = game_busy;
        double render_cpu = vk_async_on() ? vk_async_frame_cpu_ns() / 1e6 : 0;
        if (render_cpu > hint_busy) hint_busy = render_cpu;
        if (render_busy > hint_busy) hint_busy = render_busy;
        if (hint_busy < 1.0 && p > 16000000ull) hint_busy = p / 1e6;
        bool fixed30 = g_settings.fps_mode == 1 && AB("adpf30") != 1;
        uint64_t budget = g_settings.fps_mode == 3 ? 37500000ull  // (Frame rate 20: 20 fps's, three quarters)
                          : (hint_busy > 22.0) ? 16666667ull      // (Under heavy load >22ms, request 60fps target to boost CPU to max MHz)
                          : (follow && pace_slow) || fixed30 ? 25000000ull : 16666667ull;
        static double budget30 = -1;  // (LARECOMP_ADPF30_MS=<ms>, a test: the 30 fps budget instead of 25 ms)
        if (budget30 < 0) budget30 = getenv("LARECOMP_ADPF30_MS") ? atof(getenv("LARECOMP_ADPF30_MS")) : 0;
        if (budget30 > 0 && budget == 25000000ull) budget = (uint64_t)(budget30 * 1e6);
        plat_frame_work_gpu((uint64_t)(hint_busy * 1e6), no_gpu ? 0 : gpu, budget, (uint64_t)(game_busy * 1e6));
    }
    if (p > 100000000ull) return;  // (after ADPF is reported: skip pace_slow hysteresis on >100 ms hitches)
#endif
#ifdef __ANDROID__
    // Per world step: the game picks its present interval frame by frame (1: one step, 60 fps; 2: two steps, 30 fps),
    // and a 2-step frame's ~19 ms counted as a 60 fps frame over its budget - the pacer forced the 30 fps mode, which
    // made the game choose more 2-step frames, which kept it forced (2026-10-16, standing still in Mabe Village: left
    // alone the game kept 60 in 96% of its frames, forced 32% were at 30). Only a 1-step frame over 16.2 ms is slow
    // motion; the average is per step. LARECOMP_PACE_PER_FRAME=1: as before.
    extern int g_present_interval;
    static int per_frame = -1;
    if (per_frame < 0) per_frame = getenv("LARECOMP_PACE_PER_FRAME") != NULL;
    int steps = per_frame || g_present_interval < 1 ? 1 : g_present_interval;
    double step_busy = busy / steps;
    avg = avg ? avg + (step_busy - avg) * 0.05 : step_busy;
#else
    avg = avg ? avg + (busy - avg) * 0.05 : busy;
#endif
    static int log = -1;  // LARECOMP_LOG_PACE=1: each frame's period, vsync wait and busy time
    if (log < 0) log = getenv("LARECOMP_LOG_PACE") != NULL;
    if (log) {  // (with LARECOMP_VK_PROF also the frame's command translation and, of it, texture checks / uploads)
        static uint64_t le, lu;
#ifdef __ANDROID__
        extern int g_present_interval;
        extern int vk_ab(const char *what);
        LOG("[pace] period %.2f blocked %.2f busy %.2f ms exec %.2f tex %.2f interval %d slow %d game %.2f render %.2f gpu %.2f ab %d\n",
            p / 1e6, wt / 1e6, busy, (cum_exec - le) / 1e6, (prof_up_cum - lu) / 1e6, g_present_interval, pace_slow,
            game_busy, render_busy, g_pace_gpu_ms, vk_ab(NULL));
#else
        LOG("[pace] period %.2f blocked %.2f busy %.2f ms exec %.2f tex %.2f\n", p / 1e6, wt / 1e6, busy,
            (cum_exec - le) / 1e6, (prof_up_cum - lu) / 1e6);
#endif
        le = cum_exec, lu = prof_up_cum;
    }
#ifdef __ANDROID__
    // (or one that missed its vsync, whatever held it: with the render thread both halves can fit and the frame still
    // take two vsyncs - slow motion all the same)
    int o = steps == 1 && (busy > 16.2 || p > 20000000ull);
    // Low-volume diagnostics: distinguish real work from a late presentation without per-frame logcat traffic.
    // Deliberately independent of ADPF and of the decision below.
    static int trace = -1;
    if (trace < 0) { const char *e = getenv("LARECOMP_PACE_TRACE"); trace = e && atoi(e) != 0; }
    if (trace) {
        static uint64_t since;
        static int n, one, late_only, work_over, slow_n;
        static double game_sum, render_sum, period_sum, blocked_sum, busy_max;
        if (!since) since = now;
        n++; one += steps == 1; slow_n += pace_slow;
        late_only += steps == 1 && p > 20000000ull && busy <= 16.2;
        work_over += steps == 1 && busy > 16.2;
        game_sum += game_busy; render_sum += render_busy;
        period_sum += p / 1e6; blocked_sum += wt / 1e6;
        if (busy > busy_max) busy_max = busy;
        if (now - since >= 2000000000ull) {
            LOG("[pace-trace] n %d one %d late-only %d work-over %d forced30 %d period %.2f blocked %.2f game %.2f render %.2f max %.2f avg-step %.2f over %d retry %.0f\n",
                n, one, late_only, work_over, slow_n, period_sum / n, blocked_sum / n, game_sum / n,
                render_sum / n, busy_max, avg, nover, probe_wait / 1e9);
            since = now;
            n = one = late_only = work_over = slow_n = 0;
            game_sum = render_sum = period_sum = blocked_sum = busy_max = 0;
        }
    }
#else
    int o = busy > 16.2;
#endif
    stat_pace_over += o;
    nover += o - over[idx];
    over[idx] = (uint8_t)o;
    idx = (idx + 1) % 60;
    if (!pace_on) return;  // (measured and counted all the same: LARECOMP_LOG_PACE, the stats)
#ifdef __ANDROID__
    if (g_settings.fps_mode) {  // (Video: Frame rate 20 / 30 / 40-45 / 60) fixed: no measuring, no trials
        extern int vk_between_fps(void);
        bool slow = g_settings.fps_mode == 1 || g_settings.fps_mode == 3;
        if (slow != pace_slow)
            LOG("[pace] frame rate set to %d fps\n", g_settings.fps_mode == 3 ? 20 : slow ? 30 : g_settings.fps_mode == 4 ? vk_between_fps() : 60);
        pace_slow = slow;
        return;
    }
#endif
#ifdef __ANDROID__
    // Trials: a 30 fps frame carries more of the game's CPU work than a 60 fps one, so the headroom test below rarely
    // passes there - one hitch (a pipeline compile) kept the overworld at 30 for good. Every probe_wait seconds at
    // 30 the game's own choice comes back for a trial; frames that don't fit within 3 s bring the 30 back (each
    // failed trial doubles the wait, up to 80 s; a trial that holds resets it).
    if (pace_slow && !slow_since) slow_since = now;
    if (probe_at && now - probe_at < 1000000000ull) nover = 0, memset(over, 0, sizeof over);  // (the game switching)
    if (probe_at && !pace_slow && now - probe_at >= 3000000000ull) probe_at = 0, probe_wait = 10000000000ull;
#endif
    if (!pace_slow && nover >= 12) {
        pace_slow = true, calm = 0;
        LOG("[pace] frames don't fit 60 fps (%d of the last 60 over 16.2 ms busy): the game's 30 fps mode\n", nover);
#ifdef __ANDROID__
        if (probe_at && now - probe_at < 3000000000ull && probe_wait < 80000000000ull) probe_wait *= 2;
        probe_at = 0;
        slow_since = now;
#endif
    } else if (pace_slow) {
        // headroom: busy well under a 60 fps frame on average, hardly a frame over (single spikes are normal play)
        calm = avg < 13.0 && nover <= 2 ? calm + 1 : 0;
#ifdef __ANDROID__
        // (headroom at 30 doesn't mean 60 fits: in the overworld this went back and forth every few seconds, slow
        // motion each time - it is a trial too, so a quick failure doubles the wait, and it waits a quarter of it)
        if (calm >= 120 && now - slow_since >= probe_wait / 4) {
            pace_slow = false, nover = 0;
            memset(over, 0, sizeof over);
            probe_at = now;
            LOG("[pace] 120 frames with headroom: back to the game's own choice\n");
        }
#else
        if (calm >= 120) {
            pace_slow = false, nover = 0;
            memset(over, 0, sizeof over);
            LOG("[pace] 2 s with headroom: back to the game's own choice\n");
        }
#endif
#ifdef __ANDROID__
        else if (now - slow_since >= probe_wait) {
            pace_slow = false, nover = 0;
            memset(over, 0, sizeof over);
            probe_at = now;
            LOG("[pace] trial: the game's own choice for a while (after %.0f s at 30 fps)\n", probe_wait / 1e9);
        }
        if (!pace_slow) slow_since = 0;
#endif
    }
}

// a pair's end counter (the 16 bytes after its start) is at least PACE_SLOW_NS after it while pace_slow
#ifdef __ANDROID__
// LARECOMP_FAST_COUNTERS=1 (a test): at most PACE_FAST_NS after it otherwise, so the game always tries its 60 fps
// mode and the pacer alone brings the 30 back. In the overworld its 60 fps frames averaged 10.5 ms busy, but 4.5%
// went over 16 ms in bursts: slow motion (the game steps its world once per frame), which the game's own threshold
// (it keeps 30 there at ~13-14 ms of GPU a frame) avoids. So by default the game chooses from the real times.
#define PACE_FAST_NS 8000000ull
#endif
static uint64_t pace_end_counter(const uint64_t *start_entry, const uint64_t *entry, uint64_t value) {
    if (!start_entry || (const uint8_t *)entry - (const uint8_t *)start_entry != 16) return value;
#ifdef __ANDROID__
    static int fast = -1;
    if (fast < 0) fast = getenv("LARECOMP_FAST_COUNTERS") ? atoi(getenv("LARECOMP_FAST_COUNTERS")) : 0;
    // (Frame rate 45 as 60: the game in its 60 fps way)
    if ((!pace_slow && pace_on > 0 && (fast || g_settings.fps_mode == 2 || g_settings.fps_mode == 4)) || fast == 2) {  // (2: with LARECOMP_PACE=0 too, a test)
        uint64_t max = start_entry[1] + ns_to_gpu_ticks(PACE_FAST_NS);
        return value > max ? max : value;
    }
#endif
    if (!pace_slow) return value;
    uint64_t min = start_entry[1] + ns_to_gpu_ticks(PACE_SLOW_NS);
    return value < min ? min : value;
}

static void cq_resolve(int i) {  // (cq_lock held) submission slot i is done: its counters get their GPU times
    CounterQ *q = &cq[i];
#ifdef __ANDROID__
    static int keep_idle = -1;
    if (keep_idle < 0) keep_idle = getenv("LARECOMP_COUNTER_IDLE") != NULL;
    static int64_t last_end = -1, idle;  // (GPU ns: the previous submission's end; the idle between submissions so far)
    if (q->ts) {
        q->ts = false;
        uint64_t se[2];
        VkResult result = vkGetQueryPoolResults(g_vk.dev, q->pool, CQ_MAX, 2, sizeof se, se, 8, VK_QUERY_RESULT_64_BIT);
        if (result == VK_SUCCESS) {
            double per = g_vk.props.limits.timestampPeriod;
            int64_t s0 = (int64_t)((double)se[0] * per), s1 = (int64_t)((double)se[1] * per);
            if (last_end >= 0 && s0 > last_end) idle += s0 - last_end;
            if (cq_calibrated) {
                tl_add(s0 + cq_offset, "gpu: start of submission", q->seq, q->presentation);
                tl_add(s1 + cq_offset, "gpu: end of submission", q->seq, q->presentation);
            }
            {   // LARECOMP_LOG_GPU_IDLE=1: the GPU's idle between submissions, every ~2 s - after a frame's present (the
                // frame boundary) and inside a frame (the render thread's next chunk late), per frame and the largest
                static int on = -1;
                static bool prev_present;
                static int64_t gi_after, gi_within, gi_max, gi_t0;
                static int gi_frames, gi_big;
                if (on < 0) on = getenv("LARECOMP_LOG_GPU_IDLE") != NULL;
                if (on && last_end >= 0) {
                    int64_t gap = s0 > last_end ? s0 - last_end : 0;
                    if (prev_present) gi_after += gap, gi_frames++;
                    else gi_within += gap;
                    if (gap > gi_max) gi_max = gap;
                    gi_big += gap > 1000000;
                    if (!gi_t0) gi_t0 = s0;
                    if (s0 - gi_t0 > 2000000000 && gi_frames) {
                        LOG("[gpu-idle] per frame: %.2f ms after the present, %.2f ms within the frame (%d frames, %d gaps "
                            "over 1 ms, largest %.2f ms)\n", gi_after / 1e6 / gi_frames, gi_within / 1e6 / gi_frames, gi_frames,
                            gi_big, gi_max / 1e6);
                        gi_after = gi_within = gi_max = 0, gi_frames = gi_big = 0, gi_t0 = s0;
                    }
                }
                prev_present = q->presentation;
            }
            if (s1 > s0) {
                uint64_t ns = (uint64_t)(s1 - (s0 > last_end ? s0 : last_end > s1 ? s1 : last_end));
                gpu_busy_total += ns;
                vk_timing_trace_submission(ns, q->presentation);
            }
            if (s1 > last_end) last_end = s1;
        } else vk_timing_trace_query_failure(result, 0, q->seq);
    }
#endif
    if (!q->n) return;
    uint64_t t[CQ_MAX];
    VkResult result = vkGetQueryPoolResults(g_vk.dev, q->pool, 0, q->n, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS) {
        double per = g_vk.props.limits.timestampPeriod;
        int64_t cand = (int64_t)plat_now_ns() - (int64_t)((double)t[q->n - 1] * per);
        if (!cq_calibrated || cand < cq_offset) cq_offset = cand, cq_calibrated = true;
        static int log = -1;  // LARECOMP_LOG_COUNTER=1: the host (provisional) and GPU times of each counter
        if (log < 0) log = getenv("LARECOMP_LOG_COUNTER") != NULL;
        for (uint32_t k = 0; k < q->n; k++) {
            uint64_t gpu = ns_to_gpu_ticks((uint64_t)((int64_t)((double)t[k] * per) + cq_offset));
            const uint64_t *start = k ? q->out[k - 1] : NULL;
#ifdef __ANDROID__
            bool idle_matched = false;
            {   // a pair's end (16 bytes after a start seen before): the start's value + the busy time in between
                static struct { uint64_t *out; uint64_t val; int64_t raw, idle; } seen[4];
                static int nseen;
                int64_t raw = (int64_t)((double)t[k] * per);
                for (int j = 0; j < 4 && !keep_idle; j++)
                    if (seen[j].out && seen[j].out + 2 == q->out[k]) {
                        int64_t busy = raw - seen[j].raw - (idle - seen[j].idle);
                        uint64_t v = seen[j].val + ns_to_gpu_ticks((uint64_t)(busy > 0 ? busy : 0));
                        if (v < gpu) gpu = v;
                        start = seen[j].out;
                        idle_matched = true;
                        break;
                    }
                seen[nseen & 3].out = q->out[k];
                seen[nseen & 3].val = gpu;
                seen[nseen & 3].raw = raw;
                seen[nseen & 3].idle = idle;
                nseen++;
            }
#endif
            if (log) LOG("[counter] seq %llu #%u at %llx host %.3f gpu %.3f ms\n", (unsigned long long)q->seq, k,
                         (unsigned long long)(uintptr_t)q->out[k], q->out[k][1] * 625.0 / 384 / 1e6, gpu * 625.0 / 384 / 1e6);
            uint64_t delivered = pace_end_counter(start, q->out[k], gpu);
#ifdef __ANDROID__
            if (vk_timing_trace_on()) {
                VkTimingCounter sample = {.address = (uint64_t)(uintptr_t)q->out[k], .frame = q->frame[k],
                    .seq = q->seq, .host_ns = q->host_ns[k], .raw_ns = (int64_t)((double)t[k] * per), .idle_ns = idle,
                    .gpu_ticks = gpu, .delivered_ticks = delivered, .idle_matched = idle_matched};
                vk_timing_trace_counter(&sample);
            }
#endif
            q->out[k][1] = delivered;
        }
        stat_counters_gpu += q->n;
    }
#ifdef __ANDROID__
    else vk_timing_trace_query_failure(result, q->n, q->seq);
#endif
    q->n = 0;
}

static void cq_resolve_done(uint64_t done) {  // every slot whose submission is done
    wb_apply(done);
    pthread_mutex_lock(&cq_lock);
#ifdef __ANDROID__
    for (;;) {  // oldest first
        int best = -1;
        for (int i = 0; i < SUBS; i++)
            if ((cq[i].n || cq[i].ts) && cq[i].seq <= done && (best < 0 || cq[i].seq < cq[best].seq)) best = i;
        if (best < 0) break;
        cq_resolve(best);
        cq[best].ts = false;
    }
#else
    for (int i = 0; i < SUBS; i++) if (cq[i].n && cq[i].seq <= done) cq_resolve(i);
#endif
    pthread_mutex_unlock(&cq_lock);
    cq_resolved_advance(done);
}

static void sub_reclaim_fence(Sub *s) {
    if (!s->done_fence) return;
    bool need_wait = false;
    pthread_mutex_lock(&fence_lock);
    if (s->fence_state == FENCE_SUBMITTED) need_wait = true;
    if (s->fence_seq > fence_done_seq) fence_done_seq = s->fence_seq;
    s->fence_state = FENCE_IDLE;
    pthread_mutex_unlock(&fence_lock);
    if (need_wait) vkWaitForFences(g_vk.dev, 1, &s->done_fence, VK_TRUE, 10ull * 1000000000ull);
    VK_CHECK(vkResetFences(g_vk.dev, 1, &s->done_fence));
}

static Sub *sub(void) {
    Sub *s = &subs[cur_sub];
    if (s->seq != submit_seq + 1) {  // slot reused: its previous submission must be done
        wait_why = "ring slot";
        vk_wait_seq(s->seq);
        cq_resolve_done(s->seq);
        sub_reclaim_fence(s);
        if (s->ts) {  // (profiling) GPU time of that submission
            uint64_t t[2];
            if (vkGetQueryPoolResults(g_vk.dev, prof_qp, (uint32_t)cur_sub * 2, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && t[1] > t[0])
                prof_gpu += (uint64_t)((double)(t[1] - t[0]) * g_vk.props.limits.timestampPeriod);
            s->ts = false;
        }
        for (int i = 0; i < s->npools; i++) vkResetDescriptorPool(g_vk.dev, s->pools[i], 0);
        if (s->cpool) vkResetCommandPool(g_vk.dev, s->cpool, 0);
        s->cur_pool = 0;
        s->seq = submit_seq + 1;
        s->main_begun = s->upload_begun = false;
    }
    return s;
}

// A submission slot's command buffers come from its own pool, reset whole (keeping its memory) when the slot is reused
// (sub). Begun again instead, each buffer reset itself implicitly: Qualcomm's driver then gave its memory back and
// allocated it again while recording (vkBeginCommandBuffer ~6% of the render thread, plus malloc / munmap).
static void begin_cb(Sub *s, VkCommandBuffer *cb, bool *begun) {
    if (*begun) return;
    if (!s->cpool) {
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = g_vk.qfam};
        VK_CHECK(vkCreateCommandPool(g_vk.dev, &pi, NULL, &s->cpool));
    }
    if (!*cb) {
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = s->cpool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        VK_CHECK(vkAllocateCommandBuffers(g_vk.dev, &ai, cb));
    }
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(*cb, &bi));
    *begun = true;
    if (cb == &s->main) { s->barrier_clean = true; s->dirty_mask = 0; pending_frag_barrier = false; }
    atomic_store_explicit(&g_batch_pending, true, memory_order_release);
}

static void gp_mark(VkCommandBuffer cb, const char *fmt, ...);
static void upload_begin_barrier(VkCommandBuffer cb) {
#ifdef __ANDROID__
    static int narrow = -1;
    if (narrow < 0) {
        const char *e = getenv("LARECOMP_VK_UPLOAD_BARRIER");
        narrow = e && atoi(e) != 0;  // experimental: no repeatable frame-time benefit established yet
    }
    if (narrow) {
        // This buffer only records copies, clears and initial image-layout transitions. Prior submissions may
        // still read or write the upload destinations: retain ALL_COMMANDS on the source side (including WAR
        // execution ordering), but only the following transfer reads/writes need to wait. Image initialization
        // supplies its own image barrier; the end-of-upload publication barrier remains conservative.
        VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                               .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
        vkCmdPipelineBarrier2(cb, &di);
        return;
    }
#endif
    vk_full_barrier(cb);
}
VkCommandBuffer vk_cmd(void) {
    Sub *s = sub();
    if (!s->main_begun) {
        begin_cb(s, &s->main, &s->main_begun);
        ss_forget();  // (a new command buffer starts with no state)
        if (vk_counter_mode() == 2) {  // this slot's timing counter queries (reset outside any render pass)
            CounterQ *q = &cq[cur_sub];
            if (!q->pool) {
                VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                            .queryCount = CQ_QUERIES};
                if (vkCreateQueryPool(g_vk.dev, &qi, NULL, &q->pool) != VK_SUCCESS) q->pool = VK_NULL_HANDLE;
            }
            pthread_mutex_lock(&cq_lock);
            q->n = 0;  // (resolved when the slot was freed: sub())
            q->seq = s->seq;
            pthread_mutex_unlock(&cq_lock);
            if (q->pool) vkCmdResetQueryPool(s->main, q->pool, 0, CQ_QUERIES);
#ifdef __ANDROID__
            if (q->pool) vkCmdWriteTimestamp2(s->main, VK_PIPELINE_STAGE_2_NONE, q->pool, CQ_MAX);  // (the start)
#endif
        }
        gp_mark(s->main, "(submission start; includes GPU idle before it)");
        if (prof && prof_qp) {
            vkCmdResetQueryPool(s->main, prof_qp, (uint32_t)cur_sub * 2, 2);
            vkCmdWriteTimestamp2(s->main, VK_PIPELINE_STAGE_2_NONE, prof_qp, (uint32_t)cur_sub * 2);
            s->ts = true;
        }
    }
    return s->main;
}

VkCommandBuffer vk_upload_cmd(void) {
    Sub *s = sub();
    if (!s->upload_begun) {
        begin_cb(s, &s->upload, &s->upload_begun);
        // after everything submitted before it: a submission's commands may start while the previous one's still run,
        // and these copies overwrite what those may read (textures being replaced, vertex cache pages)
        upload_begin_barrier(s->upload);
    }
    return s->upload;
}

enum { CB_DIRTY_GFX = 1, CB_DIRTY_OTHER = 2 };
static uint64_t stat_elided_barriers;
static uint64_t stat_narrow_pass_barriers;
static uint64_t stat_barriers_no_order;
static uint64_t stat_barriers_frag_only;
static uint64_t stat_pipes_prewarmed;
static uint64_t stat_warm_sync_hits;
static uint64_t stat_store_none_att;
static uint64_t stat_fast_depth_rewrites;

static void vk_mark_cb_gfx_dirty(VkCommandBuffer cb) {
    Sub *s = &subs[cur_sub];
    if (s->main_begun && cb == s->main) { s->barrier_clean = false; s->dirty_mask |= CB_DIRTY_GFX; }
}

void vk_mark_cb_dirty(VkCommandBuffer cb) {
    Sub *s = &subs[cur_sub];
    if (s->main_begun && cb == s->main) { s->barrier_clean = false; s->dirty_mask |= CB_DIRTY_OTHER; }
}

void vk_full_barrier(VkCommandBuffer cb) {
    Sub *s = &subs[cur_sub];
#ifdef __ANDROID__
    // mhrise-arch tight_barriers (executor.cpp): elide redundant back-to-back full barriers on Adreno when no
    // GPU work intervened (kept off on ARM Mali where driver barrier merging differs).
    if (g_settings.tight_barriers && !vk_driver_is_mali() && s->main_begun && cb == s->main && s->barrier_clean) {
        pending_frag_barrier = false;
        stat_elided_barriers++;
        return;
    }
#endif
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    if (s->main_begun && cb == s->main) { s->barrier_clean = true; s->dirty_mask = 0; pending_frag_barrier = false; }
}

// mhrise-recomp 62907c0: fragment-only NVN barriers wait only for fragment/attachment stages instead of ALL_COMMANDS.
static void vk_frag_barrier(VkCommandBuffer cb) {
    Sub *s = &subs[cur_sub];
    if (s->main_begun && cb == s->main) {
        if (s->barrier_clean || s->dirty_mask == 0) {
            pending_frag_barrier = false;
            stat_elided_barriers++;
            return;
        }
        if (s->dirty_mask & CB_DIRTY_OTHER) {
            vk_full_barrier(cb);
            return;
        }
    }
    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    };
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    if (s->main_begun && cb == s->main) {
        s->barrier_clean = true;
        s->dirty_mask = 0;
        pending_frag_barrier = false;
    }
    stat_barriers_frag_only++;
}

// mhrise-arch v3: targeted pass-to-pass graphics barrier on Adreno/Turnip. Between consecutive render passes
// with no intervening compute or transfer writes, narrow stages/accesses to attachment+shader stages instead of
// ALL_COMMANDS -> ALL_COMMANDS, preventing ~120x per-frame CP_WAIT_FOR_IDLE + full CCU flushes.
static void vk_pass_barrier(VkCommandBuffer cb) {
#ifdef __ANDROID__
    Sub *s = &subs[cur_sub];
    if (g_settings.tight_barriers && !vk_driver_is_mali() && s->main_begun && cb == s->main) {
        if (s->barrier_clean || s->dirty_mask == 0) {
            pending_frag_barrier = false;
            stat_elided_barriers++;
            return;
        }
        if (s->dirty_mask == CB_DIRTY_GFX) {
            VkMemoryBarrier2 mb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            };
            VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
            vkCmdPipelineBarrier2(cb, &di);
            s->barrier_clean = true;
            s->dirty_mask = 0;
            pending_frag_barrier = false;
            stat_narrow_pass_barriers++;
            return;
        }
    }
#endif
    vk_full_barrier(cb);
}

static void ring_retire(void);
void vc_flush(void);

// ---- LARECOMP_GPUPROF_AT=<frame>: GPU time per pass / dispatch / copy of that frame, logged as "[gpuprof]".
// A timestamp (ALL_COMMANDS: after everything before it) at each mark; a row = the work since the previous mark.
bool g_gpuprof_frame;
static VkQueryPool gp_qp;
static int gp_n;
#ifdef __ANDROID__
#define GP_MAX 8192  // (LARECOMP_GPUPROF_DRAWS=1: a mark after every draw too - its shaders, size and GPU time; ~2,700 a 1.8.2 frame)
#else
#define GP_MAX 512
#endif
static char gp_label[GP_MAX][112];
static uint32_t gp_draws[GP_MAX];
// LARECOMP_VK_DEVLOST_TRACE=1: the last 64 GPU operations, dumped on device loss (with LARECOMP_SYNC_SUBMIT=1 the
// dump ends with the command list that faulted).
static char dl_ring[64][128];
static unsigned dl_n;
static int dl_on = -1;
static void dl_note(const char *fmt, ...) {
    if (dl_on < 0) dl_on = getenv("LARECOMP_VK_DEVLOST_TRACE") ? atoi(getenv("LARECOMP_VK_DEVLOST_TRACE")) : 0;
    if (!dl_on) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dl_ring[dl_n++ & 63], sizeof dl_ring[0], fmt, ap);
    va_end(ap);
}
void vk_dl_note_upload(void *img, uint32_t w, uint32_t h, uint32_t lv) { dl_note("  upload %p %ux%u lv%u", img, w, h, lv); }
void vk_devlost_dump(void) {
    if (!dl_on) return;
    LOG("[vk] last GPU operations before the device loss (oldest first):\n");
    for (unsigned i = dl_n > 64 ? dl_n - 64 : 0; i < dl_n; i++) LOG("[vk]   %s\n", dl_ring[i & 63]);
}
static void gp_mark(VkCommandBuffer cb, const char *fmt, ...) {
    if (!g_gpuprof_frame || gp_n >= GP_MAX - 1) return;
    if (!gp_qp) {
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = GP_MAX};
        if (vkCreateQueryPool(g_vk.dev, &qi, NULL, &gp_qp) != VK_SUCCESS) { g_gpuprof_frame = false; return; }
    }
    if (!gp_n) vkCmdResetQueryPool(cb, gp_qp, 0, GP_MAX);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, gp_qp, (uint32_t)gp_n);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(gp_label[gp_n], sizeof gp_label[0], fmt, ap);
    va_end(ap);
    gp_draws[gp_n] = 0;
    gp_n++;
}
void vk_gp_note(VkCommandBuffer cb, const char *what) { gp_mark(cb, "%s", what); }  // (device.c: the present's steps)
void renderer_flush(void);
void vk_gpuprof_report(void) {
    if (!gp_n) return;
    renderer_flush();
    static uint64_t t[GP_MAX];
    if (vkGetQueryPoolResults(g_vk.dev, gp_qp, 0, (uint32_t)gp_n, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        double per = g_vk.props.limits.timestampPeriod / 1e6, total = (t[gp_n - 1] - t[0]) * per;
        FILE *gf = NULL;
#ifdef __ANDROID__
        char gppath[1100];
        extern const char *rt_data_root(void);
        snprintf(gppath, sizeof gppath, "%s/gpuprof_last.txt", rt_data_root());
        gf = fopen(gppath, "w");
        if (gf) fprintf(gf, "[gpuprof] %d marks, %.2f ms first to last (rows: the work after each mark, until the next)\n", gp_n, total);
#endif
        bool quiet = gp_n > 128;
        LOG("[gpuprof] %d marks, %.2f ms first to last (rows: the work after each mark, until the next)\n", gp_n, total);
        for (int i = 0; i + 1 < gp_n; i++) {
            double ms = (t[i + 1] - t[i]) * per;
            if (gf) {
                fprintf(gf, "[gpuprof] %6.3f ms %5.1f%%  %s", ms, 100 * ms / (total > 0 ? total : 1), gp_label[i]);
                if (gp_draws[i]) fprintf(gf, ", %u draws", gp_draws[i]);
                fputc('\n', gf);
            }
            if (!quiet || ms >= 0.25) {
                LOG("[gpuprof] %6.3f ms %5.1f%%  %s%s", ms, 100 * ms / (total > 0 ? total : 1), gp_label[i], gp_draws[i] ? "" : "\n");
                if (gp_draws[i]) LOG(", %u draws\n", gp_draws[i]);
            }
        }
#ifdef __ANDROID__
        if (gf) {
            fprintf(gf, "[gpuprof] (last mark: %s)\n", gp_label[gp_n - 1]);
            fclose(gf);
            LOG("[gpuprof] wrote %d marks to %s\n", gp_n, gppath);
        }
#endif
        LOG("[gpuprof] (last mark: %s)\n", gp_label[gp_n - 1]);
    }
    gp_n = 0;
}

static bool list_had_fence;
static uint32_t batch_lists;
static uint64_t batch_start_draws;
static uint64_t batch_start_upload_bytes;

// Submit the pending work (if any). wait/signal: binary semaphores for presentation (may be null).
void vk_submit_extra(VkSemaphore wait, VkSemaphore signal, VkCommandBuffer extra) {
    (void)extra;
    uint64_t sb0 = plat_now_ns();
    vk_end_pass();
    uint64_t sb1 = plat_now_ns();
    Sub *s = sub();
    uint64_t sb2 = plat_now_ns();
    atomic_fetch_add_explicit(&s_sub_endp_ns, sb1 - sb0, memory_order_relaxed);
    atomic_fetch_add_explicit(&s_sub_slot_ns, sb2 - sb1, memory_order_relaxed);
    if (!s->main_begun && !s->upload_begun && !wait && !signal) return;
    bool had_scene = (batch_lists > 0) || game_pending;
    VkCommandBufferSubmitInfo cbs[2];
    int n = 0;
    vc_flush();
#ifdef __ANDROID__
    ga_flush_dirty();  // (the arena's CPU writes, before the GPU reads them)
#endif
    uint64_t sb3 = plat_now_ns();
    if (s->upload_begun) {
        vk_full_barrier(s->upload);  // uploads complete before anything in the main buffer reads them
        VK_CHECK(vkEndCommandBuffer(s->upload));
        cbs[n++] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->upload};
    }
    vk_cmd();  // (an empty main buffer still carries the semaphores)
#ifdef __ANDROID__
    if (vk_counter_mode() == 2 && cq[cur_sub].pool) {  // the submission's end (cq_resolve: the idle between submissions)
        vkCmdWriteTimestamp2(s->main, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cq[cur_sub].pool, CQ_MAX + 1);
        pthread_mutex_lock(&cq_lock);
        cq[cur_sub].ts = true;
        cq[cur_sub].presentation = (wait != VK_NULL_HANDLE || signal != VK_NULL_HANDLE) && !had_scene;
        pthread_mutex_unlock(&cq_lock);
    }
#endif
    if (s->ts) vkCmdWriteTimestamp2(s->main, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, prof_qp, (uint32_t)cur_sub * 2 + 1);
    VK_CHECK(vkEndCommandBuffer(s->main));
    uint64_t sb4 = plat_now_ns();
    cbs[n++] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->main};
    VkSemaphoreSubmitInfo sig[2] = {{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_vk.timeline,
                                     .value = submit_seq + 1, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
                                    {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = signal,
                                     .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}};
    VkSemaphoreSubmitInfo wt = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = wait,
                                .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = (uint32_t)n, .pCommandBufferInfos = cbs,
                        .signalSemaphoreInfoCount = signal ? 2 : 1, .pSignalSemaphoreInfos = sig,
                        .waitSemaphoreInfoCount = wait ? 1 : 0, .pWaitSemaphoreInfos = &wt};
    {
        PROF_T0();
        dl_note("submit %llu", (unsigned long long)submit_seq + 1);
#ifdef __ANDROID__
        uint64_t trace_start = vk_timing_trace_on() ? SDL_GetTicksNS() : 0;
#endif
        if (!s->done_fence) {
            VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VK_CHECK(vkCreateFence(g_vk.dev, &fci, NULL, &s->done_fence));
        } else if (s->fence_state != FENCE_IDLE) {
            sub_reclaim_fence(s);
        }
        uint64_t sub_t0 = plat_now_ns();
        VkResult sr = vkQueueSubmit2(g_vk.queue, 1, &si, s->done_fence);
        uint64_t sub_dt = plat_now_ns() - sub_t0;
        cum_submit_ns += sub_dt;
#ifdef __ANDROID__
        tl_add((int64_t)plat_now_ns(), wait || signal ? "render: submitted (present)" : "render: submitted", submit_seq + 1, 0);
        if (trace_start) vk_timing_trace_wait(VK_TIMING_SUBMIT, sub_dt);
#endif
        if (sr == VK_ERROR_DEVICE_LOST) vk_devlost_dump();
        VK_CHECK(sr);
        if (prof) prof_submit += sub_dt;
    }
    uint64_t sb5 = plat_now_ns();
    pthread_mutex_lock(&fence_lock);
    s->fence_seq = submit_seq + 1;
    s->fence_state = FENCE_SUBMITTED;
    pthread_mutex_unlock(&fence_lock);
    pthread_mutex_lock(&seq_lock);
    submit_seq++;
#ifdef __ANDROID__
    last_submit_ns = SDL_GetTicksNS();
    if (had_scene) work_seq = submit_seq;  // (cleared when backend_execute is done: flushes inside it come first)
#endif
    s->main_begun = s->upload_begun = false;
    atomic_store_explicit(&g_batch_pending, false, memory_order_release);
    pthread_mutex_unlock(&seq_lock);
    {
        static int log = -1;  // (LARECOMP_LOG_SYNCSEQ, renderer_wait_seq)
        if (log < 0) log = getenv("LARECOMP_LOG_SYNCSEQ") != NULL;
        if (log) LOG("[syncseq] t %.2f submitted seq %llu%s\n", SDL_GetTicksNS() / 1e6, (unsigned long long)submit_seq, signal ? " (present)" : "");
    }
    batch_lists = 0;
    batch_start_draws = stat_draws;
    batch_start_upload_bytes = stat_upload_bytes;
    cur_sub = (cur_sub + 1) % SUBS;
    stat_flushes++;
    cum_submits++;
    ring_retire();
    vk_collect_dead();
    uint64_t sb6 = plat_now_ns();
    atomic_fetch_add_explicit(&s_sub_vc_ns, sb3 - sb2, memory_order_relaxed);
    atomic_fetch_add_explicit(&s_sub_endcb_ns, sb4 - sb3, memory_order_relaxed);
    atomic_fetch_add_explicit((wait || signal) ? &s_sub_qsub_p_ns : &s_sub_qsub_ns, sb5 - sb4, memory_order_relaxed);
    atomic_fetch_add_explicit(&s_sub_retire_ns, sb6 - sb5, memory_order_relaxed);
}

void renderer_submit(void) { vk_submit_extra(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE); }

void renderer_flush(void) {
    renderer_submit();
    if (!wait_why) wait_why = "flush";
    vk_wait_seq(submit_seq);
}

bool vk_has_pending_commands(void) {
    return atomic_load_explicit(&g_batch_pending, memory_order_acquire);
}

bool vk_batch_threshold_reached(void) {
    uint64_t batch_up_bytes = stat_upload_bytes - batch_start_upload_bytes;
    return (stat_draws - batch_start_draws >= 2048) ||
           (batch_lists >= 128) ||
           (batch_up_bytes >= (24ull << 20));
}

void vk_flush_pending_work(void) {
    if (!vk_has_pending_commands()) return;
#ifdef __ANDROID__
    game_pending = true;
#endif
    static int sync_submit = -1;
    if (sync_submit < 0) sync_submit = getenv("LARECOMP_SYNC_SUBMIT") ? 1 : 0;
    if (sync_submit) renderer_flush();
    else renderer_submit();
#ifdef __ANDROID__
    game_pending = false;
#endif
    batch_lists = 0;
    batch_start_draws = stat_draws;
    batch_start_upload_bytes = stat_upload_bytes;
}

void renderer_sync(void) {
    pthread_mutex_lock(&seq_lock);
    uint64_t s = submit_seq;
    pthread_mutex_unlock(&seq_lock);
    wait_why = "QueueFinish / sync all";
    vk_wait_seq(s);
}

uint64_t renderer_fence_seq(void) {
    pthread_mutex_lock(&seq_lock);
    bool pending = atomic_load_explicit(&g_batch_pending, memory_order_acquire);
    uint64_t q = submit_seq + (pending ? 1 : 0);
#ifdef __ANDROID__
    static int fence_present = -1;
    if (fence_present < 0) fence_present = getenv("LARECOMP_FENCE_PRESENT") != NULL;
    if (!pending && !game_pending && work_seq && !fence_present) q = work_seq;
    static int log = -1;
    if (log < 0) log = getenv("LARECOMP_LOG_SYNCSEQ") != NULL;
    if (log) LOG("[syncseq] t %.2f fence -> seq %llu (submitted %llu, work %llu, begun %d/%d, tid %d)\n", SDL_GetTicksNS() / 1e6,
                 (unsigned long long)q, (unsigned long long)submit_seq, (unsigned long long)work_seq, subs[cur_sub].main_begun,
                 subs[cur_sub].upload_begun, (int)pthread_gettid_np(pthread_self()));
#endif
    pthread_mutex_unlock(&seq_lock);
    return q;
}

void renderer_wait_seq(uint64_t seq) {
    if (!seq) return;
    pthread_mutex_lock(&seq_lock);
    uint64_t s = submit_seq;
    pthread_mutex_unlock(&seq_lock);
    wait_why = seq > s ? "SyncWait (fence not submitted yet)" : "SyncWait";
#ifdef __ANDROID__
    vk_timing_trace_fence(seq, s);
#endif
    static int log = -1;  // LARECOMP_LOG_SYNCSEQ=1: which submission each SyncWait waits for (vs the last one) and how long
    if (log < 0) log = getenv("LARECOMP_LOG_SYNCSEQ") != NULL;
    uint64_t t0 = log ? SDL_GetTicksNS() : 0;
    vk_wait_seq(seq > s ? s : seq);  // not submitted yet (other thread): everything submitted so far
    if (log) LOG("[syncseq] t %.2f wait seq %llu (submitted %llu): %.2f ms, frame %llu\n", t0 / 1e6, (unsigned long long)seq,
                 (unsigned long long)s, (SDL_GetTicksNS() - t0) / 1e6, (unsigned long long)vk_frame_counter());
}

VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout layout) {
    Sub *s = sub();
    for (;;) {
        if (s->cur_pool == s->npools) {
            if (s->npools == 16) FATAL("descriptor pools exhausted\n");
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096},
                                            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32768},
                                            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1024},
                                            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 32768}};
            VkDescriptorPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 8192,
                                             .poolSizeCount = 6, .pPoolSizes = sizes};
            VK_CHECK(vkCreateDescriptorPool(g_vk.dev, &ci, NULL, &s->pools[s->npools++]));
        }
        VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                          .descriptorPool = s->pools[s->cur_pool], .descriptorSetCount = 1, .pSetLayouts = &layout};
        VkDescriptorSet set;
        VkResult r = vkAllocateDescriptorSets(g_vk.dev, &ai, &set);
        if (r == VK_SUCCESS) return set;
        s->cur_pool++;
    }
}

// ================================================================== transient memory ring
// Single persistent host-visible ring buffer divided into RING_SLOTS per-frame slices (plus bounded
// overflow buffers for burst frames > RING_SLICE_SIZE). Eliminates mid-frame vmaCreateBuffer/vmaDestroyBuffer
// churn while preserving full multi-frame GPU lifetime safety via vk_ring_begin_frame().
#ifdef __ANDROID__
#define RING_SLICE_SIZE (16ull << 20)
#else
#define RING_SLICE_SIZE (64ull << 20)
#endif
#define RING_SLOTS 3
#define RING_OVF_MAX 16
typedef struct { VkBuffer buf; VmaAllocation mem; uint8_t *ptr; uint64_t size, used; } RingOvf;
static struct {
    VkBuffer buf;
    VmaAllocation mem;
    uint8_t *ptr;
    uint64_t cap;
    uint64_t head[RING_SLOTS];
    uint64_t seq[RING_SLOTS];
    RingOvf ovf[RING_SLOTS][RING_OVF_MAX];
    int novf[RING_SLOTS];
    int slot;
    uint64_t frame;
    bool logged;
} g_ring;
static uint64_t desc_epoch;
static void guest_copy_flush(void);

static void ring_free_slot_ovf(int slot) {
    for (int i = 0; i < g_ring.novf[slot]; i++) {
        if (g_ring.ovf[slot][i].buf)
            vmaDestroyBuffer(g_vk.vma, g_ring.ovf[slot][i].buf, g_ring.ovf[slot][i].mem);
    }
    g_ring.novf[slot] = 0;
}

static void ring_create_buf(uint64_t size, VkBuffer *out_buf, VmaAllocation *out_mem, uint8_t **out_ptr, bool log_mem) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                             .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    if (getenv("LARECOMP_VK_RING_SYSMEM")) ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;  // (test: a GPU without resizable BAR)
    VmaAllocationInfo info;
    VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, out_buf, out_mem, &info));
    *out_ptr = info.pMappedData;
    if (log_mem && !g_ring.logged) {
        g_ring.logged = true;
        VkMemoryPropertyFlags f;
        vmaGetMemoryTypeProperties(g_vk.vma, info.memoryType, &f);
        LOG("[vk] transient ring: %llu MB (%d x %llu MB) memory type %u (%s%s%s)\n",
            (unsigned long long)(size >> 20), RING_SLOTS, (unsigned long long)(RING_SLICE_SIZE >> 20),
            info.memoryType, f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? "device-local " : "system memory ",
            f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? "host-visible " : "", f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? "cached" : "");
    }
}

static void ring_ensure_init(void) {
    if (g_ring.buf) return;
    g_ring.cap = (uint64_t)RING_SLOTS * RING_SLICE_SIZE;
    ring_create_buf(g_ring.cap, &g_ring.buf, &g_ring.mem, &g_ring.ptr, true);
}

void vk_ring_begin_frame(uint64_t frame_index) {
    g_ring.frame = frame_index;
    int next_slot = (int)(frame_index % RING_SLOTS);
    uint64_t sseq = g_ring.seq[next_slot];
    if (sseq) {
        uint64_t done = atomic_load_explicit(&done_seq_cache, memory_order_acquire);
        if (sseq > done) {
            done = vk_completed_seq();
            if (sseq > done) {
                wait_why = "ring slot";
                vk_wait_seq(sseq);
                done = atomic_load_explicit(&done_seq_cache, memory_order_acquire);
            }
        }
#ifdef __ANDROID__
        gcopy_retire(done);
#endif
    }
    ring_free_slot_ovf(next_slot);
    g_ring.head[next_slot] = 0;
    g_ring.seq[next_slot] = 0;
    g_ring.slot = next_slot;
    desc_epoch++;
}

static void vk_transient_trim(bool aggressive) {
    if (!aggressive) {
        bool any_ovf = false;
        for (int i = 0; i < RING_SLOTS; i++) {
            if (i != g_ring.slot && g_ring.novf[i] > 0) { any_ovf = true; break; }
        }
        if (!any_ovf) return;
    }
    uint64_t done = vk_completed_seq();
    for (int i = 0; i < RING_SLOTS; i++) {
        if (i == g_ring.slot) continue;
        if (g_ring.novf[i] > 0 && g_ring.seq[i] <= done) {
            ring_free_slot_ovf(i);
            if (aggressive) { g_ring.head[i] = 0; g_ring.seq[i] = 0; }
        }
    }
}

static void ring_retire(void) { vk_transient_trim(false); }

VkSpan vk_transient(uint64_t size, uint64_t align) {
    if (align < 16) align = 16;
    ring_ensure_init();
    int slot = g_ring.slot;
    uint64_t pending = vk_pending_seq();
    if (size <= RING_SLICE_SIZE) {
        uint64_t off = (g_ring.head[slot] + align - 1) & ~(align - 1);
        if (off + size <= RING_SLICE_SIZE) {
            g_ring.head[slot] = off + size;
            if (pending > g_ring.seq[slot]) g_ring.seq[slot] = pending;
            stat_upload_bytes += size;
            uint64_t global_off = (uint64_t)slot * RING_SLICE_SIZE + off;
            return (VkSpan){g_ring.buf, global_off, g_ring.ptr + global_off};
        }
    }
    if (g_ring.novf[slot] > 0) {
        RingOvf *last = &g_ring.ovf[slot][g_ring.novf[slot] - 1];
        uint64_t off = (last->used + align - 1) & ~(align - 1);
        if (off + size <= last->size) {
            last->used = off + size;
            if (pending > g_ring.seq[slot]) g_ring.seq[slot] = pending;
            stat_upload_bytes += size;
            return (VkSpan){last->buf, off, last->ptr + off};
        }
    }
    if (g_ring.novf[slot] >= RING_OVF_MAX) {
        if (g_ring.seq[slot] >= pending) renderer_submit();
        if (g_ring.seq[slot]) {
            wait_why = "ring overflow";
            vk_wait_seq(g_ring.seq[slot]);
        }
#ifdef __ANDROID__
        gcopy_retire(vk_completed_seq());
#endif
        ring_free_slot_ovf(slot);
        g_ring.head[slot] = 0;
        g_ring.seq[slot] = 0;
        desc_epoch++;
        guest_copy_flush();
        pending = vk_pending_seq();
        if (size <= RING_SLICE_SIZE) {
            g_ring.head[slot] = size;
            g_ring.seq[slot] = pending;
            stat_upload_bytes += size;
            uint64_t global_off = (uint64_t)slot * RING_SLICE_SIZE;
            return (VkSpan){g_ring.buf, global_off, g_ring.ptr + global_off};
        }
    }
    uint64_t ovf_sz = size > (16ull << 20) ? size : (16ull << 20);
    RingOvf *o = &g_ring.ovf[slot][g_ring.novf[slot]++];
    memset(o, 0, sizeof *o);
    o->size = ovf_sz;
    o->used = size;
    ring_create_buf(ovf_sz, &o->buf, &o->mem, &o->ptr, false);
    if (pending > g_ring.seq[slot]) g_ring.seq[slot] = pending;
    stat_upload_bytes += size;
    return (VkSpan){o->buf, 0, o->ptr};
}

// GPU -> CPU copies: the ring is write-combined (often device-local over the BAR), where CPU reads crawl (a
// 1280x720 screenshot took 7 s). Readbacks use one host-cached buffer instead. Every user waits for the GPU and
// reads the data before the next readback (render thread), so a single grow-only buffer suffices.
// Cached, and on Mali not coherent (types 0x7 and 0xb: none both): the GPU's data is read after vk_readback_ready.
// (0.2.3 asked for coherent memory instead - on Mali the uncached type, where the CPU's reads crawled.)
static VmaAllocation rb_mem;
VkSpan vk_readback(uint64_t size) {
    static VkBuffer buf;
    static uint8_t *ptr;
    static uint64_t cap;
    if (size > cap) {
        if (buf) { vk_wait_seq(submit_seq); vmaDestroyBuffer(g_vk.vma, buf, rb_mem); }
        cap = (size + (16 << 20) - 1) & ~((16ull << 20) - 1);
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = cap, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &buf, &rb_mem, &info));
        ptr = info.pMappedData;
    }
    return (VkSpan){buf, 0, ptr};
}

// The readback's first size bytes as the GPU wrote them, once its submission is done (no-op on coherent memory)
void vk_readback_ready(uint64_t size) {
    if (rb_mem) vmaInvalidateAllocation(g_vk.vma, rb_mem, 0, size);
}

VkSpan vk_transient_copy(const void *data, uint64_t size, uint64_t align) {
    uint64_t ct0 = size ? plat_now_ns() : 0;
    VkSpan s = vk_transient(size ? size : 16, align);
    if (size) {
        memcpy(s.ptr, data, size);
        atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
    }
    return s;
}

// Per-draw constants that usually repeat the previous draw's (scale table, tint, driver constants): reuse that copy
// while it's identical, within one submission. slot: one per kind of data.
enum { DEDUPE_RSCALE_V, DEDUPE_RSCALE_F, DEDUPE_TINT, DEDUPE_DRV_V, DEDUPE_DRV_F, DEDUPE_DRV_C, DEDUPE_CBP_V, DEDUPE_CBP_F, DEDUPE_SLOTS };
#ifdef __ANDROID__
// This draw's gmap table (gmap_tab) in transient memory, shared with the draws of the submission that have the same
// one (the last 8 kept): the copy mode gives every draw that reaches global memory a table, and a new copy each time
// made each of their descriptor sets new too - the overworld's lit draws all have the same table, and Qualcomm's
// driver is slow at writing descriptor sets (~4 ms a frame on them)
static uint32_t gmap_tab[(GMAP_MAX + 1) * 4];
static VkSpan gmap_copy(void) {
    static struct { uint64_t seq; uint32_t tab[(GMAP_MAX + 1) * 4]; VkSpan span; } c[8];
    static int next;
    uint64_t seq = vk_pending_seq() ^ (desc_epoch << 40);
    for (int i = 0; i < 8; i++)
        if (c[i].seq == seq && !memcmp(c[i].tab, gmap_tab, sizeof c[i].tab)) return c[i].span;
    VkSpan sp = vk_transient_copy(gmap_tab, sizeof c[0].tab, 256);
    c[next].seq = seq;
    memcpy(c[next].tab, gmap_tab, sizeof c[next].tab);
    c[next].span = sp;
    next = (next + 1) % 8;
    return sp;
}
#endif

static VkSpan copy_dedupe(int slot, const void *data, uint64_t size, uint64_t align) {
    static struct { uint64_t seq, size; uint8_t data[0x800]; VkSpan span; } last[DEDUPE_SLOTS];
    uint64_t seq = vk_pending_seq() ^ (desc_epoch << 40);
    if (size > sizeof last[0].data) return vk_transient_copy(data, size, align);
    if (last[slot].seq == seq && last[slot].size == size && !memcmp(last[slot].data, data, size)) return last[slot].span;
    VkSpan s = vk_transient_copy(data, size, align);
    last[slot].seq = seq; last[slot].size = size; memcpy(last[slot].data, data, size); last[slot].span = s;
    return s;
}

static inline uint64_t hash_words_fast(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h0 = h ^ 0x9E3779B97F4A7C15ull;
    uint64_t h1 = h ^ 0xC2B2AE3D27D4EB4Full;
    uint64_t h2 = h ^ 0x165667B19E3779F9ull;
    uint64_t h3 = h ^ 0x85EBCA77C2B2AE63ull;
    for (; n >= 32; n -= 32, b += 32) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, b, 8);
        memcpy(&w1, b + 8, 8);
        memcpy(&w2, b + 16, 8);
        memcpy(&w3, b + 24, 8);
        h0 = (h0 ^ w0) * 0x9E3779B97F4A7C15ull; h0 ^= h0 >> 29;
        h1 = (h1 ^ w1) * 0xC2B2AE3D27D4EB4Full; h1 ^= h1 >> 31;
        h2 = (h2 ^ w2) * 0x100000001B3ull;       h2 ^= h2 >> 29;
        h3 = (h3 ^ w3) * 0xFF51AFD7ED558CCDull;  h3 ^= h3 >> 33;
    }
    uint64_t res = h0 ^ (h1 * 0x9E3779B97F4A7C15ull) ^ (h2 * 0xC2B2AE3D27D4EB4Full) ^ h3;
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        memcpy(&w, b, 8);
        res = (res ^ w) * 0x9E3779B97F4A7C15ull;
        res ^= res >> 29;
    }
    for (; n; n--, b++) {
        res = (res ^ *b) * 0x100000001B3ull;
    }
    return res ^ (res >> 32);
}

// Guest memory copied and coalesced per submission: draws across batched lists binding an unchanged range share the copy.
static uint64_t hmix(uint64_t h, const void *p, size_t n);
int vk_pages_changed(uint64_t addr, uint64_t size, uint32_t since, uint32_t *now);
#define GCOPY_SETS 2048
#define GCOPY_WAYS 2
#define GCOPY_TAB (GCOPY_SETS * GCOPY_WAYS)
static struct { uint64_t addr, size, seq, sub_seq, gen, hash; uint32_t pt_gen; VkSpan span; } gcopy[GCOPY_TAB];
static uint16_t gcopy_active[GCOPY_TAB];
static int gcopy_nactive;
static uint64_t gcopy_active_seq;
static uint64_t gcopy_gen;  // bumped between batched command lists
static void guest_copy_flush(void) { gcopy_gen++; }
static void guest_copy_invalidate(uint64_t lo, uint64_t hi) {
    uint64_t sub_seq = vk_pending_seq() + (desc_epoch << 40);
    if (gcopy_active_seq != sub_seq) return;
    for (int i = 0; i < gcopy_nactive; i++) {
        uint16_t s = gcopy_active[i];
        if (gcopy[s].sub_seq == sub_seq && gcopy[s].addr < hi && lo < gcopy[s].addr + gcopy[s].size) {
            gcopy[s].seq = 0;
            gcopy[s].sub_seq = 0;
        }
    }
}
static uint64_t stat_gcopy_calls, stat_gcopy_hits;
static VkSpan guest_copy(uint64_t addr, uint64_t size) {
    stat_gcopy_calls++;
    uint64_t sub_seq = vk_pending_seq() + (desc_epoch << 40);
    uint64_t seq = vk_pending_seq() + ((gcopy_gen + desc_epoch) << 40);
    uint64_t h = (addr * 0x9E3779B97F4A7C15ull) ^ (size * 0xC2B2AE3D27D4EB4Full);
    if (gcopy_active_seq != sub_seq) { gcopy_active_seq = sub_seq; gcopy_nactive = 0; }
    uint32_t set = (uint32_t)(h ^ (h >> 32)) & (GCOPY_SETS - 1);
    uint32_t base = set * GCOPY_WAYS;
    bool have_cur_h = false;
    uint64_t cur_h = 0;
    uint32_t empty_slot = UINT32_MAX;
    for (uint32_t w = 0; w < GCOPY_WAYS; w++) {
        uint32_t slot = base + w;
        if (gcopy[slot].sub_seq == sub_seq) {
            if (gcopy[slot].addr == addr && gcopy[slot].size == size && gcopy[slot].span.ptr) {
                if (gcopy[slot].gen == gcopy_gen) {
                    stat_gcopy_hits++;
                    return gcopy[slot].span;
                }
                if (!have_cur_h && size <= 4096) {
                    cur_h = hash_words_fast(1469598103934665603ull, (const void *)(uintptr_t)addr, (size_t)size);
                    have_cur_h = true;
                }
                uint32_t now_pt = 0;
                int chg = size > 4096 ? vk_pages_changed(addr, size, gcopy[slot].pt_gen, &now_pt) : -1;
                if ((size <= 4096 && cur_h == gcopy[slot].hash) || (size > 4096 && chg == 0)) {
                    gcopy[slot].gen = gcopy_gen;
                    gcopy[slot].seq = seq;
                    if (now_pt) gcopy[slot].pt_gen = now_pt;
                    stat_gcopy_hits++;
                    return gcopy[slot].span;
                }
                empty_slot = slot;
                break;
            }
        } else if (empty_slot == UINT32_MAX) {
            empty_slot = slot;
        }
    }
    uint32_t slot = empty_slot != UINT32_MAX ? empty_slot : base + ((set ^ (uint32_t)stat_gcopy_calls) & 1u);
    if (gcopy[slot].sub_seq != sub_seq && gcopy_nactive < GCOPY_TAB) gcopy_active[gcopy_nactive++] = (uint16_t)slot;
    VkSpan s = vk_transient_copy((const void *)(uintptr_t)addr, size, 256);
    stat_cb_copied += size;
    uint32_t now_pt = 0;
    if (size > 4096) (void)vk_pages_changed(addr, size, 0, &now_pt);
    if (!have_cur_h && size <= 4096)
        cur_h = hash_words_fast(1469598103934665603ull, (const void *)(uintptr_t)addr, (size_t)size);
    gcopy[slot].addr = addr;
    gcopy[slot].size = size;
    gcopy[slot].seq = seq;
    gcopy[slot].sub_seq = sub_seq;
    gcopy[slot].gen = gcopy_gen;
    gcopy[slot].hash = size <= 4096 ? cur_h : 0;
    gcopy[slot].pt_gen = now_pt;
    gcopy[slot].span = s;
    return s;
}

// ================================================================== worker threads (shader / pipeline builds)
// First-use compiles run off the render thread; draws needing them are skipped until ready (as on Metal).
// LARECOMP_SYNC_SHADERS=1 builds on first use, blocking (deterministic tests).
typedef struct Job { void (*fn)(void *); void *arg; struct Job *next; } Job;
static Job *jobs_head, *jobs_tail;
static pthread_mutex_t jobs_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t jobs_cond = PTHREAD_COND_INITIALIZER;

static void *worker(void *a) {
    (void)a;
#ifdef __ANDROID__
    // mhrise-arch v2: keep multi-threaded pipeline compiler on background cores at nice +10 so guest-main/vk-render never slow-mo
    plat_thread_pin_background();
    setpriority(PRIO_PROCESS, 0, 10);
#endif
    stall_set_thread_name("vk-worker", 0);
    crash_handler_install();
    for (;;) {
        pthread_mutex_lock(&jobs_lock);
        while (!jobs_head) pthread_cond_wait(&jobs_cond, &jobs_lock);
        Job *j = jobs_head;
        jobs_head = j->next;
        if (!jobs_head) jobs_tail = NULL;
        pthread_mutex_unlock(&jobs_lock);
        j->fn(j->arg);
        free(j);
    }
    return NULL;
}

static bool sync_shaders(void) {
    static int env_sync = -1;
    if (env_sync < 0) env_sync = getenv("LARECOMP_SYNC_SHADERS") != NULL;
    if (env_sync) return true;
#ifdef __ANDROID__
    return g_settings.async_shaders == 0;
#else
    return false;
#endif
}

// Shader translation: one dedicated thread (the translator isn't re-entrant - translate.c's RSC2 string ring - and
// translating on the game thread cost up to ~90 ms per frame on entering an area). Compiles go on to the workers.
static pthread_mutex_t translate_lock = PTHREAD_MUTEX_INITIALIZER;  // graphics and compute share translator globals
static Job *tjobs_head, *tjobs_tail;
static pthread_mutex_t tjobs_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t tjobs_cond = PTHREAD_COND_INITIALIZER;
static void *translator(void *a) {
    (void)a;
#ifdef __ANDROID__
    // mhrise-arch v2: fast core on 4+ big-core SoCs (no-op on 2-big-core SD732G) + nice +10 so guest-main/vk-render always preempt
    plat_thread_pin_fast();
    setpriority(PRIO_PROCESS, 0, 10);
#endif
    stall_set_thread_name("vk-translator", 0);
    crash_handler_install();
    for (;;) {
        pthread_mutex_lock(&tjobs_lock);
        while (!tjobs_head) pthread_cond_wait(&tjobs_cond, &tjobs_lock);
        Job *j = tjobs_head;
        tjobs_head = j->next;
        if (!tjobs_head) tjobs_tail = NULL;
        pthread_mutex_unlock(&tjobs_lock);
        j->fn(j->arg);
        free(j);
    }
    return NULL;
}
static bool sync_shaders(void);
static void run_translate(void (*fn)(void *), void *arg) {
    if (sync_shaders()) { fn(arg); return; }
    static bool started;
    if (!started) { started = true; pthread_t t; pthread_create(&t, NULL, translator, NULL); }
    Job *j = malloc(sizeof *j);
    j->fn = fn; j->arg = arg; j->next = NULL;
    pthread_mutex_lock(&tjobs_lock);
    if (tjobs_tail) tjobs_tail->next = j; else tjobs_head = j;
    tjobs_tail = j;
    pthread_cond_signal(&tjobs_cond);
    pthread_mutex_unlock(&tjobs_lock);
}

static void run_job(void (*fn)(void *), void *arg) {
    if (sync_shaders()) { fn(arg); return; }
    static bool started;
    if (!started) {
        started = true;
        // first entry into an area builds dozens of pipelines at once: use most of the CPU (draws wait for them)
        int cores = SDL_GetNumLogicalCPUCores();
        int n = cores - 4;
#ifdef __ANDROID__
        n = cores / 2;
        if (n > 4) n = 4;  // leave CPU capacity for the game and Vulkan translation
#endif
        const char *workers = getenv("LARECOMP_SHADER_WORKERS");
        if (workers) n = atoi(workers);
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        for (int i = 0; i < n; i++) { pthread_t t; pthread_create(&t, NULL, worker, NULL); }
    }
    Job *j = malloc(sizeof *j);
    j->fn = fn; j->arg = arg; j->next = NULL;
    pthread_mutex_lock(&jobs_lock);
    if (jobs_tail) jobs_tail->next = j; else jobs_head = j;
    jobs_tail = j;
    pthread_cond_signal(&jobs_cond);
    pthread_mutex_unlock(&jobs_lock);
}

// A skipped draw is lost for good when its target is built once and kept: BOTW's terrain height array (1024x1024x8,
// each layer drawn once from the one before - the first draw of that shader skipped left layer 3 and all after it
// empty: no ground on the plateau). Draws into arrays, cubemaps, 3D textures and mipmapped targets wait for their
// shader and pipeline instead (LARECOMP_WAIT_PERSISTENT=0: skip them like the rest).
static uint64_t stat_build_wait_ns;
static pthread_mutex_t build_done_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t build_done_cond = PTHREAD_COND_INITIALIZER;

static void build_mark_done(_Atomic int *state, int val) {
    pthread_mutex_lock(&build_done_lock);
    atomic_store(state, val);
    int prev = atomic_fetch_sub(&stat_compiles_pending, 1);
    if (prev <= 0) atomic_fetch_add(&stat_compiles_pending, 1);
    pthread_cond_broadcast(&build_done_cond);
    pthread_mutex_unlock(&build_done_lock);
}

static void wait_built(_Atomic int *state) {
    if (atomic_load(state)) return;
    uint64_t t0 = plat_now_ns();
    pthread_mutex_lock(&build_done_lock);
    while (!atomic_load(state)) pthread_cond_wait(&build_done_cond, &build_done_lock);
    pthread_mutex_unlock(&build_done_lock);
    uint64_t dt = plat_now_ns() - t0;
    stat_build_wait_ns += dt;
    if (dt >= 5000000ull)
        stall_record_wait_event(renderer_present_count(), t0, t0 + dt, "vk-shader", "wait_built_shader", 0, "vk-worker", NULL);
}
static bool rt_is_persistent(NvnTexture *t) {
    static int on = -1;
    if (on < 0) on = !getenv("LARECOMP_WAIT_PERSISTENT") || atoi(getenv("LARECOMP_WAIT_PERSISTENT"));
    return on && t && (t->levels > 1 || (t->target != 1 && t->target != 5 && t->target != 7));  // (not 2D / 2D MS / rect)
}
// So is a target drawn into now and then - not in the frame before: the pause menu's background, the world captured
// and blurred once as the menu opens (1280x720 -> 640x360 blur -> colour LUT -> 320x180), its shaders used for the
// first time in that very frame. Skipped, their draws left it black for as long as the menu stayed open. A target drawn
// into every frame redoes a skipped draw the next frame and keeps skipping (no hitch while shaders build). Only passes
// without a depth target wait so (draw_): the 3D scene's (G-buffer, with depth) are new on the world's first frame after
// a loading screen too, and all of their draws waiting there added ~0.4 s of shaders the first time - the menu's chain,
// the LUT and post-processing have no depth. LARECOMP_WAIT_ONE_OFF=0: skip there too (as before).
static bool rt_one_off(NvnTexture *t, uint64_t frame) {
    static int on = -1;
    if (on < 0) on = !getenv("LARECOMP_WAIT_ONE_OFF") || atoi(getenv("LARECOMP_WAIT_ONE_OFF"));
    TexBackend *b = t ? (TexBackend *)t->backend : NULL;
    if (!on || !t) return false;
    if (!b) return true;  // (never drawn into yet)
    if (b->rt_frame != frame + 1) {  // its first draw this frame: was it drawn into the frame before?
        b->rt_oneoff = b->rt_frame != frame;
        b->rt_frame = frame + 1;
    }
    return b->rt_oneoff;
}
// And every draw without a depth target, drawn into each frame or not: post-processing, the final composite and the HUD
// are a few full-screen passes, and one skipped there while its shader built showed the whole frame black - TOTK's
// flashes on new ground (2026-10-25; the first use of each such shader waits once, then the caches have it).
// LARECOMP_WAIT_NO_DEPTH=0: only the one-off ones, as before.
static bool wait_no_depth(void) {
    static int on = -1;
    if (on < 0) on = !getenv("LARECOMP_WAIT_NO_DEPTH") || atoi(getenv("LARECOMP_WAIT_NO_DEPTH"));
    return on;
}

// ================================================================== state
typedef struct {
    NvnTexture *color[8];
    NvnTextureView cview[8];
    uint8_t has_cview[8];
    int ncolor;
    NvnTexture *depth;
    NvnTextureView dview;
    uint8_t has_dview;
} RtState;

typedef struct { uint64_t addr, size; } Range;

static struct {
    RtState rt;
    bool rt_dirty;
    NvnProgram *program;
    NvnProgram *programs[6];
    uint8_t blend[8][8];
    uint32_t channel_mask;
    uint8_t color_state[4], ds[8], ms[0x18], poly[4];
    float poly_offset[3];
    uint32_t attrib[32];
    int nattrib;
    uint32_t stream[16][2];
    int nstream;
    Range vbuf[16], ubuf[6][18], sbuf[6][16];
    uint64_t tex[6][32], img[6][8];
    NvnDescPool *tpool, *spool;
    float viewport[16][4];
    int32_t scissor[16][4];
    float depth_range[16][2];
    float blend_color[4];
    uint32_t stencil_ref[2], stencil_mask[2], stencil_vmask[2];
    bool prim_restart;
    bool depth_clamp;  // nvnCommandBufferSetDepthClamp: shadow casters in front of the near plane still cast (pancaking)
    uint32_t restart_index;
    uint64_t copy_row_stride, copy_image_stride;
} st;

static inline NvnProgram *st_program(int stage) {
    return (stage >= 0 && stage < 6 && st.programs[stage]) ? st.programs[stage] : st.program;
}
static inline NvnShaderStage *st_stage(int stage) {
    NvnProgram *np = st_program(stage);
    return np ? &np->stages[stage] : NULL;
}

static uint64_t s_iv_frames;
static bool s_has_iv_stats;
uint32_t nvn_window_origin(void);
uint32_t nvn_depth_mode(void);
bool renderer_origin_lower_left(void) { return nvn_window_origin() == 0; }

// (LARECOMP_VK_PROF) called once per presented frame: frames over 50 ms are logged with where their time went.
// present_ns: time in backend_present's acquire/blit/present.
void vk_prof_frame(uint64_t frame, uint64_t present_ns) {
    static uint64_t last_t, l_exec, l_wait, l_draws, l_subs, l_compiles, l_draw_prep, l_submit_ns, l_gpu;
    uint64_t now = plat_now_ns();
#ifdef __ANDROID__
    {
        extern void vk_memory_pressure_tick(uint64_t frame);
        vk_memory_pressure_tick(frame);
    }
#endif
#ifdef __ANDROID__
    extern uint64_t vk_async_take_idle_ns(void);
    extern uint64_t vk_async_take_coalesce_ns(void);
    uint64_t wait_game_ns = vk_async_take_idle_ns();
    uint64_t coalesce_ns = vk_async_take_coalesce_ns();
    stat_wait_game_ns += wait_game_ns;
    uint64_t cur_gpu = atomic_load(&gpu_busy_total);
#else
    uint64_t wait_game_ns = 0;
    uint64_t coalesce_ns = 0;
    uint64_t cur_gpu = prof_gpu;
#endif
    uint64_t guest_ns = stall_take_guest_exec_ns();
    uint64_t sync_ns = atomic_exchange(&s_frame_sync_wait_ns, 0);
    uint64_t gcopy_ns = atomic_exchange(&s_gcopy_ns_acc, 0);
    uint64_t wt_faults = 0, wt_fault_ns = 0, wt_query_ns = 0, wt_total_ns = 0;
#ifdef __ANDROID__
    wt_total_ns = plat_take_write_tracking_ns(&wt_faults, &wt_fault_ns, &wt_query_ns);
#endif
    uint64_t copy_fault_ns = gcopy_ns + wt_total_ns;
    {
        static uint64_t ema_g, ema_s, ema_p, ema_c;
        static bool ema_init;
        if (!ema_init) {
            ema_g = guest_ns; ema_s = sync_ns; ema_p = present_ns; ema_c = copy_fault_ns;
            ema_init = true;
        } else {
            ema_g = (ema_g * 3 + guest_ns) / 4;
            ema_s = (ema_s * 3 + sync_ns) / 4;
            ema_p = (ema_p * 3 + present_ns) / 4;
            ema_c = (ema_c * 3 + copy_fault_ns) / 4;
        }
        atomic_store_explicit(&s_split_guest_ns, ema_g, memory_order_relaxed);
        atomic_store_explicit(&s_split_sync_ns, ema_s, memory_order_relaxed);
        atomic_store_explicit(&s_split_present_ns, ema_p, memory_order_relaxed);
        atomic_store_explicit(&s_split_copy_ns, ema_c, memory_order_relaxed);
    }
    atomic_fetch_add(&s_iv_guest_ns, guest_ns);
    atomic_fetch_add(&s_iv_sync_ns, sync_ns);
    atomic_fetch_add(&s_iv_present_ns, present_ns);
    atomic_fetch_add(&s_iv_gcopy_ns, gcopy_ns);
    atomic_fetch_add(&s_iv_wt_ns, wt_total_ns);
    atomic_fetch_add(&s_iv_wt_fault_ns, wt_fault_ns);
    atomic_fetch_add(&s_iv_wt_query_ns, wt_query_ns);
    atomic_fetch_add(&s_iv_wt_faults, wt_faults);
    atomic_fetch_add(&s_iv_split_frames, 1);

    s_iv_frames++;
    uint64_t cur_compiles = atomic_load(&cum_compiles);
    int pending_compiles = atomic_load(&stat_compiles_pending);
    if (last_t) {
        uint64_t dt = now - last_t;
        uint64_t ex = cum_exec - l_exec;
        uint64_t wt = cum_wait - l_wait;
        uint64_t dp = cum_draw_prep - l_draw_prep;
        uint64_t sub_ns = cum_submit_ns - l_submit_ns;
        uint64_t gns = cur_gpu >= l_gpu ? cur_gpu - l_gpu : 0;
        precompute_record_frame_latency(ex, wt);
        uint64_t tex_up = 0, tex_bytes = 0, tex_desw_ns = 0;
        stall_take_tex_stats(&tex_up, &tex_bytes, &tex_desw_ns);
        StallFrameMetrics sm = {
            .frame_id = frame,
            .frame_start_ns = last_t,
            .frame_end_ns = now,
            .total_ns = dt,
            .guest_exec_ns = guest_ns,
            .wait_game_queue_ns = wait_game_ns,
            .wait_game_coalesce_ns = coalesce_ns,
            .backend_exec_ns = ex,
            .vk_cpu_prep_ns = dp,
            .vk_submit_ns = sub_ns,
            .gpu_ns = gns,
            .gpu_wait_ns = wt,
            .acquire_ns = stall_take_acquire_ns(),
            .present_ns = present_ns,
            .sync_wait_ns = sync_ns,
            .gcopy_ns = gcopy_ns,
            .page_fault_ns = wt_total_ns,
            .page_fault_count = wt_faults,
            .tex_uploads = tex_up,
            .tex_upload_bytes = tex_bytes,
            .tex_deswizzle_ns = tex_desw_ns,
            .lock_wait_ns = stall_take_lock_wait_ns(),
            .bg_lock_wait_ns = stall_take_bg_lock_wait_ns(),
            .draws = cum_draws - l_draws,
            .submits = cum_submits - l_subs,
            .compiles_delta = cur_compiles - l_compiles,
            .compiles_pending = pending_compiles,
        };
        stall_on_frame_end(&sm);
    }
    if (atomic_load(&g_precompute_stats.is_warmup_active)) {
        if (frame >= 120) precompute_warmup_end();
        else precompute_warmup_tick();
    } else {
        precompute_tick();
        static uint64_t s_last_pcache_save_ns;
        if (atomic_load(&s_pcache_dirty) && (!s_last_pcache_save_ns || now - s_last_pcache_save_ns >= 15000000000ull)) {
            extern void vk_pipeline_cache_save_async(void);
            atomic_store(&s_pcache_dirty, false);
            s_last_pcache_save_ns = now;
            vk_pipeline_cache_save_async();
        }
    }
    if (!prof) {
        last_t = now; l_exec = cum_exec; l_wait = cum_wait; l_draws = cum_draws; l_subs = cum_submits;
        l_compiles = cur_compiles; l_draw_prep = cum_draw_prep; l_submit_ns = cum_submit_ns; l_gpu = cur_gpu;
        return;
    }
    if (last_t && now - last_t > 50000000) {
        uint64_t dt = now - last_t, ex = cum_exec - l_exec, wt = cum_wait - l_wait;
        double other_total = ((double)dt - ex - present_ns);
        if (other_total < 0) other_total = 0;
        double wg = (double)wait_game_ns < other_total ? (double)wait_game_ns : other_total;
        double untracked = other_total - wg;
        LOG("[hitch] frame %llu: %.0f ms = backend exec %.1f (of which GPU waits %.1f) + present %.1f + wait_game %.1f + other %.1f; %llu draws, "
            "%llu submits, compiles +%llu done (%d pending)\n", (unsigned long long)frame, dt / 1e6, ex / 1e6, wt / 1e6, present_ns / 1e6,
            wg / 1e6, untracked / 1e6, (unsigned long long)(cum_draws - l_draws), (unsigned long long)(cum_submits - l_subs),
            (unsigned long long)(cur_compiles - l_compiles), pending_compiles);
    }
    last_t = now; l_exec = cum_exec; l_wait = cum_wait; l_draws = cum_draws; l_subs = cum_submits;
    l_compiles = cur_compiles; l_draw_prep = cum_draw_prep; l_submit_ns = cum_submit_ns; l_gpu = cur_gpu;
}

static double s_last_cpu_exec_ms, s_last_gpu_ms;
static uint64_t s_last_draws;

const char *renderer_stats(void) {
    static int dumps;
    if (dumps++ < 3) {
        LOG("[vk] command counts:");
        for (int i = 0; i < CMD_COUNT; i++) if (op_counts[i]) LOG(" %d:%llu", i, (unsigned long long)op_counts[i]);
        LOG("\n");
    }
    if (stat_postfx_culled && dumps <= 3) LOG("[vk] KTGL post-FX culled draws: %llu\n", (unsigned long long)stat_postfx_culled);
    snprintf(stats_text, sizeof stats_text,
             "%llu draws, %llu skipped, %llu passes, %llu dispatches (%llu chained), %llu flushes, wait %.0fms, compile %d (waited %.0fms), fbcopy %llu (read %llu, breaks %llu), upload %.1fMB, binds %llu pipe %llu sets, bar_skip %llu bar_frag %llu prewarm %llu/%llu",
             (unsigned long long)stat_draws, (unsigned long long)stat_skipped, (unsigned long long)stat_passes,
             (unsigned long long)stat_dispatches, (unsigned long long)stat_dchained, (unsigned long long)stat_flushes, (double)stat_wait_ns / 1e6,
             atomic_exchange(&stat_compiles, 0), (double)stat_build_wait_ns / 1e6, (unsigned long long)stat_feedback_copies, (unsigned long long)stat_feedback_reads, (unsigned long long)stat_inplace_breaks, (double)stat_upload_bytes / 1048576.0,
             (unsigned long long)stat_pipe_binds, (unsigned long long)stat_set_binds,
             (unsigned long long)stat_barriers_no_order, (unsigned long long)stat_barriers_frag_only,
             (unsigned long long)stat_pipes_prewarmed, (unsigned long long)stat_warm_sync_hits);
    stat_feedback_copies = stat_feedback_reads = stat_inplace_breaks = stat_upload_bytes = stat_build_wait_ns = stat_pipe_binds = stat_set_binds = 0;
    stat_barriers_no_order = stat_barriers_frag_only = stat_warm_sync_hits = 0;
    if (getenv("LARECOMP_LOG_CBUF_BYTES")) {
        LOG("[cbuf] fixed %llu x %.1f KB, dynamic %llu x %.1f KB; copied %.1f MB; in place, patched %llu\n",
            (unsigned long long)stat_cb_n[0], stat_cb_n[0] ? stat_cb_bytes[0] / 1024.0 / stat_cb_n[0] : 0,
            (unsigned long long)stat_cb_n[1], stat_cb_n[1] ? stat_cb_bytes[1] / 1024.0 / stat_cb_n[1] : 0,
            stat_cb_copied / 1048576.0, (unsigned long long)stat_cbwin);
        stat_cb_bytes[0] = stat_cb_bytes[1] = stat_cb_n[0] = stat_cb_n[1] = stat_cb_copied = stat_cbwin = 0;
    }
    {   // (GPU memory in use, every heap, and the game's textures with an image)
        VmaBudget bud[VK_MAX_MEMORY_HEAPS];
        vmaGetHeapBudgets(g_vk.vma, bud);
        const VkPhysicalDeviceMemoryProperties *mp;
        vmaGetMemoryProperties(g_vk.vma, &mp);
        uint64_t used = 0;
        for (uint32_t i = 0; i < mp->memoryHeapCount; i++) used += bud[i].usage;
        extern int vk_texture_count(void);
        size_t n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, ", gpu mem %.0fMB, %d textures", (double)used / 1048576.0, vk_texture_count());
    }
    {
        extern void vk_alias_stats(void);
        vk_alias_stats();
    }
    if (prof) {
        prof_up = prof_up_ns;
        prof_up_ns = 0;
        size_t n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, " | gpu %.0f cpu exec %.0f draw %.0f (pre %.0f key %.0f dyn %.0f sets %.0f tex %.0f (upload %.0f) vtx %.0f) submit %.0f ms",
                 prof_gpu / 1e6, prof_exec / 1e6, prof_draw / 1e6, prof_pre / 1e6, prof_key / 1e6, prof_dyn / 1e6, prof_sets / 1e6,
                 prof_tex / 1e6, prof_up / 1e6, prof_vtx / 1e6, prof_submit / 1e6);
        n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, " | sets: driver %.0f cbuf %.0f ms, cache %llu hits %llu misses",
                 prof_dsw / 1e6, prof_cbuf / 1e6, (unsigned long long)prof_set_hits, (unsigned long long)prof_set_miss);
        prof_dsw = prof_cbuf = prof_set_hits = prof_set_miss = 0;
        extern uint64_t prof_tex_checks, prof_tex_samples, prof_tex_full, prof_tex_full_bytes, prof_tex_dyn;
        n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, " | tex checks %llu samples %llu full %llu (%.1f MB, dynamic %llu)",
                 (unsigned long long)prof_tex_checks, (unsigned long long)prof_tex_samples, (unsigned long long)prof_tex_full,
                 prof_tex_full_bytes / 1048576.0, (unsigned long long)prof_tex_dyn);
        n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, " | pass ends:");
        for (int l = 0; l < 4096; l++)
            if (prof_end_line[l] > 20) { n = strlen(stats_text); snprintf(stats_text + n, sizeof stats_text - n, " %d:%u", l, prof_end_line[l]); }
        memset(prof_end_line, 0, sizeof prof_end_line);
        n = strlen(stats_text);
        snprintf(stats_text + n, sizeof stats_text - n, " | views created %llu | counters gpu %llu | pace %s, %llu frames over", (unsigned long long)prof_views_created,
                 (unsigned long long)stat_counters_gpu, pace_slow ? "30" : "60", (unsigned long long)stat_pace_over);
        stat_counters_gpu = stat_pace_over = 0;
        {
            extern uint64_t prof_vc_hits, prof_vc_bypass, prof_vc_copied, prof_vc_queries, prof_vc_scan_pages, prof_vc_scan_ns;
            n = strlen(stats_text);
            snprintf(stats_text + n, sizeof stats_text - n,  " | vcache %llu hit %llu in place %.1f MB copied, %llu queries %.2f ms, %llu pages written",
                     (unsigned long long)prof_vc_hits, (unsigned long long)prof_vc_bypass, prof_vc_copied / 1048576.0,
                     (unsigned long long)prof_vc_queries, prof_vc_scan_ns / 1e6, (unsigned long long)prof_vc_scan_pages);
            prof_vc_hits = prof_vc_bypass = prof_vc_copied = prof_vc_queries = prof_vc_scan_pages = prof_vc_scan_ns = 0;
            extern uint64_t prof_tex_watch_skips;
            n = strlen(stats_text);
            snprintf(stats_text + n, sizeof stats_text - n, " | tex unwritten %llu", (unsigned long long)prof_tex_watch_skips);
            prof_tex_watch_skips = 0;
        }
        pthread_mutex_lock(&wait_tab_lock);
        for (int i = 0; i < 12 && wait_tab[i].why; i++) {
            n = strlen(stats_text);
            snprintf(stats_text + n, sizeof stats_text - n, "%s%s %llux %.0f ms", i ? "," : " | waits:", wait_tab[i].why,
                     (unsigned long long)wait_tab[i].n, wait_tab[i].ns / 1e6);
        }
        memset(wait_tab, 0, sizeof wait_tab);
        pthread_mutex_unlock(&wait_tab_lock);
        {
            uint64_t gframes = atomic_exchange(&s_game_busy_frames, 0);
            uint64_t gns = atomic_exchange(&s_game_busy_ns_acc, 0);
            uint64_t gmax = atomic_exchange(&s_game_busy_max_ns, 0);
            uint64_t sw_ns = atomic_exchange(&s_sync_wait_ns_acc, 0);
            uint64_t sw_n = atomic_exchange(&s_sync_wait_count, 0);
            n = strlen(stats_text);
            snprintf(stats_text + n, sizeof stats_text - n,
                     " | game avg %.1f max %.1f ms, nvnSync %.1f ms (%llu), wait_game %.0f ms, pending %d",
                     gframes ? (gns / 1e6) / (double)gframes : 0.0, gmax / 1e6,
                     sw_ns / 1e6, (unsigned long long)sw_n, stat_wait_game_ns / 1e6,
                     atomic_load(&stat_compiles_pending));
            stat_wait_game_ns = 0;
            uint64_t sf = atomic_exchange(&s_iv_split_frames, 0);
            uint64_t ig = atomic_exchange(&s_iv_guest_ns, 0);
            uint64_t is = atomic_exchange(&s_iv_sync_ns, 0);
            uint64_t ip = atomic_exchange(&s_iv_present_ns, 0);
            uint64_t ic = atomic_exchange(&s_iv_gcopy_ns, 0);
            uint64_t iw = atomic_exchange(&s_iv_wt_ns, 0);
            uint64_t iwf = atomic_exchange(&s_iv_wt_fault_ns, 0);
            uint64_t iwq = atomic_exchange(&s_iv_wt_query_ns, 0);
            uint64_t iwcnt = atomic_exchange(&s_iv_wt_faults, 0);
            double div = sf ? (double)sf : 1.0;
            n = strlen(stats_text);
            snprintf(stats_text + n, sizeof stats_text - n,
                     " | split game %.1f sync %.1f pres %.1f copy %.1f ms (gcopy %.1f wt %.1f[flt %.1f qry %.1f]/%llu)",
                     (ig / 1e6) / div, (is / 1e6) / div, (ip / 1e6) / div,
                     ((ic + iw) / 1e6) / div, (ic / 1e6) / div, (iw / 1e6) / div,
                     (iwf / 1e6) / div, (iwq / 1e6) / div, (unsigned long long)iwcnt);
            n = strlen(stats_text);
            stall_format_summary(stats_text + n, sizeof stats_text - n);
        }
        prof_views_created = 0;
        prof_tex_checks = prof_tex_samples = prof_tex_full = prof_tex_full_bytes = prof_tex_dyn = 0;
        uint64_t nf = s_iv_frames ? s_iv_frames : 1;
        s_last_cpu_exec_ms = (prof_exec / 1e6) / (double)nf;
        s_last_gpu_ms = (prof_gpu / 1e6) / (double)nf;
        s_last_draws = stat_draws / nf;
        s_has_iv_stats = true;
        s_iv_frames = 0;
        prof_exec = prof_draw = prof_sets = prof_vtx = prof_submit = prof_pre = prof_key = prof_dyn = prof_tex = prof_up = prof_gpu = 0;
    }
    stat_draws = stat_skipped = stat_postfx_culled = stat_passes = stat_dispatches = stat_dchained = stat_flushes = stat_wait_ns = 0;
    return stats_text;
}

void vk_get_forensic_stats(double *cpu_exec_ms, double *gpu_ms, uint64_t *draws) {
    uint64_t nf = s_iv_frames ? s_iv_frames : 1;
    if (cpu_exec_ms) *cpu_exec_ms = s_has_iv_stats ? s_last_cpu_exec_ms : ((prof_exec / 1e6) / (double)nf);
    if (gpu_ms) *gpu_ms = s_has_iv_stats ? s_last_gpu_ms : ((prof_gpu / 1e6) / (double)nf);
    if (draws) *draws = s_has_iv_stats ? s_last_draws : (stat_draws / nf);
}

void vk_get_frame_split_stats(double *guest_exec_ms, double *sync_wait_ms, double *present_ms, double *copy_fault_ms) {
    if (guest_exec_ms) *guest_exec_ms = atomic_load_explicit(&s_split_guest_ns, memory_order_relaxed) / 1e6;
    if (sync_wait_ms) *sync_wait_ms = atomic_load_explicit(&s_split_sync_ns, memory_order_relaxed) / 1e6;
    if (present_ms) *present_ms = atomic_load_explicit(&s_split_present_ns, memory_order_relaxed) / 1e6;
    if (copy_fault_ms) *copy_fault_ms = atomic_load_explicit(&s_split_copy_ns, memory_order_relaxed) / 1e6;
}

// Baked state changes and pass restarts invalidate the last pipeline; dynamic state does not.
static bool pipeline_dirty = true;
static uint64_t sbuf_gen = 1;
#ifdef __ANDROID__
static bool gres_init(void);
#endif

static void st_defaults(void) {
    pipeline_dirty = true;
    sbuf_gen++;
    memset(&st, 0, sizeof st);
    for (int i = 0; i < 16; i++) {
        st.viewport[i][2] = 1280; st.viewport[i][3] = 720;
        st.scissor[i][2] = 16384; st.scissor[i][3] = 16384;
        st.depth_range[i][1] = 1.0f;
    }
    st.channel_mask = 0xFFFFFFFF;
    st.stencil_mask[0] = st.stencil_mask[1] = 0xFF;
    st.stencil_vmask[0] = st.stencil_vmask[1] = 0xFF;
    st.ds[1] = 1; st.ds[2] = 2;
    st.poly[1] = 1; st.poly[2] = 2;
    for (int i = 0; i < 8; i++) { st.blend[i][1] = 2; st.blend[i][2] = 1; st.blend[i][3] = 2; st.blend[i][4] = 1; st.blend[i][5] = 1; st.blend[i][6] = 1; }
}

static uint32_t pipe_key_payload_size(void);

void vk_exec_init(void) {
    prof = 1;
#ifdef __ANDROID__
    extern void vk_memfd_probe(void);
    vk_memfd_probe();  // (LARECOMP_MEMFD_PROBE=1: memfd_probe.c)
    gcopy_mode = !g_vk.host_import && !getenv("LARECOMP_VK_NO_GCOPY");
    if (gcopy_mode) {
        bool have_arena = gres_init();
        LOG("[vk] shader global memory: %s (placed=%s, dmabuf=%s, fd=%s)\n",
            have_arena ? "persistent device-local host-visible coherent arena + dirty-range coalescing"
                       : "transient ring fallback",
            g_vk.map_placed ? "yes" : "no", g_vk.mem_dmabuf ? "yes" : "no", g_vk.mem_fd ? "yes" : "no");
    }
    extern bool vk_heap_file_asked(void);
    extern bool vk_driver_is_turnip(void);
    if (gcopy_mode && !g_vk.map_placed && !vk_heap_file_asked() && !(g_vk.mem_fd && vk_driver_is_turnip())) plat_write_tracking_enable(HEAP_BASE, HEAP_BASE + HEAP_MAX);
#endif
    if (prof) {
        prof_up_ns = 0;
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = SUBS * 2};
        if (vkCreateQueryPool(g_vk.dev, &qi, NULL, &prof_qp) != VK_SUCCESS) prof_qp = VK_NULL_HANDLE;
    }
    st_defaults();
    ryza_forensics_init();
    ryza_watch_init_heap(HEAP_BASE, HEAP_MAX);
    precompute_init();
    precompute_set_env(g_vk.driver_id, (g_vk.eds ? 1u : 0u) | (g_vk.eds2 ? 2u : 0u),
                       (uint32_t)pipe_key_payload_size());
}

void renderer_texture_scale(NvnTexture *t, float *sx, float *sy);
bool renderer_texture_presented(NvnTexture *t);
bool renderer_texture_first_write(NvnTexture *t);
bool renderer_texture_level_fresh(NvnTexture *t);
bool renderer_texture_frame_fresh(NvnTexture *t);
void renderer_texture_mark_presented(NvnTexture *t);
uint64_t renderer_present_count(void);
void renderer_save_texture_tex(TexBackend *b, const char *path);
static float pass_sx = 1, pass_sy = 1;
static float vp_sx = 1, vp_sy = 1, vp_ox = 0, vp_oy = 0;
static float tex_sc[2][64][2];
static uint32_t tex_wh[2][64][2];

// ================================================================== render passes
static VkFormat pass_color[8], pass_depth, pass_stencil;
static uint32_t pass_ncolor, pass_samples = 1, pass_w, pass_h;
static int debug_pass_no;

// Redundant-state filter: what draw() last set in the current command buffer, so unchanged pipeline binds, dynamic
// state and vertex / index buffer binds are not recorded again (a draw used to issue ~20 vkCmd* calls; most repeat the
// previous draw's). Forgotten (ss_forget) whenever something else may have recorded state: a new command buffer, a new
// render pass (present, ImGui, post-processing and copies all run between game passes) and the clear pipeline.
// Descriptor sets are not filtered: every draw writes new ones (sharing identical sets within a submission was tried:
// a third matched, but comparing them cost more than allocating and writing them on NVIDIA).
// LARECOMP_VK_STATE_FILTER=0: every draw sets everything, as before.
enum { SS_PIPE = 1 << 0, SS_DT = 1 << 1, SS_DW = 1 << 2, SS_DOP = 1 << 3, SS_STEN = 1 << 4, SS_SFACE0 = 1 << 5, SS_SFACE1 = 1 << 6,
       SS_BC = 1 << 7, SS_CULL = 1 << 8, SS_FF = 1 << 9, SS_TOPO = 1 << 10, SS_PRE = 1 << 11, SS_DBE = 1 << 12, SS_DB = 1 << 13,
       SS_VP = 1 << 14, SS_SC = 1 << 15, SS_IB = 1 << 16, SS_SETS = 1 << 17 };
static struct {
    uint32_t known;  // SS_* bits: the value below is what the command buffer has
    uint32_t vb_known;  // per vertex binding
    VkPipeline pipe;
    VkBool32 dt, dw, sten, pre, dbe;
    VkCompareOp dop;
    uint32_t sface[2][7];  // fail, pass, depth fail, compare, compare mask, write mask, reference
    float bc[4], db[3];
    VkCullModeFlags cull;
    VkFrontFace ff;
    VkPrimitiveTopology topo;
    VkViewport vp;
    VkRect2D sc;
    VkBuffer ib; VkDeviceSize io; VkIndexType it;
    VkBuffer vb[32]; VkDeviceSize vo[32];
    VkPipelineLayout layout; VkDescriptorSet sets[2];  // (SS_SETS: the graphics sets bound and their layout,
    uint32_t ndyn, dyn[64];                             // and their dynamic uniform buffer offsets)
} ss;
static int ss_on = -1;
static void ss_forget(void) { ss.known = 0; ss.vb_known = 0; }
static bool ss_enabled(void) {
    if (ss_on < 0) { const char *e = getenv("LARECOMP_VK_STATE_FILTER"); ss_on = !e || atoi(e) != 0; }
    return ss_on;
}
// true: the state must be recorded (and is remembered as known)
static inline bool ss_need(uint32_t bit, bool same) {
    if (ss_on && (ss.known & bit) && same) return false;
    ss.known |= bit;
    return true;
}

// ---- write-backs: GPU results the game's CPU reads from the texture's own memory
// On the Switch a render target's texels land in its memory, and BOTW reads some back on the CPU: the depth bounds
// it reduces on the GPU down to 3x3 (RGBA16F, view-space depth per screen region, read by f_10120fdc4 - shadow
// cascade fitting, most likely). We render into Vulkan images only, so the CPU read stale memory. Tiny color
// targets (one level, unscaled, up to WB_MAX bytes) are copied out at the end of their pass and swizzled into guest
// memory once the GPU is done (cq_resolve_done / each present). LARECOMP_NO_WRITEBACK=1: off;
// LARECOMP_LOG_WRITEBACK=1 (or =<width>): the targets.
static uint64_t wb_max(void) {  // (LARECOMP_WRITEBACK_MAX=<bytes>: a larger limit, for finding other read-backs)
    static uint64_t m;
    if (!m) { const char *e = getenv("LARECOMP_WRITEBACK_MAX"); m = e ? strtoull(e, NULL, 0) : 4096; }
    return m;
}
#define WB_MAX wb_max()
// Linear render targets (NVN flag 0x40, rows nvn_linear_rt_pitch apart; or 0x10, at the texture's stride) are
// written back whatever their size up to a slot: BOTW's terrain height tiles (8 levels of 256x256 R16) are drawn on
// the GPU and read by the CPU's height queries (f_100f841cc) - the feet's placement on the terrain (f_100d1a080) put
// Link and the NPCs into the ground without them. LARECOMP_WB_LINEAR=0: off. Up to 1 MB: a 512x512 RGBA8 linear
// target (1 MB, at 3e8449000 in a 1.9.0 run) the CPU reads to place the ground's fallen leaves was left out at 512 KB -
// it read zeros, and leaf patches came and went on any ground around Link (#168, 2026-11-03).
#define WB_LINEAR_MAX (1024u * 1024)
#define WB_SLOT (WB_MAX > WB_LINEAR_MAX ? WB_MAX : WB_LINEAR_MAX)
// Two pools of slots: WB_SMALL of WB_MAX bytes for the small targets, WB_BIG of WB_SLOT for the linear ones (the terrain
// heights). A 1.9.0 frame queues ~30 write-backs (1x1 to 24x24: exposure, depth bounds, the feet's 1x1 targets) and 32
// slots of 512 KB each - all of them sized for a terrain tile - were full every frame once its previous one was still
// on the GPU: the CPU waited for the GPU ~12 times a second, and the game stuttered (2026-10-27, 8,700 waits in 20
// minutes). Now four frames of small ones fit, in about as much memory as before.
#define WB_SMALL 128
#define WB_BIG 32
#define WB_SLOTS (WB_SMALL + WB_BIG)
typedef struct { uint64_t seq, addr, pitch, off, order; uint32_t wb, hb, bpb, bh, fmt, size; int16_t cache_slot; bool busy, raw_copy, cache_only; } WbEntry;  // (pitch: linear rows, 0: block-linear; off, size: its slot in wb_buf; order: when queued)
static WbEntry wb_ent[WB_SLOTS];
static int wb_next_small, wb_next_big;
static uint64_t wb_order;
#define WB_CACHE_MAX 8
#define WB_CACHE_MAX_BYTES 65536u
typedef struct {
    uint64_t src_addr;
    uint32_t width, height, fmt, size, hits;
    bool valid;
    uint8_t *data;
} WbRawCacheSlot;
static WbRawCacheSlot wb_cache[WB_CACHE_MAX];
static uint32_t wb_cache_cursor;
static int wb_strict_mode(void) {
    static int strict = -1;
    if (strict < 0) strict = getenv("LARECOMP_STRICT_WB_FINISH") != NULL ? 1 : 0;
    return strict;
}
static VkBuffer wb_buf;
static VmaAllocation wb_mem;
static uint8_t *wb_ptr;
static pthread_mutex_t wb_lock = PTHREAD_MUTEX_INITIALIZER;
static NvnTexture *wb_pass[8];
static int wb_npass;
static uint64_t stat_wb, stat_wb_dropped;
// The submission of the latest write-back queued: the sync lag's wait covers it (objects.c nvnSyncWait) - the CPU reads
// these right after that wait (the terrain heights the feet stand on, the water's colour), so they must have landed
static _Atomic uint64_t g_wb_seq;
uint64_t vk_last_writeback_seq(void) { return atomic_load(&g_wb_seq); }

static bool wb_on(void) {
    static int env_off = -1;
    if (env_off < 0) env_off = getenv("LARECOMP_NO_WRITEBACK") != NULL;
    if (env_off) return false;
#ifdef __ANDROID__
    // mhrise-arch v2 (use_return=false): skip automatic per-pass RT GPU->CPU write-back by default while
    // preserving explicit CMD_COPY_TEXTURE_TO_BUFFER / CMD_COPY_BUFFER_TO_BUFFER readbacks.
    return g_settings.gpu_writeback != 0;
#else
    return true;
#endif
}

static bool wb_eligible(NvnTexture *t, TexBackend *b, uint32_t lv) {
    if (!wb_on() || !t || !b || lv || t->depth > 1 || t->levels > 1 || t->layout.layers > 1 || b->samples > 1) return false;
    if (!(b->aspect & VK_IMAGE_ASPECT_COLOR_BIT) || b->width != t->width || b->height != t->height) return false;
    const FormatInfo *fi = t->layout.fmt;
    if (!fi || !fi->bpb || fi->bw != 1 || fi->bh != 1 || fi->bpb == 3) return false;
    static int only = -2;  // LARECOMP_WRITEBACK_FMT=<hex>: only targets of that format (bisecting)
    if (only == -2) only = getenv("LARECOMP_WRITEBACK_FMT") ? (int)strtol(getenv("LARECOMP_WRITEBACK_FMT"), NULL, 16) : -1;
    if (only >= 0 && t->format != (uint32_t)only && tegra_total_size(&t->layout) > 4096) return false;
    static int lin = -1;  // (linear targets too, up to a slot; LARECOMP_WB_LINEAR=0: not)
    if (lin < 0) lin = !getenv("LARECOMP_WB_LINEAR") || atoi(getenv("LARECOMP_WB_LINEAR"));
    {   // LARECOMP_WB_ADDR=<hex>[-<hex>][+...] (bisecting): targets at those addresses (or in those ranges) too, up to
        // a slot
        static uint64_t lo[16], hi[16];
        static int nwant = -1;
        if (nwant < 0) {
            nwant = 0;
            for (const char *e = getenv("LARECOMP_WB_ADDR"); e && *e && nwant < 16;) {
                lo[nwant] = hi[nwant] = strtoull(e, (char **)&e, 16);
                if (*e == '-') hi[nwant] = strtoull(e + 1, (char **)&e, 16);
                nwant++;
                while (*e == ',' || *e == '+') e++;
            }
        }
        for (int i = 0; i < nwant; i++)
            if (t->addr >= lo[i] && t->addr <= hi[i] && tegra_total_size(&t->layout) <= WB_SLOT) return true;
    }
    return t->addr >= HEAP_BASE && tegra_total_size(&t->layout) <= ((lin && (t->flags & 0x50)) ? WB_SLOT : WB_MAX);
}

static void wb_queue(NvnTexture *t) {
    TexBackend *b = t->backend;
    pthread_mutex_lock(&wb_lock);
    if (!wb_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                 .size = (VkDeviceSize)WB_MAX * WB_SMALL + (VkDeviceSize)WB_SLOT * WB_BIG,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &wb_buf, &wb_mem, &info));
        wb_ptr = info.pMappedData;
    }
    // (the slot by the copy's size: a small one when it fits WB_MAX, a big one else)
    const FormatInfo *qfi = t->layout.fmt;
    LevelLayout ql = tegra_level(&t->layout, 0);  // (wb_apply reads the level's padded blocks: the larger of the two)
    uint64_t qbpb = qfi ? qfi->bpb : 16, need = (uint64_t)t->width * t->height * qbpb, padded = (uint64_t)ql.wb * ql.hb * qbpb;
    bool small = (need > padded ? need : padded) <= WB_MAX;
    int *next = small ? &wb_next_small : &wb_next_big;
    int base = small ? 0 : WB_SMALL, count = small ? WB_SMALL : WB_BIG;
    WbEntry *e = &wb_ent[base + *next];
    if (e->busy) {
        // Every slot still waits for the GPU. Dropped, the target's texels never reached memory: a tower's cutscene
        // draws the region's terrain height tiles (8 levels of 256x256 a tile) in a burst, the heights stayed stale and
        // the terrain sampled from that memory stood up in "curtains" until the area loaded again (2026-10-26). Now the
        // GPU is waited for up to the slot's submission and the slot's write-back lands first. LARECOMP_WB_DROP=1: dropped,
        // as before.
        static int drop = -1;
        if (drop < 0) drop = getenv("LARECOMP_WB_DROP") != NULL;
        stat_wb_dropped++;
        static int nlog;
        if (nlog++ < 40 || !(stat_wb_dropped & 255))
            LOG("[vk] write-back slots full (%llu so far): %s the GPU (submission %llu)\n", (unsigned long long)stat_wb_dropped,
                drop ? "dropped, not waiting for" : "waiting for", (unsigned long long)e->seq);
        if (drop) { pthread_mutex_unlock(&wb_lock); return; }
        uint64_t seq = e->seq;
        pthread_mutex_unlock(&wb_lock);
        if (seq >= vk_pending_seq()) renderer_submit();  // (its copy is in the work being recorded: send it)
        wait_why = "write-back slots full";
        vk_wait_seq(seq);  // (lands the finished write-backs: cq_resolve_done -> wb_apply)
        wb_apply(seq);
        pthread_mutex_lock(&wb_lock);
        e = &wb_ent[base + *next];
        if (e->busy) { pthread_mutex_unlock(&wb_lock); return; }  // (should not happen: still busy after the wait)
    }
    int slot = *next;
    *next = (*next + 1) % count;
    uint64_t off = small ? (uint64_t)slot * WB_MAX : (uint64_t)WB_MAX * WB_SMALL + (uint64_t)slot * WB_SLOT;
    const FormatInfo *fi = t->layout.fmt;
    LevelLayout l = tegra_level(&t->layout, 0);
    extern uint64_t nvn_linear_rt_pitch(uint64_t row_bytes);
    *e = (WbEntry){.seq = submit_seq + 1, .addr = t->addr, .wb = l.wb, .hb = l.hb, .bpb = fi->bpb,
                   .pitch = (t->flags & 0x10) ? t->stride : (t->flags & 0x40) ? nvn_linear_rt_pitch((uint64_t)l.wb * fi->bpb) : 0,
                   .bh = l.block_height_log2, .fmt = t->format, .off = off, .size = small ? WB_MAX : WB_SLOT,
                   .order = ++wb_order, .cache_slot = -1, .busy = true, .raw_copy = false, .cache_only = false};
    atomic_fetch_add_explicit(&wb_busy_count, 1, memory_order_release);
    atomic_fetch_add_explicit(&wb_guest_busy_count, 1, memory_order_release);
    atomic_store(&g_wb_seq, e->seq);
    pthread_mutex_unlock(&wb_lock);
    {   // LARECOMP_LOG_WB_FRAME=<n>: every write-back of every n-th frame - size, format, flags, submission (the frame's
        // submissions: nvnSyncWait's [synclag-frame] line), to tell which ones the CPU needs before the next frame
        static int every = -1;
        if (every < 0) every = getenv("LARECOMP_LOG_WB_FRAME") ? atoi(getenv("LARECOMP_LOG_WB_FRAME")) : 0;
        if (every > 0 && renderer_present_count() % (uint64_t)every == 0)
            LOG("[wb-frame] %llu: %ux%u f%#x flags %#x at %llx, submission %llu\n", (unsigned long long)renderer_present_count(),
                t->width, t->height, t->format, t->flags, (unsigned long long)t->addr, (unsigned long long)e->seq);
    }
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkBufferImageCopy c = {.bufferOffset = (VkDeviceSize)off, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent = {t->width, t->height, 1}};
    vkCmdCopyImageToBuffer(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, wb_buf, 1, &c);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                           .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    stat_wb++;
    static int nlog;  // LARECOMP_LOG_WRITEBACK=1: the targets written back
    static int lw = -2;  // (=<w> > 1: only targets that wide)
    if (lw == -2) lw = getenv("LARECOMP_LOG_WRITEBACK") ? atoi(getenv("LARECOMP_LOG_WRITEBACK")) : -1;
    static uint64_t seen[256];  // (each target once: address and size)
    uint64_t key = t->addr ^ ((uint64_t)t->width << 48) ^ ((uint64_t)t->height << 36) ^ ((uint64_t)t->format << 58);
    bool fresh = true;
    for (int i = 0; i < nlog && i < 256; i++) if (seen[i] == key) { fresh = false; break; }
    if (lw >= 0 && fresh && (lw <= 1 || (int)t->width == lw) && nlog < 256 && (seen[nlog++] = key, 1))
        LOG("[vk] write-back %ux%u f%#x at %llx (submission %llu)\n", t->width, t->height, t->format,
            (unsigned long long)t->addr, (unsigned long long)e->seq);
}

static void wb_apply(uint64_t done) {
    if (!wb_ptr || atomic_load_explicit(&wb_busy_count, memory_order_acquire) == 0) return;
    pthread_mutex_lock(&wb_lock);
    // In the order they were queued, not the slots': once the 128 small slots wrapped, a target written back twice
    // (a frame's and the next one's, both landed) took the older texels last - the water turned white and Link's feet
    // sank, with the sync lag off too (2026-10-27, 0.2.1 / issue #43: the 32-slot ring was full every frame, and its
    // wait kept them in order)
    int ready[WB_SLOTS], nready = 0;
    for (int i = 0; i < WB_SLOTS; i++) {
        if (!wb_ent[i].busy || wb_ent[i].seq > done) continue;
        int k = nready++;
        for (; k > 0 && wb_ent[ready[k - 1]].order > wb_ent[i].order; k--) ready[k] = ready[k - 1];
        ready[k] = i;
    }
    for (int r = 0; r < nready; r++) {
        WbEntry *e = &wb_ent[ready[r]];
        vmaInvalidateAllocation(g_vk.vma, wb_mem, (VkDeviceSize)e->off, e->size);
        if (e->raw_copy) {
            if (!e->cache_only && e->addr)
                memcpy((uint8_t *)(uintptr_t)e->addr, wb_ptr + (size_t)e->off, e->size);
            if (e->cache_slot >= 0 && e->cache_slot < WB_CACHE_MAX) {
                WbRawCacheSlot *cs = &wb_cache[e->cache_slot];
                if (cs->data && cs->size == e->size && e->size <= WB_CACHE_MAX_BYTES) {
                    memcpy(cs->data, wb_ptr + (size_t)e->off, e->size);
                    cs->valid = true;
                }
            }
        } else if (e->pitch)
            for (uint32_t y = 0; y < e->hb; y++)
                memcpy((uint8_t *)(uintptr_t)(e->addr + y * e->pitch), wb_ptr + (size_t)e->off + (size_t)y * e->wb * e->bpb, (size_t)e->wb * e->bpb);
        else tegra_swizzle(wb_ptr + (size_t)e->off, (uint8_t *)(uintptr_t)e->addr, e->wb, e->hb, 1, e->bpb, e->bh, 0);
        {   // LARECOMP_LOG_WB_NAN=1: the auto exposure's small targets - inf / NaN in them, and a black frame (the
            // 2x2 luminance of the previous image near 0) with the 12x1 parameters and the 1x1 average at that point
            static int on = -1;
            if (on < 0) on = getenv("LARECOMP_LOG_WB_NAN") != NULL;
            static float p12[12][3], p1[3];
            const uint8_t *px = wb_ptr + (size_t)e->off;
            if (on && !e->raw_copy && e->fmt == 0x3f && e->hb == 1 && (e->wb == 12 || e->wb == 1)) {  // R11G11B10F
                for (uint32_t k = 0; k < e->wb; k++) {
                    uint32_t v = ((const uint32_t *)px)[k];
                    uint32_t m[3] = {v & 63, (v >> 11) & 63, (v >> 22) & 31}, x[3] = {(v >> 6) & 31, (v >> 17) & 31, (v >> 27) & 31};
                    for (int ch = 0; ch < 3; ch++) {
                        float mb = ch == 2 ? 32.0f : 64.0f;
                        float f = x[ch] == 31 ? (m[ch] ? NAN : INFINITY) : x[ch] == 0 ? m[ch] / mb * 6.1035156e-05f
                                                                                   : ldexpf(1.0f + m[ch] / mb, (int)x[ch] - 15);
                        if (e->wb == 12) p12[k][ch] = f; else p1[ch] = f;
                        if (!isfinite(f)) {
                            static uint64_t last;
                            if (renderer_present_count() != last) {
                                last = renderer_present_count();
                                LOG("[wb] %ux1 texel %u ch %d not finite, frame %llu\n", e->wb, k, ch, (unsigned long long)last);
                            }
                        }
                    }
                }
            }
            if (on && !e->raw_copy && e->fmt == 0x5 && e->wb == 2 && e->hb == 2) {  // R16F: the previous image's luminance
                const _Float16 *h = (const _Float16 *)px;
                float avg = ((float)h[0] + (float)h[1] + (float)h[2] + (float)h[3]) / 4;
                static uint64_t last;
                uint64_t fr = renderer_present_count();
                if (fr > 1500 && (avg < 0.02f || !isfinite(avg)) && fr - last > 30) {
                    last = fr;
                    LOG("[wb] dark frame %llu: lum2x2 %g %g %g %g | 1x1 %g %g %g\n", (unsigned long long)fr, (double)h[0], (double)h[1],
                        (double)h[2], (double)h[3], p1[0], p1[1], p1[2]);
                    for (int k = 0; k < 12; k++) LOG("[wb]   p12[%d] %g %g %g\n", k, p12[k][0], p12[k][1], p12[k][2]);
                }
            }
        }
        bool was_guest = !e->cache_only;
        e->busy = false;
        atomic_fetch_sub_explicit(&wb_busy_count, 1, memory_order_release);
        if (was_guest)
            atomic_fetch_sub_explicit(&wb_guest_busy_count, 1, memory_order_release);
    }
    pthread_mutex_unlock(&wb_lock);
}

uint32_t vk_wb_pending_count(void) {
    return atomic_load_explicit(&wb_busy_count, memory_order_acquire);
}

uint32_t vk_wb_guest_pending_count(void) {
    return atomic_load_explicit(&wb_guest_busy_count, memory_order_acquire);
}

void vk_wb_apply_done(uint64_t done) {
    if (done) wb_apply(done);
}

bool vk_wb_has_range(uint64_t base, uint64_t size, uint64_t *max_seq_out) {
    if (!size || atomic_load_explicit(&wb_guest_busy_count, memory_order_acquire) == 0) return false;
    uint64_t end = (base <= UINT64_MAX - size) ? base + size : UINT64_MAX;
    bool hit = false;
    uint64_t max_seq = 0;
    pthread_mutex_lock(&wb_lock);
    for (int i = 0; i < WB_SLOTS; i++) {
        const WbEntry *e = &wb_ent[i];
        if (!e->busy || e->cache_only || !e->addr || !e->size) continue;
        uint64_t e_end = (e->addr <= UINT64_MAX - (uint64_t)e->size) ? e->addr + (uint64_t)e->size : UINT64_MAX;
        if (e->addr < end && base < e_end) {
            hit = true;
            if (e->seq > max_seq) max_seq = e->seq;
        }
    }
    pthread_mutex_unlock(&wb_lock);
    if (hit && max_seq_out) *max_seq_out = max_seq;
    return hit;
}

static bool wb_queue_raw_copy(VkCommandBuffer cb, VkImage srcimg, const VkBufferImageCopy *c_in,
                              uint64_t dst, uint64_t total, const NvnTexture *t) {
    if (!total || total > 65536 || total > WB_SLOT) return false;
    uint64_t src_addr = t ? t->addr : 0;
    uint32_t w = t ? t->width : 0, h = t ? t->height : 0, fmt = t ? t->format : 0;
    pthread_mutex_lock(&wb_lock);
    if (!wb_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                 .size = (VkDeviceSize)WB_MAX * WB_SMALL + (VkDeviceSize)WB_SLOT * WB_BIG,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &wb_buf, &wb_mem, &info));
        wb_ptr = info.pMappedData;
    }
    bool small = total <= WB_MAX;
    int *next = small ? &wb_next_small : &wb_next_big;
    int base = small ? 0 : WB_SMALL, count = small ? WB_SMALL : WB_BIG;
    WbEntry *e = &wb_ent[base + *next];
    if (e->busy) {
        uint64_t seq = e->seq;
        if (seq >= vk_pending_seq()) {
            pthread_mutex_unlock(&wb_lock);
            return false;
        }
        pthread_mutex_unlock(&wb_lock);
        wait_why = "write-back slots full";
        vk_wait_seq(seq);
        wb_apply(seq);
        pthread_mutex_lock(&wb_lock);
        e = &wb_ent[base + *next];
        if (e->busy) {
            pthread_mutex_unlock(&wb_lock);
            return false;
        }
    }
    int slot = *next;
    *next = (*next + 1) % count;
    uint64_t off = small ? (uint64_t)slot * WB_MAX : (uint64_t)WB_MAX * WB_SMALL + (uint64_t)slot * WB_SLOT;

    int cache_slot = -1;
    if (src_addr != 0 && total <= WB_CACHE_MAX_BYTES) {
        int found = -1, empty = -1;
        for (int k = 0; k < WB_CACHE_MAX; k++) {
            const WbRawCacheSlot *cs = &wb_cache[k];
            if (cs->src_addr == src_addr && cs->width == w && cs->height == h &&
                cs->fmt == fmt && cs->size == (uint32_t)total) {
                found = k;
                break;
            }
            if (!cs->src_addr && empty < 0) empty = k;
        }
        if (found >= 0) {
            if (wb_cache[found].hits < 1000u) wb_cache[found].hits++;
            cache_slot = found;
        } else {
            int k = empty >= 0 ? empty : (int)(wb_cache_cursor++ % WB_CACHE_MAX);
            uint8_t *buf = wb_cache[k].data;
            if (!buf) buf = malloc(WB_CACHE_MAX_BYTES);
            wb_cache[k] = (WbRawCacheSlot){
                .src_addr = src_addr, .width = w, .height = h, .fmt = fmt,
                .size = (uint32_t)total, .hits = 1, .valid = false, .data = buf};
            cache_slot = k;
        }
    }

    bool use_cache = (cache_slot >= 0 && wb_cache[cache_slot].hits >= 3u &&
                      wb_cache[cache_slot].valid && wb_cache[cache_slot].data &&
                      !wb_strict_mode() && dst >= HEAP_BASE);
    if (use_cache) {
        memcpy((void *)(uintptr_t)dst, wb_cache[cache_slot].data, (size_t)total);
        *e = (WbEntry){.seq = submit_seq + 1, .addr = 0, .off = off, .size = (uint32_t)total,
                       .fmt = fmt, .order = ++wb_order, .cache_slot = (int16_t)cache_slot,
                       .busy = true, .raw_copy = true, .cache_only = true};
        atomic_fetch_add_explicit(&wb_busy_count, 1, memory_order_release);
    } else {
        *e = (WbEntry){.seq = submit_seq + 1, .addr = dst, .off = off, .size = (uint32_t)total,
                       .fmt = fmt, .order = ++wb_order, .cache_slot = (int16_t)cache_slot,
                       .busy = true, .raw_copy = true, .cache_only = false};
        atomic_store(&g_wb_seq, e->seq);
        atomic_fetch_add_explicit(&wb_busy_count, 1, memory_order_release);
        atomic_fetch_add_explicit(&wb_guest_busy_count, 1, memory_order_release);
    }
    uint64_t out_seq = e->seq;
    pthread_mutex_unlock(&wb_lock);

    VkBufferImageCopy c = *c_in;
    c.bufferOffset = (VkDeviceSize)off;
    vkCmdCopyImageToBuffer(cb, srcimg, VK_IMAGE_LAYOUT_GENERAL, wb_buf, 1, &c);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                           .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    static int nraw;
    if (nraw++ < 5) {
        LOG("[vk] async tex->buf readback %ux%u f%#x %llu bytes src=%llx -> %llx (seq %llu)\n",
            w, h, fmt, (unsigned long long)total, (unsigned long long)src_addr,
            (unsigned long long)dst, (unsigned long long)out_seq);
    }
    static int ncache_log;
    if (use_cache && ncache_log < 3) {
        ncache_log++;
        LOG("[vk] steady-wb shadow cache active: %ux%u f%#x %llu bytes src=%llx dst=%llx (seq %llu)\n",
            w, h, fmt, (unsigned long long)total, (unsigned long long)src_addr,
            (unsigned long long)dst, (unsigned long long)out_seq);
    }
    return true;
}

TexBackend *g_dump_sampled;  // (LARECOMP_DUMP_SAMPLED: the texture to dump after the pass)
NvnTexture *g_pass_t0;  // (the open pass's first color target and its layer: LARECOMP_DUMP_AFTER_LAYER)
int g_pass_layer;
static void dump_layers_raw(TexBackend *b) {  // every layer, level 0, as stored (R8 / R16 / RGBA8 / RGBA16F...)
    uint32_t bpp = b->format == VK_FORMAT_R16_UNORM || b->format == VK_FORMAT_R16_SFLOAT ? 2 : b->format == VK_FORMAT_R8_UNORM ? 1
                 : b->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4;
    uint32_t nl = b->layers ? b->layers : 1;
    uint32_t lvl = getenv("LARECOMP_DUMP_SAMPLED_LEVEL") ? (uint32_t)atoi(getenv("LARECOMP_DUMP_SAMPLED_LEVEL")) : 0;
    if (lvl >= b->levels) lvl = 0;
    uint32_t w = b->width >> lvl ? b->width >> lvl : 1, h = b->height >> lvl ? b->height >> lvl : 1;
    uint64_t one = (uint64_t)w * h * bpp;
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkSpan out = vk_readback(one * nl);
    for (uint32_t l = 0; l < nl; l++) {
        VkBufferImageCopy c = {.bufferOffset = out.off + one * l, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lvl, l, 1},
                               .imageExtent = {w, h, 1}};
        vkCmdCopyImageToBuffer(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
    }
    renderer_flush();
    vk_readback_ready(one * nl);
    for (uint32_t l = 0; l < nl; l++) {
        char p[128];
        snprintf(p, sizeof p, "build/sampled_%ux%u_L%u.raw", b->width, b->height, l);
        FILE *f = fopen(p, "wb");
        if (f) { fwrite((const uint8_t *)out.ptr + one * l, 1, one, f); fclose(f); }
    }
    LOG("[vk] dumped %u layers of %ux%u vkformat %d (%u bytes a texel)\n", nl, b->width, b->height, (int)b->format, bpp);
}
// (diagnosis) LARECOMP_WATCH_TEXADDR's texture, every layer of every level, as stored: build/watch_L<layer>_lv<level>.raw,
// when the file dump_watch appears next to the data folder (adb can write there: touch files/dump_watch) - its contents
// at the moment something looks wrong on screen (the terrain height atlas after a tower's cutscene). Checked every 30
// frames; the file's change time, so each touch dumps once.
void vk_dump_watch_frame(void) {
    extern uint64_t nvn_watch_texaddr(void);
    extern NvnTexture *vk_texture_at(uint64_t addr);
    static uint64_t n;
    static time_t last;
    uint64_t wa = nvn_watch_texaddr();
    if (!wa || ++n % 30) return;
    struct stat sb;
    if (stat("../dump_watch", &sb) || sb.st_mtime == last) return;
    last = sb.st_mtime;
    NvnTexture *t = vk_texture_at(wa);
    TexBackend *b = t ? t->backend : NULL;
    if (!b || !b->image) { LOG("[vk] dump_watch: no texture at %llx\n", (unsigned long long)wa); return; }
    uint32_t bpp = b->format == VK_FORMAT_R16_UNORM || b->format == VK_FORMAT_R16_SFLOAT ? 2 : b->format == VK_FORMAT_R8_UNORM ? 1
                 : b->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4;
    uint32_t nl = b->layers ? b->layers : 1;
    for (uint32_t lv = 0; lv < b->levels; lv++) {
        uint32_t w = b->width >> lv ? b->width >> lv : 1, h = b->height >> lv ? b->height >> lv : 1;
        uint64_t one = (uint64_t)w * h * bpp;
        VkCommandBuffer cb = vk_cmd();
        vk_end_pass();
        vk_full_barrier(cb);
        VkSpan out = vk_readback(one * nl);
        for (uint32_t l = 0; l < nl; l++) {
            VkBufferImageCopy c = {.bufferOffset = out.off + one * l, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lv, l, 1},
                                   .imageExtent = {w, h, 1}};
            vkCmdCopyImageToBuffer(vk_cmd(), b->image, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
        }
        renderer_flush();
        vk_readback_ready(one * nl);
        for (uint32_t l = 0; l < nl; l++) {
            char p[128];
            snprintf(p, sizeof p, "build/watch_L%u_lv%u.raw", l, lv);
            FILE *f = fopen(p, "wb");
            if (f) { fwrite((const uint8_t *)out.ptr + one * l, 1, one, f); fclose(f); }
        }
    }
    LOG("[vk] dump_watch frame %llu: %ux%u, %u layers, %u levels, vkformat %d (%u bytes a texel)\n",
        (unsigned long long)renderer_present_count(), b->width, b->height, nl, b->levels, (int)b->format, bpp);
}
static void vk_end_pass_at(int line);
static void save_texture_raw(TexBackend *b, const char *path);
static TexBackend *pass_dump_b;  // (debug frame) the color target the open pass draws into
static uint32_t pass_dump_layer = ~0u;  // (a depth-only pass: its depth target's layer, dumped as red)
void vk_end_pass(void) { vk_end_pass_at(0); }
#define vk_end_pass() vk_end_pass_at(__LINE__)
static void vk_end_pass_at(int line) {
    if (!in_pass) return;
    if (prof && line < 4096) prof_end_line[line]++;
    vk_end_rendering(vk_cmd());
    in_pass = false;
    if (pending_frag_barrier) {
        pending_frag_barrier = false;
        Sub *s_ = sub();
        if (s_->main_begun && !s_->barrier_clean) vk_frag_barrier(s_->main);
    }
    {   extern TexBackend *g_dump_sampled;
        if (g_dump_sampled) { TexBackend *db = g_dump_sampled; g_dump_sampled = NULL; dump_layers_raw(db); }
    }
    {   // LARECOMP_DUMP_AFTER_LAYER=<n>: the watched texture's layers (level 0) right after the first pass into layer n
        extern NvnTexture *g_pass_t0; extern int g_pass_layer;
        extern uint64_t nvn_watch_texaddr(void);
        static int want = -2;
        if (want == -2) want = getenv("LARECOMP_DUMP_AFTER_LAYER") ? atoi(getenv("LARECOMP_DUMP_AFTER_LAYER")) : -1;
        uint64_t wa = want >= 0 ? nvn_watch_texaddr() : 0;
        if (wa && g_pass_t0 && g_pass_t0->addr == wa && g_pass_layer == want && g_pass_t0->backend) {
            LOG("[vk] after the first pass into layer %d (frame %llu):\n", want, (unsigned long long)renderer_present_count());
            want = -1;
            dump_layers_raw((TexBackend *)g_pass_t0->backend);
        }
    }
    for (int i = 0; i < wb_npass; i++) wb_queue(wb_pass[i]);
    wb_npass = 0;
    {   // (diagnosis) LARECOMP_DEBUG_WAIT_PASSES=<first>-<last>: in debug frames, the GPU finishes the work so far
        // after each of those passes (numbered from 0 each frame) - what the pass dumps do, without the dumps
        static int wa = -2, wz;
        if (wa == -2) {
            wa = -1;
            const char *e = getenv("LARECOMP_DEBUG_WAIT_PASSES");
            if (e && sscanf(e, "%d-%d", &wa, &wz) != 2) wa = -1;
        }
        static uint64_t wframe = ~0ull;
        static int wno;
        if (g_debug_frame && wa >= 0) {
            if (wframe != renderer_present_count()) wframe = renderer_present_count(), wno = 0;
            if (wno >= wa && wno <= wz) renderer_flush();
            wno++;
        }
    }
    // (the pass's own first color target: by now st.rt may already name the next pass's)
    static int nodump = -1;  // LARECOMP_DEBUG_NO_PASSES=1: the draw log alone (each dump waits for the GPU: timing changes)
    if (nodump < 0) nodump = getenv("LARECOMP_DEBUG_NO_PASSES") != NULL;
    if (g_debug_frame && pass_dump_b && !nodump) {
        char path[256];
        static uint64_t debug_pass_frame = ~0ull;
        static int multi = -1;
        if (multi < 0) multi = getenv("LARECOMP_DEBUG_FRAMES") != NULL;
        if (multi && renderer_present_count() != debug_pass_frame) { debug_pass_frame = renderer_present_count(); debug_pass_no = 0; }
        if (multi) snprintf(path, sizeof path, "build/pass_%llu_%03d.png", (unsigned long long)debug_pass_frame, debug_pass_no++);
        else snprintf(path, sizeof path, "build/pass_%03d.png", debug_pass_no++);
        TexBackend *b = pass_dump_b;
        pass_dump_b = NULL;
        extern uint32_t vk_dump_depth_layer;
        vk_dump_depth_layer = pass_dump_layer;
        renderer_save_texture_tex(b, path);
        vk_dump_depth_layer = ~0u;
        static int raw = -1;
        if (raw < 0) raw = getenv("LARECOMP_DEBUG_RAW_PASSES") != NULL;
        if (raw && pass_dump_layer == ~0u) save_texture_raw(b, path);
    }
}

static uint32_t level_extent(uint32_t v, uint32_t lv) { v >>= lv; return v ? v : 1; }
static int rt_kind(uint32_t f);

// The frame the 3D scene's G-buffer was last drawn in (a pass of 3+ scene-sized targets with depth): widescreen.c
// keeps the title screen and loading screens - no scene - at 16:9
static volatile uint64_t g_scene_frame;
uint64_t vk_scene_frame(void) { return g_scene_frame; }

static VkRect2D scissor_rect(void);
// mhrise-arch: track last depth clear value (0.0 reverse-Z vs 1.0 standard-Z) for Adreno fast_depth LRZ preservation
static float g_last_depth_clear = 1.0f;

typedef struct {
    uint8_t colors_written;
    uint8_t colors_discarded;
    bool depth_written;
    bool depth_discarded;
    bool stencil_written;
    bool has_draw;
    bool any_clear;
    bool closed_cleanly;
    bool tight_valid;
    int32_t min_x, min_y, max_x, max_y;
} PassWriteScan;

static uint64_t stat_tight_render_area;

// mhrise-arch (executor.cpp scan_pass): scan forward in the current command list to identify untouched or
// discarded render targets AND union draw scissor/viewport bounds for tight Adreno GMEM renderArea.
static PassWriteScan scan_pass_writes(const CmdRec *start, int ncolor, float sx, float sy) {
    PassWriteScan ps;
    memset(&ps, 0, sizeof ps);
    ps.min_x = INT32_MAX;
    ps.min_y = INT32_MAX;
    ps.max_x = INT32_MIN;
    ps.max_y = INT32_MIN;
    if (!start) return ps;
    uint32_t cmask = st.channel_mask;
    uint8_t ds0 = st.ds[0], ds1 = st.ds[1], ds3 = st.ds[3];
    uint32_t smask = (st.stencil_mask[0] | st.stencil_mask[1]) & 0xFFu;
    int32_t sc[4] = {st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3]};
    float vp[4] = {st.viewport[0][0], st.viewport[0][1], st.viewport[0][2], st.viewport[0][3]};
    bool tight_ok = true;
    const CmdRec *q = start;
    for (int step = 0; step < 256 && q && q->size; step++) {
        const uint8_t *qx = (const uint8_t *)(q + 1);
        switch (q->op) {
        case CMD_END:
        case CMD_CALL:
            // End of command list or nested call: cannot prove pass ends here; stay conservative.
            return ps;
        case CMD_SET_RENDER_TARGETS:
        case CMD_DISPATCH:
        case CMD_DISPATCH_INDIRECT:
        case CMD_COPY_BUFFER_TO_BUFFER:
        case CMD_COPY_BUFFER_TO_TEXTURE:
        case CMD_COPY_TEXTURE_TO_BUFFER:
        case CMD_COPY_TEXTURE_TO_TEXTURE:
        case CMD_DOWNSAMPLE:
        case CMD_RESOLVE_DEPTH:
        case CMD_CLEAR_TEXTURE:
        case CMD_FENCE_SYNC:
            ps.closed_cleanly = true;
            ps.tight_valid = tight_ok && ps.has_draw && ps.min_x < ps.max_x && ps.min_y < ps.max_y;
            return ps;
        case CMD_BIND_CHANNEL_MASK:
            memcpy(&cmask, qx, 4);
            break;
        case CMD_BIND_DEPTH_STENCIL:
            ds0 = qx[0]; ds1 = qx[1]; ds3 = qx[3];
            break;
        case CMD_SET_STENCIL:
            if (q->x[6] == 1 && (q->x[0] & 3)) smask |= (uint32_t)(q->x[1] & 0xFFu);
            break;
        case CMD_SET_SCISSORS:
            if (q->x[0] == 0 && q->x[1] >= 1) memcpy(sc, qx, 16);
            break;
        case CMD_SET_VIEWPORTS:
            if (q->x[0] == 0 && q->x[1] >= 1) memcpy(vp, qx, 16);
            break;
        case CMD_CLEAR_COLOR:
            ps.any_clear = true;
            if (q->x[0] < 8 && (q->x[2] & 0xFu)) ps.colors_written |= (uint8_t)(1u << q->x[0]);
            break;
        case CMD_CLEAR_DEPTH_STENCIL:
            ps.any_clear = true;
            if (q->x[0] != 0) ps.depth_written = true;
            if (q->x[2] != 0) ps.stencil_written = true;
            break;
        case CMD_DISCARD_COLOR:
            if (q->x[0] < 8) ps.colors_discarded |= (uint8_t)(1u << q->x[0]);
            break;
        case CMD_DISCARD_DEPTH_STENCIL:
            ps.depth_discarded = true;
            break;
        case CMD_DRAW_ARRAYS:
        case CMD_DRAW_ELEMENTS:
        case CMD_DRAW_ARRAYS_INDIRECT:
        case CMD_DRAW_ELEMENTS_INDIRECT:
        case CMD_DRAW_TEXTURE:
            ps.has_draw = true;
            for (int i = 0; i < ncolor && i < 8; i++) {
                if ((cmask >> (i * 4)) & 0xFu) ps.colors_written |= (uint8_t)(1u << i);
            }
            if (ds0 && ds1) ps.depth_written = true;
            if (ds3 && smask) ps.stencil_written = true;
            if (tight_ok) {
                if (q->op == CMD_DRAW_TEXTURE) {
                    tight_ok = false;
                } else {
                    double vx0 = floor((double)vp[0] * (double)sx);
                    double vy0 = floor((double)vp[1] * (double)sy);
                    double vx1 = ceil(((double)vp[0] + (double)vp[2]) * (double)sx);
                    double vy1 = ceil(((double)vp[1] + (double)vp[3]) * (double)sy);
                    double sx0 = floor((double)sc[0] * (double)sx);
                    double sy0 = floor((double)sc[1] * (double)sy);
                    double sx1 = sc[2] >= 16384 ? vx1 : ceil(((double)sc[0] + (double)sc[2]) * (double)sx);
                    double sy1 = sc[3] >= 16384 ? vy1 : ceil(((double)sc[1] + (double)sc[3]) * (double)sy);
                    double x0 = vx0 > sx0 ? vx0 : sx0;
                    double y0 = vy0 > sy0 ? vy0 : sy0;
                    double x1 = vx1 < sx1 ? vx1 : sx1;
                    double y1 = vy1 < sy1 ? vy1 : sy1;
                    if (x1 > x0 && y1 > y0 && x0 >= -16384.0 && y0 >= -16384.0 && x1 <= 16384.0 && y1 <= 16384.0) {
                        int32_t ix0 = (int32_t)x0, iy0 = (int32_t)y0, ix1 = (int32_t)x1, iy1 = (int32_t)y1;
                        if (ix0 < ps.min_x) ps.min_x = ix0;
                        if (iy0 < ps.min_y) ps.min_y = iy0;
                        if (ix1 > ps.max_x) ps.max_x = ix1;
                        if (iy1 > ps.max_y) ps.max_y = iy1;
                    } else {
                        tight_ok = false;
                    }
                }
            }
            break;
        default:
            break;
        }
        q = (const CmdRec *)((const uint8_t *)q + q->size);
    }
    return ps;
}

static void begin_pass(void) {
    if (in_pass && !st.rt_dirty) return;
    uint32_t prev_ncolor = pass_ncolor, prev_samples = pass_samples;
    VkFormat prev_color[8], prev_depth = pass_depth, prev_stencil = pass_stencil;
    memcpy(prev_color, pass_color, sizeof prev_color);
    vk_end_pass();
    if (st.rt.depth && st.rt.ncolor >= 3 && st.rt.color[0] && vk_texture_scale_group(st.rt.color[0]) == RS_SCENE) {
        g_scene_frame = renderer_present_count();
        static float last_w, last_h;  // (LARECOMP_LOG_SCENE=1: the game's dynamic resolution, the G-buffer's size)
        static int log_scene = -1;
        if (log_scene < 0) log_scene = getenv("LARECOMP_LOG_SCENE") != NULL;
        if (log_scene && (st.viewport[0][2] != last_w || st.viewport[0][3] != last_h))
            LOG("[scene] frame %llu: viewport %.0f x %.0f of %u x %u\n", (unsigned long long)g_scene_frame, st.viewport[0][2],
                st.viewport[0][3], st.rt.color[0]->width, st.rt.color[0]->height);
        last_w = st.viewport[0][2], last_h = st.viewport[0][3];
    }
#ifdef __ANDROID__
    {   // LARECOMP_VK_ASYNC: the GPU starts on a frame while the render thread still translates the rest of it - a
        // submission at a pass boundary (no pass split: on a tiler that would store and reload its tiles) once
        // LARECOMP_VK_CHUNK_US of translation has gone by. Translating a whole frame and then running it on the GPU
        // (~6 + ~11 ms) was the frame's critical path: the game waits on the previous frame's fence.
        extern bool vk_async_on(void);
        static long chunk = -1;
        if (chunk < 0) {
            // (not on Qualcomm's driver: its render thread is slow - ~12 ms a frame in the copy mode - so the GPU sat
            // idle between the chunks, and the game, timing its frames on the GPU from start to end, saw the gaps as
            // GPU time and stayed at 30 even indoors; a whole frame at once, it chose 60 there)
            extern bool vk_driver_is_qualcomm(void);
            extern bool vk_driver_is_turnip(void);
            const char *e = getenv("LARECOMP_VK_CHUNK_US");
            bool is_adreno = vk_driver_is_qualcomm() || vk_driver_is_turnip();
            chunk = e ? atol(e) : is_adreno ? 0 : 2000;
        }
        extern int vk_ab(const char *what);
        long ch = chunk > 0 && AB("chunk") == 1 ? 500 : chunk;
        if (ch > 0 && vk_async_on() && last_submit_ns && SDL_GetTicksNS() - last_submit_ns > (uint64_t)ch * 1000)
            renderer_submit();
    }
#endif
    if (dl_on == 2) renderer_flush();  // (LARECOMP_VK_DEVLOST_TRACE=2: each pass its own submission)
#ifdef __ANDROID__
    vk_bc_shadows_resolve(st.rt.color, st.rt.cview, st.rt.has_cview, st.rt.ncolor);  // (BC textures drawn into before: decoded, unless this pass draws on)
#endif
    st.rt_dirty = false;
    VkCommandBuffer cb = vk_cmd();
    static int no_barrier = -1;  // (LARECOMP_VK_NO_PASS_BARRIER=1: none - unsafe, a measurement of what it costs)
    if (no_barrier < 0) no_barrier = getenv("LARECOMP_VK_NO_PASS_BARRIER") != NULL;
    extern int vk_ab(const char *what);
    if (!no_barrier && AB("nobarrier") != 1) vk_pass_barrier(cb);  // targeted pass barrier (falls back to full if compute/transfer ran)
    {
        NvnTexture *t0n = st.rt.ncolor ? st.rt.color[0] : NULL;
        dl_note("pass %d color %ux%u fmt %#x depth %p", st.rt.ncolor, t0n ? t0n->width : 0, t0n ? t0n->height : 0, t0n ? t0n->format : 0,
                (void *)st.rt.depth);
    }
    {   // one scale for the pass: attachments the size of a scaled one are scaled too (BOTW's G-buffer mixes
        // targets the scaling rule takes and ones it does not; the unscaled ones got only part of the pass)
        extern void vk_promote_scene_rt(NvnTexture *t);
        NvnTexture *all[9];
        int n = 0;
        for (int i = 0; i < st.rt.ncolor && i < 8; i++) if (st.rt.color[i]) all[n++] = st.rt.color[i];
        if (st.rt.depth) all[n++] = st.rt.depth;
        for (int i = 0; i < n; i++) vk_promote_scene_rt(all[i]);
        for (int i = 0; i < n; i++) {
            if (!renderer_texture_scalable(all[i])) continue;
            for (int k = 0; k < n; k++)
                if (all[k]->width == all[i]->width && all[k]->height == all[i]->height) vk_make_scalable_like(all[k], all[i]);
            break;
        }
        if (st.rt.ncolor == 0 && st.rt.depth) {
            vk_promote_shadow_rt(st.rt.depth);
        }
    }
    VkRenderingAttachmentInfo ca[8], da = {0}, sa = {0};
    uint32_t w = 0, minw = UINT32_MAX, minh = UINT32_MAX;  // w: first attachment seen
    pass_ncolor = (uint32_t)st.rt.ncolor;
    pass_samples = 1;
    {   extern NvnTexture *g_pass_t0; extern int g_pass_layer;
        g_pass_t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        g_pass_layer = st.rt.ncolor && st.rt.has_cview[0] && (st.rt.cview[0].setmask & 2) ? st.rt.cview[0].min_layer : 0;
        if (st.rt.ncolor && st.rt.has_cview[0] && (st.rt.cview[0].setmask & 1) && st.rt.cview[0].base_level) g_pass_layer = -1;  // (mips: not these)
    }
    wb_npass = 0;
    for (int i = 0; i < st.rt.ncolor; i++) {
        NvnTexture *t = st.rt.color[i];
        ca[i] = (VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        pass_color[i] = VK_FORMAT_UNDEFINED;
        if (!t) continue;
        uint32_t lv = st.rt.has_cview[i] && (st.rt.cview[i].setmask & 1) ? st.rt.cview[i].base_level : 0;
        if (lv) vk_tex_upload_for_mips(t);
        renderer_mark_gpu_owned(t);
        VkFormat vf = VK_FORMAT_UNDEFINED;  // the attachment's format and extent
        uint32_t ew = 0, eh = 0;
        VkImageView v = VK_NULL_HANDLE;
#ifdef __ANDROID__
        if (st.rt.has_cview[i]) {  // (a decoded BC texture drawn into as blocks: its shadow image)
            vk_tex(t, true);
            v = vk_bc_shadow_view(t, &st.rt.cview[i], &vf, &ew, &eh);
        }
#endif
        bool bc_shadow = v != VK_NULL_HANDLE;
        if (!v) v = vk_view(t, &st.rt.cview[i], st.rt.has_cview[i], true, TEXTYPE_2D);
        TexBackend *b = t->backend;
        if (!v) continue;
        if (!vf) {
            bool view_fmt = st.rt.has_cview[i] && (st.rt.cview[i].setmask & 4);
            if (view_fmt && vk_format(t->format) != b->format && rt_kind(st.rt.cview[i].format) != rt_kind(t->format)) {
                // Through a view of another output type (the draws' shaders follow it: rt_format) into an image made
                // in another format (ASTC / BC decoded, no shadow): outputs of the wrong type are undefined - not drawn.
                static int nlog;
                if (nlog++ < 4) LOG("[vk] target %ux%u (nvn %#x) drawn into as nvn %#x: not drawn (image format %d)\n",
                                    t->width, t->height, t->format, st.rt.cview[i].format, b->format);
                continue;
            }
            vf = view_fmt && vk_format(t->format) == b->format ? vk_format(st.rt.cview[i].format) : b->format;
            ew = level_extent(b->width, lv), eh = level_extent(b->height, lv);
        }
        ca[i].imageView = v;
        ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        bool fresh = (int)renderer_texture_level_fresh(t) | (int)renderer_texture_frame_fresh(t);  // both: each marks its state
        if ((renderer_texture_first_write(t) || fresh) && !bc_shadow) {  // (a shadow holds the blocks: bc_shadow_fill)
            ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca[i].clearValue.color.float32[3] = fresh ? 0.0f : 1.0f;
        }
        pass_color[i] = vf;
        if (wb_eligible(t, b, lv) && !(st.rt.has_cview[i] && ((st.rt.cview[i].setmask & ~3u) || st.rt.cview[i].min_layer)))
            wb_pass[wb_npass++] = t;  // (a view of its level 0 / layer 0 only)
        if (!w) { renderer_texture_scale(t, &pass_sx, &pass_sy); w = ew; }
        if (ew < minw) minw = ew;
        if (eh < minh) minh = eh;
        pass_samples = b->samples;
    }
    // The same image in two color slots: only the one the draws write stays bound. BOTW's G-buffer binds its albedo and
    // normals targets twice each (slots 1/2, 3/4), writing one slot of each pair (channel mask f0f0f0ff); a tiler keeps
    // a copy per slot and stores both at the end of the pass - on Qualcomm's driver the masked slot's stale copy landed
    // last: no albedo, Link a black silhouette, the scene only fog. (A later draw writing a dropped slot: a new pass.)
    pass_dup_null = 0;
    for (int i = 1; i < st.rt.ncolor; i++)
        for (int j = 0; j < i && ca[i].imageView; j++) {
            if (ca[j].imageView != ca[i].imageView) continue;
            bool wi = (st.channel_mask >> (i * 4)) & 0xF, wj = (st.channel_mask >> (j * 4)) & 0xF;
            int drop = wj || !wi ? i : j;
            ca[drop].imageView = VK_NULL_HANDLE;
            pass_color[drop] = VK_FORMAT_UNDEFINED;
            pass_dup_null |= 1u << drop;
        }
    pass_depth = pass_stencil = VK_FORMAT_UNDEFINED;
    bool has_d = false, has_s = false;
    if (st.rt.depth) {
        renderer_mark_gpu_owned(st.rt.depth);
        VkImageView v = vk_view(st.rt.depth, &st.rt.dview, st.rt.has_dview, true, TEXTYPE_2D);
        TexBackend *b = st.rt.depth->backend;
        if (v && renderer_format_is_depth(st.rt.depth->format)) {
            VkRenderingAttachmentInfo a = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = v,
                                           .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                           .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
            if (b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) { da = a; has_d = true; pass_depth = b->format; }
            if (b->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) { sa = a; has_s = true; pass_stencil = b->format; }
            uint32_t lv = st.rt.has_dview && (st.rt.dview.setmask & 1) ? st.rt.dview.base_level : 0;
            uint32_t ew = level_extent(b->width, lv), eh = level_extent(b->height, lv);
            if (!w) { renderer_texture_scale(st.rt.depth, &pass_sx, &pass_sy); w = ew; }
            if (ew < minw) minw = ew;
            if (eh < minh) minh = eh;
            if (!pass_ncolor) pass_samples = b->samples;
        }
    }
    if (!w) { pass_sx = pass_sy = 1; minw = minh = 16; }
    pass_w = minw; pass_h = minh;
    if (g_gpuprof_frame) {
        NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        if (t0) {
            TexBackend *b0 = t0->backend;
            gp_mark(cb, "pass: %d color %ux%u (vk %ux%u g%u) fmt %#x, depth %s",
                    st.rt.ncolor, t0->width, t0->height,
                    pass_w, pass_h, b0 ? (unsigned)b0->rs_group : 0u,
                    t0->format, st.rt.depth ? "yes" : "no");
        } else if (st.rt.depth) {
            TexBackend *bd = st.rt.depth->backend;
            gp_mark(cb, "pass: 0 color, depth %ux%u (vk %ux%u g%u) fmt %#x",
                    st.rt.depth->width, st.rt.depth->height,
                    pass_w, pass_h, bd ? (unsigned)bd->rs_group : 0u,
                    st.rt.depth->format);
        } else {
            gp_mark(cb, "pass: 0 color, depth no");
        }
    }
    if (pass_ncolor != prev_ncolor || pass_samples != prev_samples || pass_depth != prev_depth ||
        pass_stencil != prev_stencil || memcmp(pass_color, prev_color, sizeof pass_color) != 0) {
        pipeline_dirty = true;
    }
    // A pass that begins with clears of whole attachments (BOTW's G-buffer, its light buffers): their load operations
    // clear instead. Loaded and then cleared by vkCmdClearAttachments, a tiler read each attachment from memory into
    // every bin first, for nothing. Only the clears right at the start, one after another (the same scissor), each over
    // the whole render area with every channel, and none while copy aliases wait for a write (alias_before_write runs
    // at each clear). From TOTKRecompAndroid (GPU 18.4 -> 18.1 ms there). LARECOMP_NO_CLEAR_LOAD=1: off;
    // LARECOMP_AB=<n>:clrload, side 0: as before.
    nlclear = 0;
    {
        static int off = -1;
        if (off < 0) off = getenv("LARECOMP_NO_CLEAR_LOAD") != NULL;
        const CmdRec *q = g_cur_rec;
        if (!off && AB("clrload") != 0 && !naliases && q && (q->op == CMD_CLEAR_COLOR || q->op == CMD_CLEAR_DEPTH_STENCIL) &&
            w && minw != UINT32_MAX) {
            float s0 = vp_sx, s1 = vp_sy, s2 = vp_ox, s3 = vp_oy;
            vp_sx = pass_sx; vp_sy = pass_sy; vp_ox = 0; vp_oy = 0;
            VkRect2D rc = scissor_rect();
            vp_sx = s0; vp_sy = s1; vp_ox = s2; vp_oy = s3;
            bool whole = rc.offset.x == 0 && rc.offset.y == 0 && rc.extent.width >= minw && rc.extent.height >= minh;
            uint32_t done = 0;  // (colour slots bits 0-7, depth 8, stencil 9: one clear each)
            for (int k = 0; whole && k < 16 && q->size; k++) {
                uint32_t asp = 0;
                if (q->op == CMD_CLEAR_COLOR) {
                    int idx = (int)q->x[0];
                    if (idx < 0 || idx >= (int)pass_ncolor || !ca[idx].imageView || (q->x[2] & 0xF) != 0xF || (done >> idx & 1)) break;
                    ca[idx].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    memcpy(ca[idx].clearValue.color.float32, q->extra, 16);
                    done |= 1u << idx;
                    asp = 1;
                } else if (q->op == CMD_CLEAR_DEPTH_STENCIL) {
                    bool dz = q->x[0] != 0 && has_d && !(done >> 8 & 1);
                    bool sz = has_s && st.rt.depth && renderer_format_has_stencil(st.rt.depth->format) && q->x[2] != 0 &&
                              (q->x[2] & 0xFF) == 0xFF && !(done >> 9 & 1);
                    if (q->x[0] != 0 && !dz) break;  // (a depth clear it can't take: left to vkCmdClearAttachments, and the rest)
                    if (dz) { da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; da.clearValue.depthStencil.depth = q->f[0]; g_last_depth_clear = q->f[0]; done |= 1u << 8; asp |= 1; }
                    if (sz) { sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; sa.clearValue.depthStencil.stencil = (uint32_t)q->x[1]; done |= 1u << 9; asp |= 2; }
                    if (!asp) break;
                } else break;
                lclear[nlclear].rec = q, lclear[nlclear].aspects = asp, nlclear++;
                q = (const CmdRec *)((const uint8_t *)q + q->size);
            }
        }
    }
#ifdef __ANDROID__
    // mhrise-arch: apply VK_ATTACHMENT_STORE_OP_NONE / DONT_CARE to read-only or discarded attachments
    // so Adreno GMEM avoids writing untouched tiles back to system RAM across KTGL's ~150 passes/frame.
    VkRect2D pass_area = {{0, 0}, {minw, minh}};
    if (g_settings.tiler_store_none && g_cur_rec && !naliases) {
        const VkAttachmentStoreOp kStoreNone = (VkAttachmentStoreOp)1000301000;
        PassWriteScan ps = scan_pass_writes((const CmdRec *)g_cur_rec, (int)pass_ncolor, pass_sx, pass_sy);
        if (ps.closed_cleanly) {
            if (g_vk.store_op_none) {
                for (uint32_t i = 0; i < pass_ncolor; i++) {
                    if (!ca[i].imageView) continue;
                    if (ps.colors_discarded & (1u << i)) {
                        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                        stat_store_none_att++;
                    } else if (!(ps.colors_written & (1u << i)) && ca[i].loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        ca[i].storeOp = kStoreNone;
                        stat_store_none_att++;
                    }
                }
                if (has_d) {
                    if (ps.depth_discarded) {
                        da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                        stat_store_none_att++;
                    } else if (!ps.depth_written && da.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        da.storeOp = kStoreNone;
                        stat_store_none_att++;
                    }
                }
                if (has_s) {
                    if (ps.depth_discarded) {
                        sa.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                        stat_store_none_att++;
                    } else if (!ps.stencil_written && sa.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        sa.storeOp = kStoreNone;
                        stat_store_none_att++;
                    }
                }
            }
            // mhrise-arch v2: shrink GMEM renderArea to union of draw scissor/viewport bounds when no clears occur
            // (skip RS_OUT widescreen-shifted UI targets to avoid clipping shifted HUD elements).
            bool any_load_clear = (has_d && da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) ||
                                  (has_s && sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
            for (uint32_t i = 0; i < pass_ncolor && !any_load_clear; i++)
                if (ca[i].imageView && ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) any_load_clear = true;
            bool is_rs_out = st.rt.ncolor && st.rt.color[0] && vk_texture_scale_group(st.rt.color[0]) == RS_OUT;
            if (!ps.any_clear && !any_load_clear && ps.tight_valid && !is_rs_out && minw > 0 && minh > 0) {
                int32_t rx0 = ps.min_x > 2 ? ps.min_x - 2 : 0;
                int32_t ry0 = ps.min_y > 2 ? ps.min_y - 2 : 0;
                int32_t rx1 = ps.max_x + 2 < (int32_t)minw ? ps.max_x + 2 : (int32_t)minw;
                int32_t ry1 = ps.max_y + 2 < (int32_t)minh ? ps.max_y + 2 : (int32_t)minh;
                if (rx0 < rx1 && ry0 < ry1 &&
                    ((uint64_t)(rx1 - rx0) * (uint64_t)(ry1 - ry0) < (uint64_t)minw * (uint64_t)minh)) {
                    pass_area.offset.x = rx0;
                    pass_area.offset.y = ry0;
                    pass_area.extent.width = (uint32_t)(rx1 - rx0);
                    pass_area.extent.height = (uint32_t)(ry1 - ry0);
                    stat_tight_render_area++;
                }
            }
        }
    }
#else
    VkRect2D pass_area = {{0, 0}, {minw, minh}};
#endif
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = pass_area, .layerCount = 1,
                          .colorAttachmentCount = pass_ncolor, .pColorAttachments = ca,
                          .pDepthAttachment = has_d ? &da : NULL, .pStencilAttachment = has_s ? &sa : NULL};
    {   // A destroyed view reaching the driver (#176, Mali: a crash in vkCmdBeginRendering after ~30 min): say which
        // (textures.c vk_view_is_dead; LARECOMP_CHECK_VIEWS=0 off)
        extern bool vk_view_is_dead(VkImageView v);
        static int nlog;
        int bad = -1;
        for (uint32_t i = 0; i < pass_ncolor && bad < 0; i++) if (vk_view_is_dead(ca[i].imageView)) bad = (int)i;
        if (bad < 0 && has_d && vk_view_is_dead(da.imageView)) bad = 8;
        if (bad < 0 && has_s && vk_view_is_dead(sa.imageView)) bad = 9;
        if (bad >= 0) {
            NvnTexture *t = bad < 8 ? st.rt.color[bad] : st.rt.depth;
            TexBackend *b = t ? t->backend : NULL;
            if (nlog++ < 50)
                LOG("[vk] DEAD VIEW in a pass: slot %d tex %p addr %llx %ux%u nvn %#x backend %p image %p frame %llu\n", bad,
                    (void *)t, t ? (unsigned long long)t->addr : 0ull, t ? t->width : 0, t ? t->height : 0, t ? t->format : 0,
                    (void *)b, b ? (void *)b->image : NULL, (unsigned long long)vk_frame_counter());
        }
    }
    vk_begin_rendering(cb, &ri, pass_color, pass_depth != VK_FORMAT_UNDEFINED ? pass_depth : pass_stencil,
                       (VkSampleCountFlagBits)pass_samples);
    vk_mark_cb_gfx_dirty(cb);
    if (g_debug_frame) pass_dump_b = st.rt.ncolor && st.rt.color[0] ? st.rt.color[0]->backend : NULL;
    pass_dump_layer = ~0u;
    if (g_debug_frame && !pass_dump_b && st.rt.depth && st.rt.depth->backend) {  // depth only (shadow maps)
        pass_dump_b = st.rt.depth->backend;
        pass_dump_layer = st.rt.has_dview && (st.rt.dview.setmask & 2) ? st.rt.dview.min_layer : 0;
    }
    {   extern uint64_t nvn_watch_texaddr(void);
        uint64_t wa = nvn_watch_texaddr();
        for (int i = 0; wa && i < st.rt.ncolor; i++)
            if (st.rt.color[i] && st.rt.color[i]->addr <= wa && wa < st.rt.color[i]->addr + tegra_total_size(&st.rt.color[i]->layout))
                LOG("[watch] frame %llu: render target %d %ux%ux%u fmt %#x target %u at %llx (%p) view %d setmask %#x layer %u+%u level %u\n",
                    (unsigned long long)renderer_present_count(), i, st.rt.color[i]->width, st.rt.color[i]->height,
                    st.rt.color[i]->depth, st.rt.color[i]->format, st.rt.color[i]->target, (unsigned long long)st.rt.color[i]->addr,
                    (void *)st.rt.color[i], st.rt.has_cview[i], st.rt.cview[i].setmask, st.rt.cview[i].min_layer,
                    st.rt.cview[i].num_layers, st.rt.cview[i].base_level);
    }
    // Vulkan dynamic rendering / render passes preserve pipeline, dynamic state, sets, and VB/IB across passes.
    in_pass = true;
    pass_written = 0;
    vp_sx = pass_sx; vp_sy = pass_sy; vp_ox = 0; vp_oy = 0;
    stat_passes++;
}

static void pass_size(int *w, int *h) {
    *w = *h = 0;
    for (int i = 0; i < st.rt.ncolor && !*w; i++)
        if (st.rt.color[i]) { *w = (int)st.rt.color[i]->width; *h = (int)st.rt.color[i]->height; }
    if (!*w && st.rt.depth) { *w = (int)st.rt.depth->width; *h = (int)st.rt.depth->height; }
    *w = (int)lroundf(*w * pass_sx);
    *h = (int)lroundf(*h * pass_sy);
}

static bool g_wide_backdrop;  // (this draw is a layout pane showing a target widened to the window: cbuf_info, scissor_rect)
static bool g_off_layout;  // (this draw is a menu layout's pane placed past the 16:9 screen's sides: scissor_rect)
// The map is open: its terrain pane (cb3-hashed fs e91b1fb6, 1280x608, full-width) was drawn this frame or the one
// before, with a game menu up. Its layout then spreads out with its stretched terrain (cbuf_info) and isn't clipped to
// the 16:9 part (scissor_rect).
static uint64_t g_map_frame;
static bool map_open(float g) {
    extern bool widescreen_in_menu(void);
    return g > 1.001f && g_map_frame && renderer_present_count() - g_map_frame <= 2 && widescreen_in_menu();
}

static VkRect2D scissor_rect(void) {
    int w, h;
    pass_size(&w, &h);
    if (!w) return (VkRect2D){{0, 0}, {pass_w, pass_h}};
    int x = st.scissor[0][0], y = st.scissor[0][1], sw = st.scissor[0][2], sh = st.scissor[0][3];
    float sx = vp_sx, sy = vp_sy, ox = vp_ox, oy = vp_oy;
    {   // The minimap group up top (widescreen.c widescreen_hud_top): a scissor of it (the map's own) goes up with its panes
        extern float widescreen_hud_top(float x, float y);
        NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        if (t0 && vk_texture_scale_group(t0) == RS_OUT && sw < 16384 && sh < 16384 &&
            !(x <= 0 && y <= 0 && x + sw >= (int)t0->width && y + sh >= (int)t0->height)) {
            float k = t0->height / 720.0f;  // (target pixels a layout unit)
            float dy = widescreen_hud_top((x + sw * 0.5f - t0->width * 0.5f) / k, (t0->height * 0.5f - (y + sh * 0.5f)) / k);
            if (dy != 0) y -= (int)lroundf(dy * k);
        }
    }
    {   // Widescreen (1.8.2): the HUD's camera widens with the scene's (widescreen.c rt_persp_update), which puts the 16:9
        // layout in the centred 16:9 part of the wide final image - a scissor of part of that image (the minimap's) goes
        // there too: scaled straight across, it cut the minimap's left half off
        extern bool widescreen_ui_centred(void);
        NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        if (t0 && !ox && !oy && fabsf(sx - sy) > 0.01f * sy && !(x <= 0 && y <= 0 && x + sw >= (int)t0->width && y + sh >= (int)t0->height) &&
            widescreen_ui_centred() && vk_texture_scale_group(t0) == RS_OUT) {
            // (and moves with the HUD's panes out to the edge: widescreen_hud_shift, in 1280-wide layout units)
            extern float widescreen_hud_shift(float x, float y);
            extern float widescreen_factor(void);
            float k = t0->width / 1280.0f, g = widescreen_factor();
            x += (int)lroundf(widescreen_hud_shift(((float)x + sw * 0.5f - t0->width * 0.5f) / k,
                                                   (t0->height * 0.5f - (y + sh * 0.5f)) / (t0->height / 720.0f)) * k);
            if (map_open(g)) {  // (the map's clips spread out with it, g times as wide about the middle: cbuf_info)
                float c = (x + sw * 0.5f - t0->width * 0.5f) * g;
                sw = (int)lroundf(sw * g), x = (int)lroundf(t0->width * 0.5f + c - sw * 0.5f);
            }
            float u = fminf(sx, sy);
            ox = ((float)w - t0->width * u) * 0.5f, oy = ((float)h - t0->height * u) * 0.5f;
            sx = sy = u;
        }
    }
    if (sx != 1 || sy != 1 || ox != 0 || oy != 0) {
        double x0 = floor(x * (double)sx + ox), y0 = floor(y * (double)sy + oy);
        double x1 = ceil(((double)x + sw) * sx + ox), y1 = ceil(((double)y + sh) * sy + oy);
        if (sw >= 16384) x1 = 1e9;
        if (sh >= 16384) y1 = 1e9;
        if (x1 > 1e9) x1 = 1e9;
        if (y1 > 1e9) y1 = 1e9;
        x = (int)x0; y = (int)y0; sw = (int)(x1 - x0); sh = (int)(y1 - y0);
    }
    if (x < 0) { sw += x; x = 0; }
    if (y < 0) { sh += y; y = 0; }
    if (w > (int)pass_w) w = (int)pass_w;
    if (h > (int)pass_h) h = (int)pass_h;
    {   // ... and in the menus (pause, map) their layouts' panes and text stay in the 16:9 screen's part: pieces it
        // never shows (a black box right of the inventory's item description, the pages sliding in and out). The panes
        // as wide as the layout (the bars across the top and bottom) and the pictures of the world reach past it
        // (g_off_layout, draw_)
        extern bool widescreen_ui_centred(void);
        extern bool widescreen_in_menu(void);
        extern float widescreen_factor(void);
        NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        float g = widescreen_factor();
        if (t0 && g_off_layout && g > 1.001f && widescreen_ui_centred() && widescreen_in_menu() && !map_open(g) &&
            vk_texture_scale_group(t0) == RS_OUT) {
            int b0 = (int)floorf(w * (1 - 1 / g) * 0.5f), b1 = w - b0;
            if (x < b0) { sw -= b0 - x; x = b0; }
            if (x + sw > b1) sw = b1 - x;
        }
    }
    if (x >= w || y >= h) { x = y = 0; sw = sh = 0; }
    if (x + sw > w) sw = w - x;
    if (y + sh > h) sh = h - y;
    if (sw < 0) sw = 0;
    if (sh < 0) sh = 0;
    return (VkRect2D){{x, y}, {(uint32_t)sw, (uint32_t)sh}};
}

static void apply_scissor(void) {
    VkRect2D r = scissor_rect();
    if (!ss_need(SS_SC, !memcmp(&r, &ss.sc, sizeof r))) return;
    ss.sc = r;
    vkCmdSetScissor(vk_cmd(), 0, 1, &r);
}

// Metal convention (y up in NDC, origin top-left) through a negative-height viewport.
static void set_viewport(float x, float y, float w, float h, float zn, float zf) {
    if (w <= 0) w = 1;
    if (h == 0) h = 1;
    VkViewport vp = {x, y + h, w, -h, fminf(fmaxf(zn, 0), 1), fminf(fmaxf(zf, 0), 1)};
    if (!ss_need(SS_VP, !memcmp(&vp, &ss.vp, sizeof vp))) return;
    ss.vp = vp;
    vkCmdSetViewport(vk_cmd(), 0, 1, &vp);
}

// ================================================================== clears
static VkPipelineLayout pc_layout(void) {  // push constants only (clears)
    static VkPipelineLayout l;
    if (!l) {
        VkPushConstantRange r = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &r};
        VK_CHECK(vkCreatePipelineLayout(g_vk.dev, &ci, NULL, &l));
    }
    return l;
}

static const VkDynamicState DYN[] = {
    VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
    VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
// (the last two are extended dynamic state 2's: without it, pipeline state - PipeKey.prim_restart, depth bias always on;
// without extended dynamic state at all, the eight before them too - PipeKey.fx, clear_pipeline)
#define NDYN_CORE 7  // (Vulkan 1.0's, the first ones above)
#define NDYN (!g_vk.eds ? NDYN_CORE : sizeof DYN / sizeof DYN[0] - (g_vk.eds2 ? 0 : 2))

// Fixed-function state that isn't part of a pipeline is set explicitly on every bind (it persists across pipelines).
static void dyn_defaults(VkCommandBuffer cb) {
    vkCmdSetDepthBias(cb, 0, 0, 0);
    if (g_vk.eds2) vkCmdSetDepthBiasEnable(cb, VK_FALSE);
    float bc[4] = {0, 0, 0, 0};
    vkCmdSetBlendConstants(cb, bc);
    vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    vkCmdSetCullMode(cb, VK_CULL_MODE_NONE);
    vkCmdSetFrontFace(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetDepthTestEnable(cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(cb, VK_FALSE);
    vkCmdSetDepthCompareOp(cb, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilTestEnable(cb, VK_FALSE);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_COMPARE_OP_ALWAYS);
    if (g_vk.eds2) vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
}

typedef struct { uint64_t key; VkPipeline pipe; } PipeEnt;
#define CLEAR_TAB 256
static PipeEnt clear_tab[CLEAR_TAB];

static VkPipeline clear_pipeline(int index, int kind, uint32_t mask, bool depth, bool stencil) {
    uint64_t key = 0xcbf29ce484222325ull;
#define MIX(v) do { uint64_t v_ = (uint64_t)(v); for (int b_ = 0; b_ < 8; b_++) { key ^= (v_ >> (b_ * 8)) & 0xFF; key *= 0x100000001B3ull; } } while (0)
    MIX(index); MIX(kind); MIX(mask); MIX(depth); MIX(stencil); MIX(pass_ncolor); MIX(pass_depth); MIX(pass_stencil); MIX(pass_samples);
    for (uint32_t i = 0; i < pass_ncolor; i++) MIX(pass_color[i]);
    uint32_t slot = (uint32_t)key & (CLEAR_TAB - 1);
    for (int p = 0; p < CLEAR_TAB; p++, slot = (slot + 1) & (CLEAR_TAB - 1)) {
        if (clear_tab[slot].key == key) return clear_tab[slot].pipe;
        if (!clear_tab[slot].key) break;
    }
    char fsname[32];
    if (index >= 0) snprintf(fsname, sizeof fsname, "clear.frag.%c%d", kind == 1 ? 'i' : kind == 2 ? 'u' : 'f', index);
    else snprintf(fsname, sizeof fsname, "clear.frag.none");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vk_builtin_shader("clear.vert"), .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_builtin_shader(fsname), .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = (VkSampleCountFlagBits)pass_samples};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba[8] = {0};
    for (uint32_t i = 0; i < pass_ncolor; i++)
        if ((int)i == index) cba[i].colorWriteMask = mask & 0xF;
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .attachmentCount = pass_ncolor, .pAttachments = cba};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = NDYN, .pDynamicStates = DYN};
    if (!g_vk.eds) {  // (no extended dynamic state: as clear() sets them)
        ds.depthTestEnable = ds.depthWriteEnable = depth;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = stencil;
        ds.front = ds.back = (VkStencilOpState){VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_REPLACE, VK_COMPARE_OP_ALWAYS};
    }
    VkPipelineRenderingCreateInfo rinfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = pass_ncolor,
                                           .pColorAttachmentFormats = pass_color, .depthAttachmentFormat = pass_depth,
                                           .stencilAttachmentFormat = pass_stencil};
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rinfo, .stageCount = 2,
                                       .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs,
                                       .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                       .pColorBlendState = &cb, .pDynamicState = &dy, .layout = pc_layout()};
    {   // (no dynamic rendering: against a compatible render pass, rpcompat.c)
        VkRenderPass crp = vk_rp_compat(pass_ncolor, pass_color, pass_depth, pass_stencil, ms.rasterizationSamples);
        if (crp) pi.pNext = rinfo.pNext, pi.renderPass = crp;
    }
    VkPipeline p = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(g_vk.dev, g_vk.pcache, 1, &pi, NULL, &p) != VK_SUCCESS) LOG("[vk] clear pipeline failed\n");
    clear_tab[slot].key = key;
    clear_tab[slot].pipe = p;
    return p;
}

static void clear(int index, int kind, const void *color, uint32_t mask, bool depth, float dval, bool stencil, uint32_t sval,
                  uint32_t smask) {
    begin_pass();
    for (int i = 0; i < nlclear; i++) {  // (done by the pass's load operations: begin_pass - each once)
        if (lclear[i].rec != g_cur_rec) continue;
        uint32_t asp = lclear[i].aspects;
        lclear[i].rec = NULL;
        if (index >= 0 && (asp & 1)) return;
        if (index < 0) {
            if (asp & 1) depth = false;
            if (asp & 2) stencil = false;
            if (!depth && !stencil) return;
        }
    }
    VkCommandBuffer cb = vk_cmd();
    vp_sx = pass_sx; vp_sy = pass_sy; vp_ox = 0; vp_oy = 0;
    VkRect2D rect = scissor_rect();
    if (!rect.extent.width || !rect.extent.height) return;
    if (index >= 0 && (index >= (int)pass_ncolor || pass_color[index] == VK_FORMAT_UNDEFINED)) return;
    bool simple = (index < 0 || (mask & 0xF) == 0xF) && (!stencil || (smask & 0xFF) == 0xFF);
    if (simple) {
        VkClearAttachment a[2];
        uint32_t n = 0;
        if (index >= 0) {
            a[n] = (VkClearAttachment){.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = (uint32_t)index};
            memcpy(a[n].clearValue.color.float32, color, 16);
            n++;
        }
        VkImageAspectFlags dsa = (depth && pass_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (stencil && pass_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        if (dsa) a[n++] = (VkClearAttachment){.aspectMask = dsa, .clearValue.depthStencil = {dval, sval}};
        VkClearRect cr = {rect, 0, 1};
        if (n) vkCmdClearAttachments(cb, n, a, 1, &cr);
        return;
    }
    VkPipeline p = clear_pipeline(index, kind, mask, depth, stencil);
    if (!p) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    ss_forget();  // (its own pipeline and state: the next draw sets everything again)
    dyn_defaults(cb);
    if (depth) { vkCmdSetDepthTestEnable(cb, VK_TRUE); vkCmdSetDepthWriteEnable(cb, VK_TRUE); }
    if (stencil) {
        vkCmdSetStencilTestEnable(cb, VK_TRUE);
        vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_REPLACE,
                          VK_COMPARE_OP_ALWAYS);
        vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, smask);
        vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, sval);
    }
    int w, h;
    pass_size(&w, &h);
    VkViewport vp = {0, 0, (float)(w ? w : (int)pass_w), (float)(h ? h : (int)pass_h), 0, 1};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &rect);
    float pc[8] = {0};
    if (color) memcpy(pc, color, 16);
    pc[4] = dval;
    vkCmdPushConstants(cb, pc_layout(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
    ss_forget();  // (helper shader bound its own pipeline, viewport, scissor, and sets)
    vkCmdDraw(cb, 3, 1, 0, 0);
}

// ================================================================== programs
#define MAX_BIND 96
static inline bool is_ubo(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}
#ifdef __ANDROID__
// Reflection is immutable once a program is published. Partition its bindings once, rather than scanning both
// stages twice per draw. Only metadata is reused: live buffers, texture views and UBO contents are still resolved.
typedef struct { uint8_t regular[MAX_BIND], deferred[MAX_BIND]; int nregular, ndeferred; } DescriptorPlan;
static void descriptor_plan(const VkBindingInfo *binds, int count, uint32_t set, DescriptorPlan *plan) {
    plan->nregular = plan->ndeferred = 0;
    for (int i = 0; i < count; i++) {
        const VkBindingInfo *b = &binds[i];
        if (b->set != set) continue;
        if ((b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && b->binding >= 32) ||
            (is_ubo(b->type) && b->binding < 17) || b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            plan->regular[plan->nregular++] = (uint8_t)i;
        else if (is_ubo(b->type) &&
                 (b->binding == 18 || b->binding == 19 || b->binding == GMAP_BUFFER_INDEX || b->binding == CBPATCH_BUFFER_INDEX))
            plan->deferred[plan->ndeferred++] = (uint8_t)i;
    }
}
#endif
typedef struct {
    ShaderInfo *vi, *fi;
    uint64_t prog_hash;         // deterministic content hash of VS+FS bytecode and ShaderKeys (ASLR-independent)
    uint64_t code[2], cmax[2];  // guest addresses retained for translation and diagnostics
    size_t const_bytes[2];
    ShaderKey vkey, fkey;
    VkShaderModule vs, fs;
    VkBindingInfo binds[MAX_BIND];
    int nbinds;
#ifdef __ANDROID__
    DescriptorPlan descriptor_plans[2];
#endif
    VkDescriptorSetLayout set_layout[2];
    VkPipelineLayout layout;
    bool push_set0;
    bool vs_uses_vid;
    uint32_t fs_out_mask;  // fi->out_mask: the render targets the fragment shader writes (read by every draw; in
                           // ShaderInfo it sits 1.4 KB in, past the 64 textures - a cache miss each draw, ~7% of the
                           // render thread on the POCO F7 Ultra: draw_writes)
    uint8_t fs_gather;  // (up_fix) the fragment stage's first gathered texture: 0 not looked yet, 1 none, 2 + its slot
    bool prewarmed;
    _Atomic int state;  // 0 building, 1 ready, 2 failed
} Prog;

static bool prog_can_push_set0(const Prog *p) {
    if (!g_vk.push_desc) return false;
    uint32_t cnt = 0;
    for (int i = 0; i < p->nbinds; i++) {
        if (p->binds[i].set != 0) continue;
        if (p->binds[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            p->binds[i].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) return false;
        cnt++;
    }
    return cnt <= g_vk.max_push_desc;
}

static VkPipelineLayout make_layout(Prog *p, int nsets, VkShaderStageFlags s0, VkShaderStageFlags s1) {
#ifdef __ANDROID__
    for (int set = 0; set < nsets; set++) descriptor_plan(p->binds, p->nbinds, (uint32_t)set, &p->descriptor_plans[set]);
#endif
    p->set_layout[0] = vk_set_layout_flags(p->binds, p->nbinds, 0, s0,
        p->push_set0 ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0);
    if (nsets > 1) p->set_layout[1] = vk_set_layout(p->binds, p->nbinds, 1, s1);
    VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = (uint32_t)nsets,
                                     .pSetLayouts = p->set_layout};
    VkPipelineLayout l;
    VK_CHECK(vkCreatePipelineLayout(g_vk.dev, &ci, NULL, &l));
    return l;
}

static void save_glsl(const char *src, uint64_t addr, const char *suffix) {
    if (!getenv("LARECOMP_SAVE_MSL")) return;
#ifdef __ANDROID__
    char path[1100];  // (in the data folder, where adb reads it: <external files>/build/glsl)
    snprintf(path, sizeof path, "%s/build", rt_data_root());
    mkdir(path, 0755);
    snprintf(path, sizeof path, "%s/build/glsl", rt_data_root());
    mkdir(path, 0755);
    snprintf(path, sizeof path, "%s/build/glsl/%llx_%s.glsl", rt_data_root(), (unsigned long long)addr, suffix);
#else
    mkdir("build/glsl", 0755);
    char path[256];
    snprintf(path, sizeof path, "build/glsl/%llx_%s.glsl", (unsigned long long)addr, suffix);
#endif
    FILE *f = fopen(path, "w");
    if (f) { fputs(src, f); fclose(f); }
}

#ifdef __ANDROID__
// LARECOMP_SHADER_SUBST=<folder>: a translated shader replaced by <folder>/<code address>_<vs|fs>.glsl when there is
// one (the names build/glsl uses), for measuring a hand-edited variant in the game (GPU times, LARECOMP_SHADER_STATS)
static void subst_glsl(ShaderInfo *si, uint64_t addr, const char *suffix) {
    const char *dir = getenv("LARECOMP_SHADER_SUBST");
    if (!dir || !si || !si->msl) return;
    char path[512];
    snprintf(path, sizeof path, "%s/%llx_%s.glsl", dir, (unsigned long long)addr, suffix);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n > 0 ? malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) == (size_t)n) {
        s[n] = 0;
        free(si->msl);
        si->msl = s;
        LOG("[shader] %s substituted\n", path);
    } else free(s);
    fclose(f);
}
#endif

static void compile_program(void *arg) {
    Prog *p = arg;
    size_t nv = 0, nf = 0;
    uint32_t *sv = vk_glsl_to_spirv(p->vi->msl, STAGE_VERTEX, "vs", &nv);
    uint32_t *sf = sv ? vk_glsl_to_spirv(p->fi->msl, STAGE_FRAGMENT, "fs", &nf) : NULL;
    if (!sv || !sf) { free(sv); free(sf); build_mark_done(&p->state, 2); return; }
    p->nbinds = vk_reflect(sv, nv, p->binds, MAX_BIND);
    p->nbinds += vk_reflect(sf, nf, p->binds + p->nbinds, MAX_BIND - p->nbinds);
    p->vs = vk_module(sv, nv);
    p->fs = vk_module(sf, nf);
    free(sv);
    free(sf);
    if (!p->vs || !p->fs) {
        if (p->vs) vkDestroyShaderModule(g_vk.dev, p->vs, NULL);
        if (p->fs) vkDestroyShaderModule(g_vk.dev, p->fs, NULL);
        p->vs = p->fs = VK_NULL_HANDLE;
        build_mark_done(&p->state, 2);
        return;
    }
    p->push_set0 = prog_can_push_set0(p);
#ifdef __ANDROID__
    {   // Dynamic uniform buffers: every draw copies its constant buffers to a new place in transient memory, and with
        // the offsets inside the sets hardly any set matched the previous draw's - one allocated and written per stage
        // per draw (Qualcomm's driver: ~18% of the render thread). With the offsets given at bind time (stage_set),
        // draws of the same buffers and textures share their sets. The game's constant buffers first, then the
        // runtime's tables, up to the device's limit. Set 0 uses push descriptors when available (dynamic UBOs disallowed there).
        static int off = -1;
        if (off < 0) off = getenv("LARECOMP_NO_DYN_UBO") != NULL;
        uint32_t lim = off ? 0 : g_vk.props.limits.maxDescriptorSetUniformBuffersDynamic, used = 0;
        if (lim > 64) lim = 64;  // (draw_'s offset arrays)
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < p->nbinds && used < lim; i++) {
                VkBindingInfo *b = &p->binds[i];
                if (p->push_set0 && b->set == 0) continue;
                bool game = b->binding >= 1 && b->binding < 17;
                if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || game != (pass == 0)) continue;
                b->type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
                used++;
            }
    }
#endif
    p->layout = make_layout(p, 2, VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT);
    if (p->vs && p->fs) {
        atomic_fetch_add(&g_precompute_stats.shaders_compiled, 1);
        if (!atomic_load(&g_precompute_stats.is_warmup_active))
            atomic_fetch_add(&g_precompute_stats.gameplay_shaders_compiled, 1);
    }
    atomic_fetch_add(&stat_compiles, 1);
    atomic_fetch_add(&cum_compiles, 1);
    build_mark_done(&p->state, p->vs && p->fs ? 1 : 2);
}

#ifdef __ANDROID__
static uint64_t hmix(uint64_t h, const void *p, size_t n);  // (below; LARECOMP_DUMP_FS)
#endif

#ifdef __ANDROID__
// The structured control flow (maxwell_structured) unless LARECOMP_NO_STRUCTURE - and not on Qualcomm's own driver,
// whose shader compiler crashed on it inside vkCreateGraphicsPipelines (libllvm-qgl, 2026-10-16: the overworld) -
// LARECOMP_STRUCTURE=1 there anyway
static bool structure_on(void) {
    static int on = -1;
    if (on < 0) {
        extern bool vk_driver_is_qualcomm(void);
        on = !getenv("LARECOMP_NO_STRUCTURE") && (!vk_driver_is_qualcomm() || getenv("LARECOMP_STRUCTURE"));
        if (!on && vk_driver_is_qualcomm()) LOG("[vk] Qualcomm's driver: shaders keep their branch state machine (its compiler)\n");
    }
    return on;
}
#endif

// Qualcomm's driver with the structured control flow (LARECOMP_STRUCTURE=1): its compiler crashed on a shader whose
// structured form has a GLSL switch (a jump table) - those keep their state machine there. LARECOMP_QCOM_SWITCH=1: not.
static bool qcom_no_switch(void) {
    static int on = -1;
    if (on < 0) {
        extern bool vk_driver_is_qualcomm(void);
        on = vk_driver_is_qualcomm() && !getenv("LARECOMP_QCOM_SWITCH");
    }
    return on;
}

#ifdef __ANDROID__
static bool cbwin_wanted(void);  // (below gmem_placed)
#endif

static void translate_program(void *arg) {
    Prog *p = arg;
    pthread_mutex_lock(&translate_lock);
    maxwell_gmem_base = HEAP_BASE;
    maxwell_gmem_size = HEAP_MAX;
#ifdef __ANDROID__
    maxwell_no_int64 = !g_vk.shader_int64 || g_settings.shader_int32 || getenv("LARECOMP_VK_INT32") != NULL;
    maxwell_gmem_map_all = gcopy_mode || gwin_mode;
    maxwell_gmem_miss_log = gcopy_mode && !getenv("LARECOMP_NO_GMISS");
    if (getenv("LARECOMP_GMISS_STAGES"))  // (a test: which stages log misses - 1 vertex, 2 fragment, 32 compute)
        maxwell_gmem_miss_stages = (unsigned)strtoul(getenv("LARECOMP_GMISS_STAGES"), NULL, 0);
    maxwell_brx_window = !getenv("LARECOMP_BRX_ALL_LABELS");
    maxwell_static_stacks = !getenv("LARECOMP_DYN_STACKS");
    maxwell_structured = structure_on();
    maxwell_struct_skips = !getenv("LARECOMP_NO_STRUCT_SKIPS");
    maxwell_no_switch = qcom_no_switch();
    maxwell_no_local_struct = qcom_no_switch() && !getenv("LARECOMP_QCOM_LOCAL");
    maxwell_native_half = !getenv("LARECOMP_BITWISE_HALF");
    maxwell_vs_native_half = !getenv("LARECOMP_VS_BITWISE_HALF");
    maxwell_fp16_half = g_vk.shader_float16 && !getenv("LARECOMP_NO_NATIVE_FP16_HALF");
    maxwell_fast_minmax = !getenv("LARECOMP_SAFE_MATH");
    maxwell_quad_butterfly = g_vk.subgroup_quad && !getenv("LARECOMP_NO_QUAD_BUTTERFLY");
    maxwell_cb_window = cbwin_wanted();
#endif
    p->vi = maxwell_translate_bounded((const uint8_t *)(uintptr_t)p->code[0], p->cmax[0], p->const_bytes[0], STAGE_VERTEX, &p->vkey);
    if (p->vi->msl) {
        p->fkey.vs_out_mask = p->vi->out_mask;
        p->fi = maxwell_translate_bounded((const uint8_t *)(uintptr_t)p->code[1], p->cmax[1], p->const_bytes[1], STAGE_FRAGMENT, &p->fkey);
        p->fs_out_mask = p->fi ? p->fi->out_mask : 0;
    }
    pthread_mutex_unlock(&translate_lock);
    if (!p->vi->msl) {
        LOG("[shader] VS translate failed: %s (code %llx)\n", p->vi->error, (unsigned long long)p->code[0]);
        build_mark_done(&p->state, 2);
        return;
    }
    if (!p->fi->msl) {
        LOG("[shader] FS translate failed: %s\n", p->fi->error);
        build_mark_done(&p->state, 2);
        return;
    }
#ifdef __ANDROID__
    {   // LARECOMP_DUMP_FS=<fs hash, as [gpuprof] / [fshash] print it>: that fragment shader's GLSL (and its vertex
        // shader's) to build/fs_<hash>.glsl, for looking at a slow one
        const char *want = getenv("LARECOMP_DUMP_FS");
        uint64_t h = ryza_guest_readable(p->code[1] + 0x30, 0x200) ? hmix(1469598103934665603ull, (const void *)(uintptr_t)(p->code[1] + 0x30), 0x200) : 0;
        bool hit = false;  // (several: "+"-separated)
        for (const char *e = want; e && *e && !hit;) {
            hit = strtoull(e, (char **)&e, 16) == h;
            while (*e == '+' || *e == ',') e++;
        }
        if (hit) {
            char path[96];  // (one file per vertex shader: an effect's fragment shader is shared by many)
            snprintf(path, sizeof path, "build/fs_%016llx_vs%llx.glsl", (unsigned long long)h, (unsigned long long)p->code[0]);
            FILE *f = fopen(path, "wb");
            if (f) {
                fprintf(f, "// fragment shader %016llx (code %llx)\n%s\n// ---- vertex shader (code %llx)\n%s\n",
                        (unsigned long long)h, (unsigned long long)p->code[1], p->fi->msl, (unsigned long long)p->code[0], p->vi->msl);
                fclose(f);
                LOG("[shader] dumped %s\n", path);
            }
        }
    }
    subst_glsl(p->vi, p->code[0], "vs");
    subst_glsl(p->fi, p->code[1], "fs");
    {   // LARECOMP_SHADER_PATCH=<file> (diagnosis): lines "<fs hash> <vs|fs> <old text>\t<new text>" - every first
        // occurrence of the old text replaced in that stage of the programs with that fragment shader. The effects
        // that share one (BOTW's particles) each have their own vertex shader, at addresses that change from frame to
        // frame: LARECOMP_SHADER_SUBST's files can't name them.
        const char *pf = getenv("LARECOMP_SHADER_PATCH");
        FILE *f = pf ? fopen(pf, "rb") : NULL;
        uint64_t h = (f && ryza_guest_readable(p->code[1] + 0x30, 0x200)) ? hmix(1469598103934665603ull, (const void *)(uintptr_t)(p->code[1] + 0x30), 0x200) : 0;
        char line[1024];
        while (f && fgets(line, sizeof line, f)) {
            unsigned long long lh;
            char st[4];
            int at = 0;
            if (sscanf(line, "%llx %3s %n", &lh, st, &at) != 2 || lh != h || !at) continue;
            char *from = line + at, *tab = strchr(from, '\t'), *to;
            if (!tab) continue;
            *tab = 0, to = tab + 1;
            to[strcspn(to, "\r\n")] = 0;
            ShaderInfo *si = !strcmp(st, "vs") ? p->vi : p->fi;
            char *hit = strstr(si->msl, from);
            if (!hit) { LOG("[shader] patch %llx %s: \"%s\" not found\n", lh, st, from); continue; }
            size_t nf = strlen(from), nt = strlen(to), n = strlen(si->msl);
            char *s = malloc(n - nf + nt + 1);
            memcpy(s, si->msl, (size_t)(hit - si->msl));
            memcpy(s + (hit - si->msl), to, nt);
            strcpy(s + (hit - si->msl) + nt, hit + nf);
            free(si->msl);
            si->msl = s;
            LOG("[shader] patch %llx %s (code %llx): \"%s\" -> \"%s\"\n", lh, st, (unsigned long long)p->code[0], from, to);
        }
        if (f) fclose(f);
    }
#endif
    p->vs_uses_vid = strstr(p->vi->msl, "gl_VertexIndex") != NULL;
    save_glsl(p->vi->msl, p->code[0], "vs");
    save_glsl(p->fi->msl, p->code[1], "fs");
    LOG("[shader] VS+FS translated: vs=%llx fs=%llx\n", (unsigned long long)p->code[0], (unsigned long long)p->code[1]);
    atomic_fetch_add(&g_precompute_stats.shaders_translated, 1);
    run_job(compile_program, p);
}

#define PROG_TAB 4096
static struct { uint64_t key; Prog *prog; } prog_tab[PROG_TAB];

static Prog *get_program(NvnProgram *vnp, NvnProgram *fnp, ShaderKey *vkey, ShaderKey *fkey) {
    if (!vnp || !fnp) return NULL;
    uint64_t vcode = vnp->stages[0].code_addr;
    uint64_t fcode = fnp->stages[1].code_addr;
    if (!vcode || !fcode) return NULL;
    // (the previous draw's program and keys again - most draws: no hashing; the code addresses are part of it, as
    // the program object can be reused for other code)
    static NvnProgram *last_vnp, *last_fnp;
    static uint64_t last_code[2];
    static ShaderKey last_vkey, last_fkey;
    static Prog *last_prog;
    if (last_prog && vnp == last_vnp && fnp == last_fnp && last_code[0] == vcode && last_code[1] == fcode &&
        !memcmp(vkey, &last_vkey, sizeof *vkey) && !memcmp(fkey, &last_fkey, sizeof *fkey))
        return last_prog;
    last_vnp = vnp, last_fnp = fnp, last_code[0] = vcode, last_code[1] = fcode;
    last_vkey = *vkey, last_fkey = *fkey;
    uint64_t h = 0xcbf29ce484222325ull;
    for (int k = 0; k < 8; k++) { h ^= (vcode >> (k * 8)) & 0xFF; h *= 0x100000001B3ull; }
    for (int k = 0; k < 8; k++) { h ^= (fcode >> (k * 8)) & 0xFF; h *= 0x100000001B3ull; }
    h = hash_words(h, vkey, sizeof *vkey);  // (8 bytes a step: the table is in memory only)
    for (int i = 0; i < 8; i++) { h ^= fkey->rt_kind[i]; h *= 0x100000001B3ull; }
#ifdef __ANDROID__
    if (fkey->no_ds_write) { h ^= 0xE1; h *= 0x100000001B3ull; }  // (keys without it hash as before)
    if (fkey->no_shadow) { h ^= 0xE2; h *= 0x100000001B3ull; }
#endif
    if (!h) h = 1;
    uint32_t slot = (uint32_t)(h ^ (h >> 31)) & (PROG_TAB - 1);
    while (prog_tab[slot].key && prog_tab[slot].key != h) slot = (slot + 1) & (PROG_TAB - 1);
    if (prog_tab[slot].key) return last_prog = prog_tab[slot].prog;
    Prog *p = calloc(1, sizeof *p);
    last_prog = p;
    prog_tab[slot].key = h;
    prog_tab[slot].prog = p;
    p->code[0] = vcode;
    p->cmax[0] = vnp->stages[0].const_offset ? vnp->stages[0].const_offset : 0x10000;
    if (vcode >= GUEST_LO && vcode < GUEST_HI && p->cmax[0] > GUEST_HI - vcode) p->cmax[0] = (uint32_t)(GUEST_HI - vcode);
    p->const_bytes[0] = vnp->stages[0].const_offset ? vnp->stages[0].const_size : 0;
    p->code[1] = fcode;
    p->cmax[1] = fnp->stages[1].const_offset ? fnp->stages[1].const_offset : 0x10000;
    if (fcode >= GUEST_LO && fcode < GUEST_HI && p->cmax[1] > GUEST_HI - fcode) p->cmax[1] = (uint32_t)(GUEST_HI - fcode);
    p->const_bytes[1] = fnp->stages[1].const_offset ? fnp->stages[1].const_size : 0;
    p->vkey = *vkey;
    p->fkey = *fkey;
    {
        uint64_t ph = 0xcbf29ce484222325ull;
        if (vcode >= GUEST_LO && vcode + 0x250 <= GUEST_HI)
            ph = hash_words(ph, (const void *)(uintptr_t)(vcode + 0x50), 512);
        else
            ph = hash_words(ph, &vcode, sizeof vcode);
        if (fcode >= GUEST_LO && fcode + 0x250 <= GUEST_HI)
            ph = hash_words(ph, (const void *)(uintptr_t)(fcode + 0x50), 512);
        else
            ph = hash_words(ph, &fcode, sizeof fcode);
        ph = hash_words(ph, vkey, sizeof *vkey);
        ph = hash_words(ph, fkey, sizeof *fkey);
        p->prog_hash = ph ? ph : 1;
    }
    atomic_fetch_add(&stat_compiles_pending, 1);
    run_translate(translate_program, p);
    return p;
}

// ================================================================== vertex formats / fixed function tables
static int attr_kind(uint32_t fmt) {
    switch (fmt) {
    // Pure unsigned integer vertex formats (shader reads uvec4; note: 0x55/0x5B/0x61/0x67 are UI2F float formats)
    case 0x03: case 0x08: case 0x0B: case 0x0F: case 0x14: case 0x17: case 0x1B: case 0x20: case 0x23:
    case 0x27: case 0x2C: case 0x2F: case 0x3E:
    case 0x6F: case 0x74: case 0x77: // UINT (+RGBX8/16/32_UINT)
        return 2;
    // Pure signed integer vertex formats (shader reads ivec4; note: 0x56/0x5C/0x62/0x68 are I2F float formats)
    case 0x04: case 0x09: case 0x0C: case 0x10: case 0x15: case 0x18: case 0x1C: case 0x21: case 0x24:
    case 0x28: case 0x2D: case 0x30: case 0x6A:
    case 0x70: case 0x75: case 0x78: // SINT (+RGBX8/16/32_SINT)
        return 1;
    default: return 0;
    }
}

static VkFormat vertex_format(uint32_t f) {
    switch (f) {
    case 0x01: return VK_FORMAT_R8_UNORM;
    case 0x02: return VK_FORMAT_R8_SNORM;
    case 0x03: return VK_FORMAT_R8_UINT;
    case 0x04: return VK_FORMAT_R8_SINT;
    case 0x05: return VK_FORMAT_R16_SFLOAT;
    case 0x06: return VK_FORMAT_R16_UNORM;
    case 0x07: return VK_FORMAT_R16_SNORM;
    case 0x08: return VK_FORMAT_R16_UINT;
    case 0x09: return VK_FORMAT_R16_SINT;
    case 0x0A: return VK_FORMAT_R32_SFLOAT;
    case 0x0B: return VK_FORMAT_R32_UINT;
    case 0x0C: return VK_FORMAT_R32_SINT;
    case 0x0D: return VK_FORMAT_R8G8_UNORM;
    case 0x0E: return VK_FORMAT_R8G8_SNORM;
    case 0x0F: return VK_FORMAT_R8G8_UINT;
    case 0x10: return VK_FORMAT_R8G8_SINT;
    case 0x11: return VK_FORMAT_R16G16_SFLOAT;
    case 0x12: return VK_FORMAT_R16G16_UNORM;
    case 0x13: return VK_FORMAT_R16G16_SNORM;
    case 0x14: return VK_FORMAT_R16G16_UINT;
    case 0x15: return VK_FORMAT_R16G16_SINT;
    case 0x16: return VK_FORMAT_R32G32_SFLOAT;
    case 0x17: return VK_FORMAT_R32G32_UINT;
    case 0x18: return VK_FORMAT_R32G32_SINT;
    case 0x19: return VK_FORMAT_R8G8B8_UNORM;
    case 0x1A: return VK_FORMAT_R8G8B8_SNORM;
    case 0x1B: return VK_FORMAT_R8G8B8_UINT;
    case 0x1C: return VK_FORMAT_R8G8B8_SINT;
    case 0x1D: return VK_FORMAT_R16G16B16_SFLOAT;
    case 0x1E: return VK_FORMAT_R16G16B16_UNORM;
    case 0x1F: return VK_FORMAT_R16G16B16_SNORM;
    case 0x20: return VK_FORMAT_R16G16B16_UINT;
    case 0x21: return VK_FORMAT_R16G16B16_SINT;
    case 0x22: return VK_FORMAT_R32G32B32_SFLOAT;
    case 0x23: return VK_FORMAT_R32G32B32_UINT;
    case 0x24: return VK_FORMAT_R32G32B32_SINT;
    case 0x25: return VK_FORMAT_R8G8B8A8_UNORM;
    case 0x26: return VK_FORMAT_R8G8B8A8_SNORM;
    case 0x27: return VK_FORMAT_R8G8B8A8_UINT;
    case 0x28: return VK_FORMAT_R8G8B8A8_SINT;
    case 0x29: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0x2A: return VK_FORMAT_R16G16B16A16_UNORM;
    case 0x2B: return VK_FORMAT_R16G16B16A16_SNORM;
    case 0x2C: return VK_FORMAT_R16G16B16A16_UINT;
    case 0x2D: return VK_FORMAT_R16G16B16A16_SINT;
    case 0x2E: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0x2F: return VK_FORMAT_R32G32B32A32_UINT;
    case 0x30: return VK_FORMAT_R32G32B32A32_SINT;
    case 0x39: return VK_FORMAT_R4G4B4A4_UNORM_PACK16;
    case 0x3A: return VK_FORMAT_R5G5B5A1_UNORM_PACK16;
    case 0x3B: return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    case 0x3C: return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case 0x3D: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 0x3E: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case 0x3F: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 0x40: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case 0x69: return VK_FORMAT_A2B10G10R10_SNORM_PACK32;
    case 0x6A: return VK_FORMAT_A2B10G10R10_SINT_PACK32;
    case 0x6B: return VK_FORMAT_A2B10G10R10_USCALED_PACK32;
    case 0x6C: return VK_FORMAT_A2B10G10R10_SSCALED_PACK32;
    // integer-to-float (NVN *_UI2F / *_I2F: the integer's value as a float, the shader reads floats) - Vulkan's
    // USCALED / SSCALED; none at 32 bits there: those are read as the integer's bits (none seen in BOTW)
    case 0x51: return VK_FORMAT_R8_USCALED;
    case 0x52: return VK_FORMAT_R8_SSCALED;
    case 0x53: return VK_FORMAT_R16_USCALED;
    case 0x54: return VK_FORMAT_R16_SSCALED;
    case 0x55: return VK_FORMAT_R32_UINT;
    case 0x56: return VK_FORMAT_R32_SINT;
    case 0x57: return VK_FORMAT_R8G8_USCALED;
    case 0x58: return VK_FORMAT_R8G8_SSCALED;
    case 0x59: return VK_FORMAT_R16G16_USCALED;
    case 0x5A: return VK_FORMAT_R16G16_SSCALED;
    case 0x5B: return VK_FORMAT_R32G32_UINT;
    case 0x5C: return VK_FORMAT_R32G32_SINT;
    case 0x5D: return VK_FORMAT_R8G8B8_USCALED;
    case 0x5E: return VK_FORMAT_R8G8B8_SSCALED;
    case 0x5F: return VK_FORMAT_R16G16B16_USCALED;
    case 0x60: return VK_FORMAT_R16G16B16_SSCALED;
    case 0x61: return VK_FORMAT_R32G32B32_UINT;
    case 0x62: return VK_FORMAT_R32G32B32_SINT;
    case 0x63: return VK_FORMAT_R8G8B8A8_USCALED;
    case 0x64: return VK_FORMAT_R8G8B8A8_SSCALED;
    case 0x65: return VK_FORMAT_R16G16B16A16_USCALED;
    case 0x66: return VK_FORMAT_R16G16B16A16_SSCALED;
    case 0x67: return VK_FORMAT_R32G32B32A32_UINT;
    case 0x68: return VK_FORMAT_R32G32B32A32_SINT;
    case 0x6D: return VK_FORMAT_R8G8B8A8_UNORM;
    case 0x6E: return VK_FORMAT_R8G8B8A8_SNORM;
    case 0x6F: return VK_FORMAT_R8G8B8A8_UINT;
    case 0x70: return VK_FORMAT_R8G8B8A8_SINT;
    case 0x71: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0x72: return VK_FORMAT_R16G16B16A16_UNORM;
    case 0x73: return VK_FORMAT_R16G16B16A16_SNORM;
    case 0x74: return VK_FORMAT_R16G16B16A16_UINT;
    case 0x75: return VK_FORMAT_R16G16B16A16_SINT;
    case 0x76: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0x77: return VK_FORMAT_R32G32B32A32_UINT;
    case 0x78: return VK_FORMAT_R32G32B32A32_SINT;
    case 0x98: case 0x99: return VK_FORMAT_B8G8R8A8_UNORM;
    default: {
        static uint8_t told[256];
        if (!told[f & 255]++) LOG("[vk] vertex format nvn %#x not mapped: read as RGBA32F\n", f);
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
    }
}

static bool vk_vtx_fmt_ok(VkFormat f) {
    if (f == VK_FORMAT_UNDEFINED) return false;
    static uint8_t known[256];  // 1 ok, 2 not
    if ((uint32_t)f < 256) {
        if (!known[f]) {
            VkFormatProperties p;
            vkGetPhysicalDeviceFormatProperties(g_vk.phys, f, &p);
            known[f] = (p.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) ? 1 : 2;
        }
        return known[f] == 1;
    }
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(g_vk.phys, f, &p);
    return (p.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0;
}

static bool nvn_fmt_is_i2f_32(uint32_t fmt) {
    return fmt == 0x55 || fmt == 0x56 || fmt == 0x5B || fmt == 0x5C ||
           fmt == 0x61 || fmt == 0x62 || fmt == 0x67 || fmt == 0x68;
}

static VkFormat vertex_format_supported_checked(uint32_t nvn_fmt, int shader_kind, bool *needs_conv) {
    VkFormat f = vertex_format(nvn_fmt);
    // 32-bit UI2F / I2F formats have no Vulkan *SCALED equivalent; if shader expects float, unpack on CPU.
    if (!(shader_kind == 0 && nvn_fmt_is_i2f_32(nvn_fmt)) && vk_vtx_fmt_ok(f)) {
        if (needs_conv) *needs_conv = false;
        return f;
    }
    if (needs_conv) *needs_conv = true;
    static uint8_t told[256];
    if (!told[nvn_fmt & 255]++) {
        LOG("[vk] vertex format nvn %#x (vk %d, kind %d) unsupported by hardware: CPU decode to RGBA32\n",
            nvn_fmt, (int)f, shader_kind);
    }
    if (shader_kind == 1) return VK_FORMAT_R32G32B32A32_SINT;
    if (shader_kind == 2) return VK_FORMAT_R32G32B32A32_UINT;
    return VK_FORMAT_R32G32B32A32_SFLOAT;
}

static float ryza_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static float ryza_uf11_to_f32(uint32_t v) {
    uint32_t e = (v >> 6) & 0x1Fu;
    uint32_t m = v & 0x3Fu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = 0;
        else {
            e = 1;
            while ((m & 0x40u) == 0) { m <<= 1; e--; }
            m &= 0x3Fu;
            f = ((e + (127 - 15)) << 23) | (m << 17);
        }
    } else if (e == 31) {
        f = 0x7F800000u | (m << 17);
    } else {
        f = ((e + (127 - 15)) << 23) | (m << 17);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static float ryza_uf10_to_f32(uint32_t v) {
    uint32_t e = (v >> 5) & 0x1Fu;
    uint32_t m = v & 0x1Fu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = 0;
        else {
            e = 1;
            while ((m & 0x20u) == 0) { m <<= 1; e--; }
            m &= 0x1Fu;
            f = ((e + (127 - 15)) << 23) | (m << 18);
        }
    } else if (e == 31) {
        f = 0x7F800000u | (m << 18);
    } else {
        f = ((e + (127 - 15)) << 23) | (m << 18);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline float ryza_snorm8(int8_t v) { float f = (float)v / 127.0f; return f < -1.0f ? -1.0f : f; }
static inline float ryza_snorm16(int16_t v) { float f = (float)v / 32767.0f; return f < -1.0f ? -1.0f : f; }
static inline int32_t ryza_sext(uint32_t v, unsigned bits) {
    uint32_t m = 1u << (bits - 1);
    v &= (1u << bits) - 1u;
    return (int32_t)((v ^ m) - m);
}

static uint32_t ryza_fmt_byte_size(uint32_t fmt) {
    if (fmt == 0) return 0;
    const FormatInfo *fi = nvn_format_info(fmt);
    return fi && fi->bpb ? fi->bpb : 16;
}

static bool ryza_decode_attr_typed(uint32_t fmt, int dst_kind, const void *ptr, void *out16) {
    float f[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    int32_t si[4] = {0, 0, 0, 1};
    uint32_t ui[4] = {0, 0, 0, 1};
    bool is_int_src = false;
    bool is_signed_int_src = false;
    bool ok = true;
    const uint8_t *u8 = (const uint8_t *)ptr;
    const int8_t *s8 = (const int8_t *)ptr;
    switch (fmt) {
    case 0x01: f[0] = u8[0] / 255.0f; break;
    case 0x02: f[0] = ryza_snorm8(s8[0]); break;
    case 0x03: is_int_src = true; ui[0] = u8[0]; break;
    case 0x04: is_int_src = is_signed_int_src = true; si[0] = s8[0]; break;
    case 0x0D: f[0] = u8[0] / 255.0f; f[1] = u8[1] / 255.0f; break;
    case 0x0E: f[0] = ryza_snorm8(s8[0]); f[1] = ryza_snorm8(s8[1]); break;
    case 0x0F: is_int_src = true; ui[0] = u8[0]; ui[1] = u8[1]; break;
    case 0x10: is_int_src = is_signed_int_src = true; si[0] = s8[0]; si[1] = s8[1]; break;
    case 0x19: f[0] = u8[0] / 255.0f; f[1] = u8[1] / 255.0f; f[2] = u8[2] / 255.0f; break;
    case 0x1A: f[0] = ryza_snorm8(s8[0]); f[1] = ryza_snorm8(s8[1]); f[2] = ryza_snorm8(s8[2]); break;
    case 0x1B: is_int_src = true; ui[0] = u8[0]; ui[1] = u8[1]; ui[2] = u8[2]; break;
    case 0x1C: is_int_src = is_signed_int_src = true; si[0] = s8[0]; si[1] = s8[1]; si[2] = s8[2]; break;
    case 0x25: f[0] = u8[0] / 255.0f; f[1] = u8[1] / 255.0f; f[2] = u8[2] / 255.0f; f[3] = u8[3] / 255.0f; break;
    case 0x26: f[0] = ryza_snorm8(s8[0]); f[1] = ryza_snorm8(s8[1]); f[2] = ryza_snorm8(s8[2]); f[3] = ryza_snorm8(s8[3]); break;
    case 0x27: is_int_src = true; ui[0] = u8[0]; ui[1] = u8[1]; ui[2] = u8[2]; ui[3] = u8[3]; break;
    case 0x28: is_int_src = is_signed_int_src = true; si[0] = s8[0]; si[1] = s8[1]; si[2] = s8[2]; si[3] = s8[3]; break;
    case 0x05: { uint16_t v; memcpy(&v, ptr, 2); f[0] = ryza_f16_to_f32(v); break; }
    case 0x06: { uint16_t v; memcpy(&v, ptr, 2); f[0] = v / 65535.0f; break; }
    case 0x07: { int16_t v; memcpy(&v, ptr, 2); f[0] = ryza_snorm16(v); break; }
    case 0x08: { uint16_t v; memcpy(&v, ptr, 2); is_int_src = true; ui[0] = v; break; }
    case 0x09: { int16_t v; memcpy(&v, ptr, 2); is_int_src = is_signed_int_src = true; si[0] = v; break; }
    case 0x11: { uint16_t v[2]; memcpy(v, ptr, 4); f[0] = ryza_f16_to_f32(v[0]); f[1] = ryza_f16_to_f32(v[1]); break; }
    case 0x12: { uint16_t v[2]; memcpy(v, ptr, 4); f[0] = v[0] / 65535.0f; f[1] = v[1] / 65535.0f; break; }
    case 0x13: { int16_t v[2]; memcpy(v, ptr, 4); f[0] = ryza_snorm16(v[0]); f[1] = ryza_snorm16(v[1]); break; }
    case 0x14: { uint16_t v[2]; memcpy(v, ptr, 4); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; break; }
    case 0x15: { int16_t v[2]; memcpy(v, ptr, 4); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; break; }
    case 0x1D: { uint16_t v[3]; memcpy(v, ptr, 6); f[0] = ryza_f16_to_f32(v[0]); f[1] = ryza_f16_to_f32(v[1]); f[2] = ryza_f16_to_f32(v[2]); break; }
    case 0x1E: { uint16_t v[3]; memcpy(v, ptr, 6); f[0] = v[0] / 65535.0f; f[1] = v[1] / 65535.0f; f[2] = v[2] / 65535.0f; break; }
    case 0x1F: { int16_t v[3]; memcpy(v, ptr, 6); f[0] = ryza_snorm16(v[0]); f[1] = ryza_snorm16(v[1]); f[2] = ryza_snorm16(v[2]); break; }
    case 0x20: { uint16_t v[3]; memcpy(v, ptr, 6); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; ui[2] = v[2]; break; }
    case 0x21: { int16_t v[3]; memcpy(v, ptr, 6); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; si[2] = v[2]; break; }
    case 0x29: { uint16_t v[4]; memcpy(v, ptr, 8); f[0] = ryza_f16_to_f32(v[0]); f[1] = ryza_f16_to_f32(v[1]); f[2] = ryza_f16_to_f32(v[2]); f[3] = ryza_f16_to_f32(v[3]); break; }
    case 0x2A: { uint16_t v[4]; memcpy(v, ptr, 8); f[0] = v[0] / 65535.0f; f[1] = v[1] / 65535.0f; f[2] = v[2] / 65535.0f; f[3] = v[3] / 65535.0f; break; }
    case 0x2B: { int16_t v[4]; memcpy(v, ptr, 8); f[0] = ryza_snorm16(v[0]); f[1] = ryza_snorm16(v[1]); f[2] = ryza_snorm16(v[2]); f[3] = ryza_snorm16(v[3]); break; }
    case 0x2C: { uint16_t v[4]; memcpy(v, ptr, 8); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; ui[2] = v[2]; ui[3] = v[3]; break; }
    case 0x2D: { int16_t v[4]; memcpy(v, ptr, 8); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; si[2] = v[2]; si[3] = v[3]; break; }
    case 0x0A: memcpy(&f[0], ptr, 4); break;
    case 0x0B: is_int_src = true; memcpy(&ui[0], ptr, 4); break;
    case 0x0C: is_int_src = is_signed_int_src = true; memcpy(&si[0], ptr, 4); break;
    case 0x16: memcpy(f, ptr, 8); break;
    case 0x17: is_int_src = true; memcpy(ui, ptr, 8); break;
    case 0x18: is_int_src = is_signed_int_src = true; memcpy(si, ptr, 8); break;
    case 0x22: memcpy(f, ptr, 12); break;
    case 0x23: is_int_src = true; memcpy(ui, ptr, 12); break;
    case 0x24: is_int_src = is_signed_int_src = true; memcpy(si, ptr, 12); break;
    case 0x2E: memcpy(f, ptr, 16); break;
    case 0x2F: is_int_src = true; memcpy(ui, ptr, 16); break;
    case 0x30: is_int_src = is_signed_int_src = true; memcpy(si, ptr, 16); break;
    case 0x39: { uint16_t v; memcpy(&v, ptr, 2); f[0] = ((v >> 12) & 0xF) / 15.0f; f[1] = ((v >> 8) & 0xF) / 15.0f; f[2] = ((v >> 4) & 0xF) / 15.0f; f[3] = (v & 0xF) / 15.0f; break; }
    case 0x3A: { uint16_t v; memcpy(&v, ptr, 2); f[0] = ((v >> 11) & 0x1F) / 31.0f; f[1] = ((v >> 6) & 0x1F) / 31.0f; f[2] = ((v >> 1) & 0x1F) / 31.0f; f[3] = (float)(v & 1u); break; }
    case 0x3B: { uint16_t v; memcpy(&v, ptr, 2); f[0] = ((v >> 10) & 0x1F) / 31.0f; f[1] = ((v >> 5) & 0x1F) / 31.0f; f[2] = (v & 0x1F) / 31.0f; f[3] = (float)((v >> 15) & 1u); break; }
    case 0x3C: { uint16_t v; memcpy(&v, ptr, 2); f[0] = ((v >> 11) & 0x1F) / 31.0f; f[1] = ((v >> 5) & 0x3F) / 63.0f; f[2] = (v & 0x1F) / 31.0f; break; }
    case 0x3D: { uint32_t v; memcpy(&v, ptr, 4); f[0] = (v & 0x3FFu) / 1023.0f; f[1] = ((v >> 10) & 0x3FFu) / 1023.0f; f[2] = ((v >> 20) & 0x3FFu) / 1023.0f; f[3] = ((v >> 30) & 3u) / 3.0f; break; }
    case 0x3E: { uint32_t v; memcpy(&v, ptr, 4); is_int_src = true; ui[0] = v & 0x3FFu; ui[1] = (v >> 10) & 0x3FFu; ui[2] = (v >> 20) & 0x3FFu; ui[3] = (v >> 30) & 3u; break; }
    case 0x3F: { uint32_t v; memcpy(&v, ptr, 4); f[0] = ryza_uf11_to_f32(v & 0x7FFu); f[1] = ryza_uf11_to_f32((v >> 11) & 0x7FFu); f[2] = ryza_uf10_to_f32((v >> 22) & 0x3FFu); break; }
    case 0x40: { uint32_t v; memcpy(&v, ptr, 4); int exp = (int)((v >> 27) & 0x1Fu) - 15 - 9; float sc = ldexpf(1.0f, exp); f[0] = (v & 0x1FFu) * sc; f[1] = ((v >> 9) & 0x1FFu) * sc; f[2] = ((v >> 18) & 0x1FFu) * sc; break; }
    case 0x69: {
        uint32_t v; memcpy(&v, ptr, 4);
        f[0] = ryza_sext(v, 10) / 511.0f; if (f[0] < -1.0f) f[0] = -1.0f;
        f[1] = ryza_sext(v >> 10, 10) / 511.0f; if (f[1] < -1.0f) f[1] = -1.0f;
        f[2] = ryza_sext(v >> 20, 10) / 511.0f; if (f[2] < -1.0f) f[2] = -1.0f;
        int32_t a = ryza_sext(v >> 30, 2); f[3] = a <= -1 ? -1.0f : (float)a;
        break;
    }
    case 0x6A: {
        uint32_t v; memcpy(&v, ptr, 4);
        is_int_src = is_signed_int_src = true;
        si[0] = ryza_sext(v, 10); si[1] = ryza_sext(v >> 10, 10); si[2] = ryza_sext(v >> 20, 10); si[3] = ryza_sext(v >> 30, 2);
        break;
    }
    case 0x6B: { uint32_t v; memcpy(&v, ptr, 4); f[0] = (float)(v & 0x3FFu); f[1] = (float)((v >> 10) & 0x3FFu); f[2] = (float)((v >> 20) & 0x3FFu); f[3] = (float)((v >> 30) & 3u); break; }
    case 0x6C: {
        uint32_t v; memcpy(&v, ptr, 4);
        f[0] = (float)ryza_sext(v, 10); f[1] = (float)ryza_sext(v >> 10, 10); f[2] = (float)ryza_sext(v >> 20, 10); f[3] = (float)ryza_sext(v >> 30, 2);
        break;
    }
    case 0x51: f[0] = (float)u8[0]; break;
    case 0x52: f[0] = (float)s8[0]; break;
    case 0x53: { uint16_t v; memcpy(&v, ptr, 2); f[0] = (float)v; break; }
    case 0x54: { int16_t v; memcpy(&v, ptr, 2); f[0] = (float)v; break; }
    case 0x55: { uint32_t v; memcpy(&v, ptr, 4); is_int_src = true; ui[0] = v; f[0] = (float)v; break; }
    case 0x56: { int32_t v; memcpy(&v, ptr, 4); is_int_src = is_signed_int_src = true; si[0] = v; f[0] = (float)v; break; }
    case 0x57: f[0] = (float)u8[0]; f[1] = (float)u8[1]; break;
    case 0x58: f[0] = (float)s8[0]; f[1] = (float)s8[1]; break;
    case 0x59: { uint16_t v[2]; memcpy(v, ptr, 4); f[0] = (float)v[0]; f[1] = (float)v[1]; break; }
    case 0x5A: { int16_t v[2]; memcpy(v, ptr, 4); f[0] = (float)v[0]; f[1] = (float)v[1]; break; }
    case 0x5B: { uint32_t v[2]; memcpy(v, ptr, 8); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; f[0] = (float)v[0]; f[1] = (float)v[1]; break; }
    case 0x5C: { int32_t v[2]; memcpy(v, ptr, 8); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; f[0] = (float)v[0]; f[1] = (float)v[1]; break; }
    case 0x5D: f[0] = (float)u8[0]; f[1] = (float)u8[1]; f[2] = (float)u8[2]; break;
    case 0x5E: f[0] = (float)s8[0]; f[1] = (float)s8[1]; f[2] = (float)s8[2]; break;
    case 0x5F: { uint16_t v[3]; memcpy(v, ptr, 6); f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; break; }
    case 0x60: { int16_t v[3]; memcpy(v, ptr, 6); f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; break; }
    case 0x61: { uint32_t v[3]; memcpy(v, ptr, 12); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; ui[2] = v[2]; f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; break; }
    case 0x62: { int32_t v[3]; memcpy(v, ptr, 12); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; si[2] = v[2]; f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; break; }
    case 0x63: f[0] = (float)u8[0]; f[1] = (float)u8[1]; f[2] = (float)u8[2]; f[3] = (float)u8[3]; break;
    case 0x64: f[0] = (float)s8[0]; f[1] = (float)s8[1]; f[2] = (float)s8[2]; f[3] = (float)s8[3]; break;
    case 0x65: { uint16_t v[4]; memcpy(v, ptr, 8); f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; f[3] = (float)v[3]; break; }
    case 0x66: { int16_t v[4]; memcpy(v, ptr, 8); f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; f[3] = (float)v[3]; break; }
    case 0x67: { uint32_t v[4]; memcpy(v, ptr, 16); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; ui[2] = v[2]; ui[3] = v[3]; f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; f[3] = (float)v[3]; break; }
    case 0x68: { int32_t v[4]; memcpy(v, ptr, 16); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; si[2] = v[2]; si[3] = v[3]; f[0] = (float)v[0]; f[1] = (float)v[1]; f[2] = (float)v[2]; f[3] = (float)v[3]; break; }
    case 0x6D: f[0] = u8[0] / 255.0f; f[1] = u8[1] / 255.0f; f[2] = u8[2] / 255.0f; f[3] = 1.0f; break;
    case 0x6E: f[0] = ryza_snorm8(s8[0]); f[1] = ryza_snorm8(s8[1]); f[2] = ryza_snorm8(s8[2]); f[3] = 1.0f; break;
    case 0x6F: is_int_src = true; ui[0] = u8[0]; ui[1] = u8[1]; ui[2] = u8[2]; ui[3] = 1; break;
    case 0x70: is_int_src = is_signed_int_src = true; si[0] = s8[0]; si[1] = s8[1]; si[2] = s8[2]; si[3] = 1; break;
    case 0x71: { uint16_t v[3]; memcpy(v, ptr, 6); f[0] = ryza_f16_to_f32(v[0]); f[1] = ryza_f16_to_f32(v[1]); f[2] = ryza_f16_to_f32(v[2]); f[3] = 1.0f; break; }
    case 0x72: { uint16_t v[3]; memcpy(v, ptr, 6); f[0] = v[0] / 65535.0f; f[1] = v[1] / 65535.0f; f[2] = v[2] / 65535.0f; f[3] = 1.0f; break; }
    case 0x73: { int16_t v[3]; memcpy(v, ptr, 6); f[0] = ryza_snorm16(v[0]); f[1] = ryza_snorm16(v[1]); f[2] = ryza_snorm16(v[2]); f[3] = 1.0f; break; }
    case 0x74: { uint16_t v[3]; memcpy(v, ptr, 6); is_int_src = true; ui[0] = v[0]; ui[1] = v[1]; ui[2] = v[2]; ui[3] = 1; break; }
    case 0x75: { int16_t v[3]; memcpy(v, ptr, 6); is_int_src = is_signed_int_src = true; si[0] = v[0]; si[1] = v[1]; si[2] = v[2]; si[3] = 1; break; }
    case 0x76: memcpy(f, ptr, 12); f[3] = 1.0f; break;
    case 0x77: is_int_src = true; memcpy(ui, ptr, 12); ui[3] = 1; break;
    case 0x78: is_int_src = is_signed_int_src = true; memcpy(si, ptr, 12); si[3] = 1; break;
    case 0x98: f[0] = u8[2] / 255.0f; f[1] = u8[1] / 255.0f; f[2] = u8[0] / 255.0f; f[3] = 1.0f; break;
    case 0x99: f[0] = u8[2] / 255.0f; f[1] = u8[1] / 255.0f; f[2] = u8[0] / 255.0f; f[3] = u8[3] / 255.0f; break;
    default: ok = false; break;
    }
    if (is_int_src && !nvn_fmt_is_i2f_32(fmt)) {
        if (is_signed_int_src) {
            for (int c = 0; c < 4; c++) { f[c] = (float)si[c]; ui[c] = (uint32_t)si[c]; }
        } else {
            for (int c = 0; c < 4; c++) { f[c] = (float)ui[c]; si[c] = (int32_t)ui[c]; }
        }
    } else if (!is_int_src && dst_kind != 0) {
        for (int c = 0; c < 4; c++) { si[c] = (int32_t)f[c]; ui[c] = (uint32_t)f[c]; }
    }
    if (dst_kind == 1) memcpy(out16, si, 16);
    else if (dst_kind == 2) memcpy(out16, ui, 16);
    else memcpy(out16, f, 16);
    return ok;
}

static bool ryza_decode_pos(uint32_t fmt, const void *ptr, float out[4]) {
    return ryza_decode_attr_typed(fmt, 0, ptr, out);
}

static VkBlendFactor blend_factor(uint8_t f) {
    switch (f) {
    case 1: return VK_BLEND_FACTOR_ZERO;
    case 2: return VK_BLEND_FACTOR_ONE;
    case 3: return VK_BLEND_FACTOR_SRC_COLOR;
    case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 7: return VK_BLEND_FACTOR_DST_ALPHA;
    case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 9: return VK_BLEND_FACTOR_DST_COLOR;
    case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x10: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 0x11: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 0x12: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 0x13: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 0x61: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x62: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x63: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x64: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: {
        static uint8_t warned[256];
        if (!warned[f]++) LOG("[vk] unknown blend factor %#x\n", f);
        return VK_BLEND_FACTOR_ONE;
    }
    }
}

static VkBlendOp blend_op(uint8_t e) {
    switch (e) {
    case 2: return VK_BLEND_OP_SUBTRACT;
    case 3: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4: return VK_BLEND_OP_MIN;
    case 5: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

static VkCompareOp compare_fn(uint8_t f) {
    switch (f) {
    case 1: return VK_COMPARE_OP_NEVER;
    case 2: return VK_COMPARE_OP_LESS;
    case 3: return VK_COMPARE_OP_EQUAL;
    case 4: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 5: return VK_COMPARE_OP_GREATER;
    case 6: return VK_COMPARE_OP_NOT_EQUAL;
    case 7: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

static VkStencilOp stencil_op(uint8_t o) {
    switch (o) {
    case 2: return VK_STENCIL_OP_ZERO;
    case 3: return VK_STENCIL_OP_REPLACE;
    case 4: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 5: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 6: return VK_STENCIL_OP_INVERT;
    case 7: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 8: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default: return VK_STENCIL_OP_KEEP;
    }
}

static int rt_kind(uint32_t f) {
    switch (f) {
    case 0x03: case 0x08: case 0x0B: case 0x0F: case 0x14: case 0x17: case 0x27: case 0x2C: case 0x2F: case 0x3E: return 2;
    case 0x04: case 0x09: case 0x0C: case 0x10: case 0x15: case 0x18: case 0x28: case 0x2D: case 0x30: return 1;
    default: return 0;
    }
}

// Colour target i's format as the draws write it: its view's, when the view names one. BOTW draws its BC4 noise volume
// through a view as RGBA16_UINT (a texel a block); typed by the texture's own format (BC: float), the fragment shader
// wrote floats to an integer target - zero blocks on Mali.
static uint32_t rt_format(int i) {
    return st.rt.has_cview[i] && (st.rt.cview[i].setmask & 4) ? st.rt.cview[i].format : st.rt.color[i]->format;
}

// ================================================================== graphics pipelines
// The draw's states set dynamically with extended dynamic state, baked into the pipeline where the driver lacks it
// (g_vk.eds false: Mali's older drivers); all zero otherwise, so the keys stay as they were. (Depth bias and primitive
// restart: as without extended dynamic state 2, PipeKey.prim_restart.) From LAS Recomp for Android (exec.c PipeFx).
typedef struct {
    uint8_t on, cull, ff, topo, dt, dw, dop, sten;
    uint8_t sop[2][4];  // per face: fail, pass, depth fail, compare
} PipeFx;

// Everything a pipeline bakes in, captured by value so it can be built on a worker thread.
#define ZERO_BINDING_FLOAT 16
#define ZERO_BINDING_INT   17
#define NUM_STREAMS        18
typedef struct {
    Prog *prog;
    uint64_t prog_hash;
    VkFormat color[8], depth, stencil;
    uint32_t ncolor, samples;
    uint32_t attr_fmt[32], attr_off[32], attr_bind[32];
    uint32_t attr_mask;
    uint32_t stride[NUM_STREAMS], divisor[NUM_STREAMS], used_streams;
    uint16_t conv_streams;
    uint8_t blend[8][8];
    uint8_t blend_on, a2c, topo_class, poly_fill, depth_clamp;
    uint8_t prim_restart;  // (no extended dynamic state 2 only: primitive restart is pipeline state then)
    uint32_t write_mask[8];
    PipeFx fx;
} PipeKey;

_Static_assert(sizeof(PipeKey) - offsetof(PipeKey, prog_hash) <= 1024, "PipeKey payload exceeds MAX_PIPE_STATE_PAYLOAD");
static uint32_t pipe_key_payload_size(void) {
    return (uint32_t)(sizeof(PipeKey) - offsetof(PipeKey, prog_hash));
}

typedef struct { PipeKey k; uint64_t hash; VkPipeline pipe; _Atomic int state; } Pipe;  // state: 0 building, 1 ready, 2 failed
#define PIPE_TAB 8192
static struct { uint64_t key; Pipe *pipe; } pipe_tab[PIPE_TAB];
static void vk_prewarm_prog_pipelines(Prog *pr);

// 8 bytes a step (PipeKey is ~700 bytes, hashed per draw); in-memory tables only - hmix values are compared with
// stored constants (fragment-shader hashes) and must not change.
static uint64_t hash_words(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (; n >= 8; n -= 8, b += 8) { uint64_t w; memcpy(&w, b, 8); h = (h ^ w) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; n; n--, b++) { h = (h ^ *b) * 0x100000001B3ull; }
    return h ^ (h >> 32);
}

static uint64_t hmix(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001B3ull; }
    return h;
}

static VkPrimitiveTopology topo_class_base(uint8_t c) {
    return c == 0 ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : c == 1 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

static void build_pipeline(void *arg) {
    Pipe *pp = arg;
    PipeKey *k = &pp->k;
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = k->prog->vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = k->prog->fs, .pName = "main"}};
    VkVertexInputAttributeDescription va[32];
    VkVertexInputBindingDescription vb[NUM_STREAMS];
    VkVertexInputBindingDivisorDescriptionEXT vd[NUM_STREAMS];
    uint32_t na = 0, nb = 0, nd = 0;
    for (int i = 0; i < 32; i++)
        if (k->attr_mask & (1u << i)) va[na++] = (VkVertexInputAttributeDescription){(uint32_t)i, k->attr_bind[i], k->attr_fmt[i], k->attr_off[i]};
    for (uint32_t s = 0; s < NUM_STREAMS; s++) {
        if (!(k->used_streams & (1u << s))) continue;
        bool inst = k->divisor[s] != 0 || s == ZERO_BINDING_FLOAT || s == ZERO_BINDING_INT;
        vb[nb++] = (VkVertexInputBindingDescription){s, k->stride[s], inst ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
        if (inst && k->divisor[s] > 1 && g_vk.divisor) vd[nd++] = (VkVertexInputBindingDivisorDescriptionEXT){s, k->divisor[s]};
    }
    VkPipelineVertexInputDivisorStateCreateInfoEXT dvi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
                                                          .vertexBindingDivisorCount = nd, .pVertexBindingDivisors = vd};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .pNext = nd ? &dvi : NULL,
                                               .vertexBindingDescriptionCount = nb, .pVertexBindingDescriptions = vb,
                                               .vertexAttributeDescriptionCount = na, .pVertexAttributeDescriptions = va};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = topo_class_base(k->topo_class), .primitiveRestartEnable = k->prim_restart};
    VkPipelineViewportStateCreateInfo vs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    // (no extended dynamic state 2: depth bias always on, "off" being a bias of zero - draw_ sets it either way)
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = k->poly_fill ? VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE, .lineWidth = 1,
                                                 .depthClampEnable = k->depth_clamp, .depthBiasEnable = !g_vk.eds2};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = (VkSampleCountFlagBits)k->samples, .alphaToCoverageEnable = k->a2c};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba[8] = {0};
    for (uint32_t i = 0; i < k->ncolor; i++) {
        cba[i].colorWriteMask = k->write_mask[i];
        if ((k->blend_on >> i) & 1) {
            const uint8_t *b = k->blend[i];
            cba[i].blendEnable = VK_TRUE;
            cba[i].srcColorBlendFactor = blend_factor(b[1]);
            cba[i].dstColorBlendFactor = blend_factor(b[2]);
            cba[i].srcAlphaBlendFactor = blend_factor(b[3]);
            cba[i].dstAlphaBlendFactor = blend_factor(b[4]);
            cba[i].colorBlendOp = blend_op(b[5]);
            cba[i].alphaBlendOp = blend_op(b[6]);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .attachmentCount = k->ncolor, .pAttachments = cba};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = NDYN, .pDynamicStates = DYN};
    if (k->fx.on) {  // (no extended dynamic state: the draw's own, PipeFx)
        const PipeFx *x = &k->fx;
        ia.topology = (VkPrimitiveTopology)x->topo;
        rs.cullMode = x->cull;
        rs.frontFace = (VkFrontFace)x->ff;
        ds.depthTestEnable = x->dt;
        ds.depthWriteEnable = x->dw;
        ds.depthCompareOp = (VkCompareOp)x->dop;
        ds.stencilTestEnable = x->sten;
        ds.front = (VkStencilOpState){(VkStencilOp)x->sop[0][0], (VkStencilOp)x->sop[0][1], (VkStencilOp)x->sop[0][2], (VkCompareOp)x->sop[0][3]};
        ds.back = (VkStencilOpState){(VkStencilOp)x->sop[1][0], (VkStencilOp)x->sop[1][1], (VkStencilOp)x->sop[1][2], (VkCompareOp)x->sop[1][3]};
    }
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = k->ncolor,
                                        .pColorAttachmentFormats = k->color, .depthAttachmentFormat = k->depth,
                                        .stencilAttachmentFormat = k->stencil};
    static int depth_only_vs = -1;
    if (depth_only_vs < 0) depth_only_vs = !getenv("LARECOMP_NO_DEPTH_ONLY_VS");
    uint32_t stage_count = (depth_only_vs && k->ncolor == 0 && !k->a2c && k->prog && k->prog->fi &&
                            !k->prog->fi->uses_discard && !k->prog->fi->writes_depth && !k->prog->fi->uses_gmem_store)
                           ? 1u
                           : 2u;
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri, .stageCount = stage_count,
                                       .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs,
                                       .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                       .pColorBlendState = &cb, .pDynamicState = &dy, .layout = k->prog->layout};
    {   // (no dynamic rendering: against a compatible render pass, rpcompat.c)
        VkRenderPass crp = vk_rp_compat(k->ncolor, k->color, k->depth, k->stencil, ms.rasterizationSamples);
        if (crp) pi.pNext = ri.pNext, pi.renderPass = crp;
    }
#ifdef __ANDROID__
    if (g_vk.exec_stats) pi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    {   // LARECOMP_LOG_PIPE=1: each pipeline's shaders before the driver compiles them (a crash in its compiler: the
        // last line names the pair; their sources with LARECOMP_SAVE_MSL, build/glsl/<address>_vs|fs.glsl)
        static int logp = -1;
        if (logp < 0) logp = getenv("LARECOMP_LOG_PIPE") != NULL;
        if (logp) LOG("[pipe] compiling vs %llx fs %llx\n", (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1]);
    }
#endif
    VkResult r = vkCreateGraphicsPipelines(g_vk.dev, g_vk.pcache, 1, &pi, NULL, &pp->pipe);
#ifdef __ANDROID__
    // Safe graphics pipeline fallback: if compilation fails while FP16 RelaxedPrecision is enabled,
    // retry once with an FP32 fragment shader before giving up.
    if (stage_count == 2u && r != VK_SUCCESS && g_settings.fp16_shaders != 0 && k->prog->fi && k->prog->fi->msl) {
        size_t nf_safe = 0;
        uint32_t *sf_safe = vk_glsl_to_spirv_fp32(k->prog->fi->msl, STAGE_FRAGMENT, "fs_fp32", &nf_safe);
        if (sf_safe) {
            VkShaderModule fs_safe = vk_module(sf_safe, nf_safe);
            free(sf_safe);
            if (fs_safe) {
                VkShaderModule orig_fs = stages[1].module;
                stages[1].module = fs_safe;
                VkResult r2 = vkCreateGraphicsPipelines(g_vk.dev, g_vk.pcache, 1, &pi, NULL, &pp->pipe);
                stages[1].module = orig_fs;
                vkDestroyShaderModule(g_vk.dev, fs_safe, NULL);
                if (r2 == VK_SUCCESS) {
                    r = VK_SUCCESS;
                    static _Atomic int n_rec;
                    if (atomic_fetch_add(&n_rec, 1) < 20)
                        LOG("[vk] pipeline recovered with FP32 safe fallback (driver_id=%u): vs %llx fs %llx\n",
                            g_vk.driver_id, (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1]);
                }
            }
        }
    }
    if (r != VK_SUCCESS) {
        static _Atomic int n_dump;
        if (atomic_fetch_add(&n_dump, 1) < 32 && k->prog->vi && k->prog->vi->msl && k->prog->fi && k->prog->fi->msl) {
            char dir[512], pvs[600], pfs[600];
            snprintf(dir, sizeof dir, "%s/pipelines_fallidas", rt_data_root());
            mkdir(dir, 0755);
            snprintf(pvs, sizeof pvs, "%s/%llx_%llx_vs.spv", dir,
                     (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1]);
            snprintf(pfs, sizeof pfs, "%s/%llx_%llx_fs.spv", dir,
                     (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1]);
            size_t nv_d = 0, nf_d = 0;
            uint32_t *sv_d = vk_glsl_to_spirv(k->prog->vi->msl, STAGE_VERTEX, "vs", &nv_d);
            uint32_t *sf_d = vk_glsl_to_spirv(k->prog->fi->msl, STAGE_FRAGMENT, "fs", &nf_d);
            if (sv_d) { FILE *f = fopen(pvs, "wb"); if (f) { fwrite(sv_d, 4, nv_d, f); fclose(f); } free(sv_d); }
            if (sf_d) { FILE *f = fopen(pfs, "wb"); if (f) { fwrite(sf_d, 4, nf_d, f); fclose(f); } free(sf_d); }
            LOG("[vk] pipeline creation failed (%d, driver_id=%u): dumped rejected SPIR-V to %s\n",
                (int)r, g_vk.driver_id, dir);
        }
    }
#else
    if (r != VK_SUCCESS) {
        static int n;
        if (n++ < 10) LOG("[vk] pipeline creation failed: %d\n", r);
    }
#endif
#ifdef __ANDROID__
    if (r == VK_SUCCESS && g_vk.exec_stats) {  // (LARECOMP_SHADER_STATS) one line per compiled stage
        uint64_t fsh = hmix(1469598103934665603ull, (const void *)(uintptr_t)(k->prog->code[1] + 0x30), 0x200);
        VkPipelineInfoKHR pinfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pp->pipe};
        VkPipelineExecutablePropertiesKHR props[4];
        uint32_t ne = 4;
        for (uint32_t e = 0; e < 4; e++) props[e] = (VkPipelineExecutablePropertiesKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
        if (vkGetPipelineExecutablePropertiesKHR(g_vk.dev, &pinfo, &ne, props) >= 0) {
            for (uint32_t e = 0; e < ne; e++) {
                VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pp->pipe, .executableIndex = e};
                VkPipelineExecutableStatisticKHR sts[32];
                uint32_t ns = 32;
                for (uint32_t q = 0; q < 32; q++) sts[q] = (VkPipelineExecutableStatisticKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
                if (vkGetPipelineExecutableStatisticsKHR(g_vk.dev, &ei, &ns, sts) < 0) continue;
                char line[1024];
                int o = snprintf(line, sizeof line, "[stats] fs %016llx vs %llx fs %llx %s:", (unsigned long long)fsh,
                                 (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1], props[e].name);
                for (uint32_t q = 0; q < ns && o < (int)sizeof line - 64; q++) {
                    if (sts[q].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
                        o += snprintf(line + o, sizeof line - o, " %s=%llu", sts[q].name, (unsigned long long)sts[q].value.u64);
                    else if (sts[q].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)
                        o += snprintf(line + o, sizeof line - o, " %s=%lld", sts[q].name, (long long)sts[q].value.i64);
                }
                LOG("%s\n", line);
            }
        }
    }
#endif
    atomic_fetch_add(&stat_compiles, 1);
    atomic_fetch_add(&cum_compiles, 1);
    if (r == VK_SUCCESS) {
        precompute_record_pipeline_hash(pp->hash);
        precompute_record_pipe_state(pp->hash, k->prog_hash,
                                     (const uint8_t *)k + offsetof(PipeKey, prog_hash),
                                     pipe_key_payload_size());
        atomic_store(&s_pcache_dirty, true);
    } else {  // (each failing key once: its draws are dropped)
        static int n;
        if (n++ < 20) LOG("[vk] graphics pipeline failed (%d): vs %llx fs %llx\n", (int)r,
                          (unsigned long long)k->prog->code[0], (unsigned long long)k->prog->code[1]);
    }
    build_mark_done(&pp->state, r == VK_SUCCESS ? 1 : 2);
}

// Replays saved PipeKey variants for a newly compiled Prog from pipe_state_v1.bin so VkPipeline creation
// happens asynchronously before draws request those permutations.
static void vk_prewarm_prog_pipelines(Prog *pr) {
    if (!pr || !pr->prog_hash || !pr->vs || !pr->fs) return;
    enum { PREWARM_BATCH = 16 };
    uint32_t psz = pipe_key_payload_size();
    uint64_t phs[PREWARM_BATCH];
    uint8_t *buf = (uint8_t *)malloc((size_t)PREWARM_BATCH * psz);
    if (!buf) return;
    uint32_t n = precompute_lookup_prog_states(pr->prog_hash, phs, buf, PREWARM_BATCH, psz);
    for (uint32_t i = 0; i < n; i++) {
        uint64_t ph = phs[i];
        if (!ph) continue;
        uint32_t pslot = (uint32_t)(ph ^ (ph >> 29)) & (PIPE_TAB - 1);
        while (pipe_tab[pslot].key && pipe_tab[pslot].key != ph) pslot = (pslot + 1) & (PIPE_TAB - 1);
        if (pipe_tab[pslot].pipe) continue;
        Pipe *pp = (Pipe *)calloc(1, sizeof *pp);
        if (!pp) break;
        pp->k.prog = pr;
        memcpy((uint8_t *)&pp->k + offsetof(PipeKey, prog_hash), buf + (size_t)i * psz, psz);
        pp->k.prog_hash = pr->prog_hash;
        pp->hash = ph;
        pipe_tab[pslot].key = ph;
        pipe_tab[pslot].pipe = pp;
        atomic_fetch_add(&stat_compiles_pending, 1);
        stat_pipes_prewarmed++;
        run_job(build_pipeline, pp);
    }
    free(buf);
}

// ================================================================== feedback snapshots (renderer.m resolve_feedback)
static NvnTexture *feedback_tex[4];
static VkImageView feedback_view[4];
static TexBackend *feedback_snap[4];  // (the snapshot copy itself: array views of it are made at binding)
static int nfeedback;
static NvnTexture *inplace_tex[4];  // (targets this draw samples in place while writing them: resolve_feedback)
static int ninplace;
static int g_inplace_copy = -1;  // (those targets copied instead; -1: not decided yet this boot - vk_exec_reset)
static uint64_t g_cur_fs_hash;
static NvnTexture *snap_tex[8];
static bool snap_ok[8];
static bool snap_fb_dirty[8];
static const char *snap_why[8];
static const char *snap_reason = "?";
static void snapshots_invalidate(NvnTexture *t) {
    for (int i = 0; i < 8; i++)
        if ((!t || snap_tex[i] == t) && snap_ok[i]) { snap_ok[i] = false; snap_fb_dirty[i] = false; snap_why[i] = snap_reason; }
}
static void snapshots_mark_fb_dirty(NvnTexture *t) {
    for (int i = 0; i < 8; i++) if (snap_tex[i] == t && snap_ok[i]) snap_fb_dirty[i] = true;
}
static void snapshots_flush_fb_dirty(const char *why) {
    for (int i = 0; i < 8; i++)
        if (snap_fb_dirty[i]) { snap_fb_dirty[i] = false; if (snap_ok[i]) { snap_ok[i] = false; snap_why[i] = why; } }
}

typedef struct { NvnTexture *key; TexBackend copy; } Snap;
static Snap snaps[16];
static int nsnaps;

// A shader texture's handle: the bound texture's (64-bit handles from cbuf offset 0x20), or for a bindless access the
// 32-bit handle the shader reads from a constant buffer (translate.c: the cbuf load that defines the handle register)
static uint64_t shader_texture_handle(int stage, const ShaderTexture *st_) {
    if (st_->bindless) {
        const Range *u = st_->bindless_cbuf >= 3 && st_->bindless_cbuf < 21 ? &st.ubuf[stage][st_->bindless_cbuf - 3] : NULL;  // (cbuf_base 3)
        if (!u || !u->addr || (uint64_t)st_->bindless_offset + 4 > u->size) return 0;
        return *(const uint32_t *)(uintptr_t)(u->addr + st_->bindless_offset);
    }
    int slot = ((int)st_->handle_offset - 0x20) / 8;
    return (slot >= 0 && slot < 32) ? st.tex[stage][slot] : 0;
}

static NvnTexEntry *shader_texture_entry(int stage, ShaderTexture *st_) {
    uint64_t h = shader_texture_handle(stage, st_);
    uint32_t tic = h & 0xFFFFF;
    if (!h || !st.tpool || tic >= (uint32_t)st.tpool->count) return NULL;
    return &((NvnTexEntry *)st.tpool->entries)[tic];
}

// The 3D scene upscaled for this draw (scene_upscale): sampled instead of the scene texture, at its scale.
static struct { NvnTexture *t; TexBackend *img; VkImageView view; float sx, sy; } scene_up;

// That upscaled image seen through the game's own swizzle for the scene texture. BOTW's quick menu (weapons, shields)
// draws its 1280x720 copy of the world full-screen like a scene composite, through a view forcing alpha to one; the
// copy's alpha is 0, so the plain view drew it transparent - a black background.
static VkImageView scene_up_view(const NvnTexEntry *e) {
    const uint8_t *s = e->has_view && (e->view.setmask & 8) ? e->view.swizzle : e->tex->swizzle;
    uint8_t c[4];
    for (int i = 0; i < 4; i++) c[i] = s[i] <= 5 ? s[i] : (uint8_t)(2 + i);
    if (!(c[0] || c[1] || c[2] || c[3])) c[0] = 2, c[1] = 3, c[2] = 4, c[3] = 5;  // (never set: identity)
    if (vk_format_alpha_one(e->tex->format))
        for (int i = 0; i < 4; i++) if (c[i] == 5) c[i] = 1;
    if (c[0] == 2 && c[1] == 3 && c[2] == 4 && c[3] == 5) return scene_up.view;
    // NVN swizzle 0 zero, 1 one, 2..5 r,g,b,a == VkComponentSwizzle - 1
    VkComponentMapping sw = {(VkComponentSwizzle)(c[0] + 1), (VkComponentSwizzle)(c[1] + 1), (VkComponentSwizzle)(c[2] + 1),
                             (VkComponentSwizzle)(c[3] + 1)};
    return vk_image_view(scene_up.img, VK_IMAGE_VIEW_TYPE_2D, scene_up.img->format, 0, 1, 0, 1, sw, VK_IMAGE_ASPECT_COLOR_BIT);
}
static void scene_upscale(Prog *pr, CmdRec *r);

static NvnTexture *shader_texture_object(int stage, ShaderTexture *st_) {
    NvnTexEntry *e = shader_texture_entry(stage, st_);
    return e ? e->tex : NULL;
}

static bool view_overlaps_rt(const NvnTexEntry *e, const NvnTextureView *rv, bool has_rv) {
    uint32_t r_lv = has_rv && (rv->setmask & 1) ? rv->base_level : 0;
    uint32_t r_ly = has_rv && (rv->setmask & 2) ? rv->min_layer : 0;
    if (r_lv != 0 || r_ly != 0) return false;
    uint32_t lv0 = e->has_view && (e->view.setmask & 1) ? e->view.base_level : 0;
    uint32_t nlv = e->has_view && (e->view.setmask & 1) && e->view.num_levels ? e->view.num_levels : (e->tex->levels > lv0 ? e->tex->levels - lv0 : 1);
    uint32_t ly0 = e->has_view && (e->view.setmask & 2) ? e->view.min_layer : 0;
    uint32_t nly = e->has_view && (e->view.setmask & 2) && e->view.num_layers ? e->view.num_layers : 1;
    return r_lv >= lv0 && r_lv < lv0 + nlv && r_ly >= ly0 && r_ly < ly0 + nly;
}

static bool is_attachment_entry(const NvnTexEntry *e) {
    if (!e || !e->tex) return false;
    {   // LARECOMP_FEEDBACK_ANY_LAYER=1 (test): an array / mipmapped target sampled at any of its layers or levels
        static int any = -1;
        if (any < 0) any = getenv("LARECOMP_FEEDBACK_ANY_LAYER") != NULL;
        if (any && (e->tex->layout.layers > 1 || e->tex->levels > 1))
            for (int i = 0; i < st.rt.ncolor; i++) if (e->tex == st.rt.color[i]) return true;
    }
    if (e->tex == st.rt.depth && view_overlaps_rt(e, &st.rt.dview, st.rt.has_dview != 0)) return true;
    for (int i = 0; i < st.rt.ncolor; i++)
        if (e->tex == st.rt.color[i] && view_overlaps_rt(e, &st.rt.cview[i], st.rt.has_cview[i] != 0)) return true;
    return false;
}

static TexBackend *snapshot_image(NvnTexture *t, TexBackend *src) {
    Snap *s = NULL;
    for (int i = 0; i < nsnaps; i++) if (snaps[i].key == t) s = &snaps[i];
    if (!s) {
        if (nsnaps == 16) { static int rr; s = &snaps[rr++ & 15]; } else s = &snaps[nsnaps++];
        s->key = t;
    }
    TexBackend *d = &s->copy;
    // Every layer and level of a 2D / array texture. BOTW's terrain builds its height array (1024x1024x8 R16, 4 levels)
    // by sampling the array while it renders into it: each layer from the previous one (fs 91fe757c), each level from
    // the level above (fs 35da1c5a), both through a sampler2DArray. A one-layer copy can't be bound there - those
    // reads got an empty dummy, layers 3-7 and the mips stayed zero, and that ground was drawn flat and low
    // (forests floating below the plateau, Link sunk into the grass).
    uint32_t nl = src->depth > 1 ? 1 : (src->layers ? src->layers : 1), nm = src->levels ? src->levels : 1;
    if (d->image && (d->width != src->width || d->height != src->height || d->format != src->format || d->layers != nl ||
                     d->levels != nm)) {
        vk_views_forget(d);  // (resolution change)
        vk_defer_image(d->image, d->mem);
        d->image = VK_NULL_HANDLE;
        d->mem = VK_NULL_HANDLE;
    }
    if (!d->image) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = src->format,
                                .extent = {src->width, src->height, 1}, .mipLevels = nm, .arrayLayers = nl,
                                .samples = (VkSampleCountFlagBits)src->samples, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VK_CHECK(vmaCreateImage(g_vk.vma, &ci, &ai, &d->image, &d->mem, NULL));
        d->format = src->format; d->width = src->width; d->height = src->height; d->depth = 1; d->layers = nl; d->levels = nm;
        d->samples = src->samples; d->aspect = src->aspect; d->base_type = nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        vk_image_init_layout(vk_cmd(), d->image, d->aspect);
    }
    return d;
}

// (debug frames) a depth image's depth values as a greyscale PGM, stretched over its own min..max
static void debug_save_depth(TexBackend *b, const char *path) {
    if (!b || !b->image || !(b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        (b->format != VK_FORMAT_D32_SFLOAT_S8_UINT && b->format != VK_FORMAT_D32_SFLOAT)) return;
    uint64_t n = (uint64_t)b->width * b->height;
    VkSpan out = vk_readback(n * 4);
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkBufferImageCopy c = {.bufferOffset = out.off, .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                           .imageExtent = {b->width, b->height, 1}};
    vkCmdCopyImageToBuffer(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
    renderer_flush();
    vk_readback_ready((uint64_t)n * 4);
    const float *d = out.ptr;
    float lo = 1e30f, hi = -1e30f;
    for (uint64_t i = 0; i < n; i++) { if (d[i] < lo) lo = d[i]; if (d[i] > hi) hi = d[i]; }
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P5 %u %u 255\n", b->width, b->height);
    for (uint64_t i = 0; i < n; i++) fputc(hi > lo ? (int)((d[i] - lo) / (hi - lo) * 255.0f) : 0, f);
    fclose(f);
    LOG("[vk] saved %s (%ux%u depth %.6f..%.6f)\n", path, b->width, b->height, lo, hi);
}

// (debug) LARECOMP_COPY_TRACE=<frame>: draws' attachments / sampled textures, copies and snapshots of that frame ("[ct]")
static bool ct_on(void) {
    static const char *e = (const char *)1;
    if (e == (const char *)1) e = getenv("LARECOMP_COPY_TRACE");
    if (!e) return false;
    static uint64_t memo_f = ~0ull;
    static bool memo;
    uint64_t f = renderer_present_count();
    if (f == memo_f) return memo;
    memo_f = f;
    memo = false;
    for (const char *p = e; *p;) {
        if ((uint64_t)strtoll(p, (char **)&p, 10) == f) { memo = true; break; }
        if (*p == ',') p++; else break;
    }
    if (memo) LOG("[ct] ===== frame %llu\n", (unsigned long long)f);
    return memo;
}
static void ct_draw(Prog *pr, const char *what) {
    LOG("[ct] %s fs %016llx rt", what, (unsigned long long)g_cur_fs_hash);
    for (int i = 0; i < st.rt.ncolor; i++) if (st.rt.color[i]) LOG(" c%d=%p/%#x", i, (void *)st.rt.color[i], st.rt.color[i]->format);
    if (st.rt.depth) LOG(" d=%p/%#x%s", (void *)st.rt.depth, st.rt.depth->format, st.ds[0] && st.ds[1] ? "W" : "");
    LOG(" cm %08x vp %.0f %.0f %.0f %.0f sc %d %d %d %d | tex", st.channel_mask, st.viewport[0][0], st.viewport[0][1], st.viewport[0][2],
        st.viewport[0][3], st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3]);
    ShaderInfo *infos[2] = {pr->vi, pr->fi};
    for (int sg = 0; sg < 2; sg++)
        for (int i = 0; i < (infos[sg] ? infos[sg]->ntex : 0); i++) {
            NvnTexture *t = shader_texture_object(sg, &infos[sg]->tex[i]);
            if (t) LOG(" %s%p/%#x", sg ? "" : "v:", (void *)t, t->format);
        }
    LOG("\n");
}

// ================================================================== copy elision (depth copies)
// The game copies its main depth buffer whole, every frame, into textures that are then only sampled while the
// source keeps its depth (the water / transparency depth input), or that get their depth cleared right away
// (stencil kept). At 3x internal resolution each such copy is ~0.15 ms of pure bandwidth. Instead of copying, the
// destination becomes an alias: sampling it (and copying from it) reads the source's image. The alias ends before
// anything changes either side:
//   - the source is about to be overwritten whole (both aspects cleared): the two images swap - the destination
//     keeps the contents without a copy, the source is cleared in the destination's old image;
//   - the destination is about to be overwritten in some aspects (its depth cleared): only the other aspects are
//     copied (stencil, a quarter of the bytes);
//   - anything else (a draw writing depth / stencil, a partial clear, a copy or upload into either, the
//     destination bound as an attachment, a texture freed or reallocated): the real copy is made first.
// Only same-size, same-format, single-level, single-sample depth/stencil images, whole-image copies.
// LARECOMP_VK_COPY_OPT=0: always copy (the old behaviour).
typedef struct { NvnTexture *src, *dst; VkImage simg, dimg; } CopyAlias;
extern uint32_t vk_view_gen;
static CopyAlias aliases[8];
static uint64_t stat_alias_made, stat_alias_renamed, stat_alias_partial, stat_alias_copied;

static int copy_opt(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("LARECOMP_VK_COPY_OPT"); on = e && *e ? atoi(e) : 1; }
    return on;
}

// still valid: both textures keep the images the alias was made with (a resolution change reallocates them)
static bool alias_valid(const CopyAlias *a) {
    const TexBackend *s = a->src->backend, *d = a->dst->backend;
    return s && d && s->image == a->simg && d->image == a->dimg;
}

static void alias_drop(int i) {
    aliases[i] = aliases[--naliases];
    vk_view_gen++;  // (exec.c's per-frame view memo: the destination's views change)
}

// the real copy of the aspects asked for, into the destination's own image
static void alias_copy(CopyAlias *a, VkImageAspectFlags aspects, const char *why) {
    TexBackend *s = a->src->backend, *d = a->dst->backend;
    aspects &= d->aspect;
    if (!aspects) return;
    vk_end_pass();
    st.rt_dirty = true;
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    gp_mark(cb, "copy texture (deferred, %s%s) %ux%u", why, aspects == d->aspect ? "" : ", stencil only", a->dst->width, a->dst->height);
    VkImageCopy c = {.srcSubresource = {aspects, 0, 0, 1}, .dstSubresource = {aspects, 0, 0, 1}, .extent = {d->width, d->height, 1}};
    vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    if (aspects == d->aspect) stat_alias_copied++; else stat_alias_partial++;
    if (ct_on()) LOG("[ct] alias copy %p -> %p aspects %#x (%s)\n", (void *)a->src, (void *)a->dst, aspects, why);
}

// t is about to be written; full: the aspects of it the write overwrites whole (0: unknown / partial)
static void alias_before_write(NvnTexture *t, VkImageAspectFlags full, const char *why) {
    if (!naliases || !t) return;
    for (int i = naliases - 1; i >= 0; i--) {
        CopyAlias *a = &aliases[i];
        if (!alias_valid(a)) { alias_drop(i); continue; }
        if (a->dst != t) continue;
        // (LARECOMP_VK_COPY_OPT=2: all aspects even then - for comparing the stencil-only copy's cost)
        alias_copy(a, ((TexBackend *)t->backend)->aspect & (copy_opt() == 2 ? ~0u : ~full), why);
        alias_drop(i);
    }
    NvnTexture *heir = NULL;  // t overwritten whole: one destination can take its image instead of a copy
    if (t->backend && (((TexBackend *)t->backend)->aspect & ~full) == 0)
        for (int i = 0; i < naliases && !heir; i++) if (aliases[i].src == t) heir = aliases[i].dst;
    for (int i = naliases - 1; i >= 0; i--) {
        CopyAlias *a = &aliases[i];
        if (a->src != t || a->dst == heir) continue;
        alias_copy(a, ((TexBackend *)a->dst->backend)->aspect, why);
        alias_drop(i);
    }
    int rename = -1;
    for (int i = 0; i < naliases; i++) if (heir && aliases[i].src == t && aliases[i].dst == heir) rename = i;
    if (rename >= 0) {
        CopyAlias *a = &aliases[rename];
        TexBackend *s = a->src->backend, *d = a->dst->backend;
        vk_end_pass();
        st.rt_dirty = true;
        VkImage im = s->image; s->image = d->image; d->image = im;
        VmaAllocation m = s->mem; s->mem = d->mem; d->mem = m;
        vk_views_forget(s);
        vk_views_forget(d);
        stat_alias_renamed++;
        if (ct_on()) LOG("[ct] alias rename %p -> %p (%s)\n", (void *)a->src, (void *)a->dst, why);
        alias_drop(rename);
    }
}

// the texture whose image holds t's contents (t itself unless it is an alias)
static NvnTexture *alias_read(NvnTexture *t) {
    for (int i = 0; i < naliases; i++)
        if (aliases[i].dst == t) {
            if (alias_valid(&aliases[i])) return aliases[i].src;
            alias_drop(i);
            return t;
        }
    return t;
}

// copy_texture: a whole-image copy that can be an alias instead (true: done)
static bool alias_make(NvnTexture *src, NvnTexture *dst, TexBackend *s, TexBackend *d) {
    if (!copy_opt() || src == dst) return false;
    if (!(s->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) return false;
    if (s->format != d->format || s->width != d->width || s->height != d->height || s->aspect != d->aspect || s->levels != 1 ||
        d->levels != 1 || s->layers != 1 || d->layers != 1 || s->depth != 1 || d->depth != 1 || s->samples != 1 || d->samples != 1 ||
        s->base_type != d->base_type || s->presented || d->presented || !s->image || !d->image || !s->gpu_owned || !d->gpu_owned)
        return false;
    // the destination's previous contents (or alias) are replaced whole; a destination that is itself the source of
    // aliases gets those resolved first
    alias_before_write(dst, d->aspect, "copy dst");
    src = alias_read(src);  // (a copy of an alias: of its source)
    s = src->backend;
    if (src == dst) return true;  // (copied back onto itself)
    if (naliases == (int)(sizeof aliases / sizeof aliases[0])) return false;
    aliases[naliases++] = (CopyAlias){src, dst, s->image, d->image};
    vk_view_gen++;
    stat_alias_made++;
    return true;
}

// textures.c: t is being freed - an alias source hands its contents over first
void vk_alias_texture_destroyed(NvnTexture *t) {
    if (naliases) alias_before_write(t, 0, "freed");
}
void vk_alias_reset(void) { naliases = 0; }  // (reboot: every texture goes)

// (renderer_stats, once per stats interval) copies made aliases / renamed / partly or fully copied later
void vk_alias_stats(void) {
    static int n;
    if (!stat_alias_made || (n++ > 5 && n % 30)) return;
    LOG("[vk] copy alias: %llu made, %llu renamed, %llu stencil-only, %llu copied later (live %d)\n",
        (unsigned long long)stat_alias_made, (unsigned long long)stat_alias_renamed, (unsigned long long)stat_alias_partial,
        (unsigned long long)stat_alias_copied, naliases);
    stat_alias_made = stat_alias_renamed = stat_alias_partial = stat_alias_copied = 0;
}

// draws: attachments written (or a destination bound at all) end the aliases involved
static void alias_draw_check(void) {
    if (!naliases) return;
    for (int i = 0; i < st.rt.ncolor; i++)
        if (st.rt.color[i]) alias_before_write(st.rt.color[i], 0, "color target");
    NvnTexture *d = st.rt.depth;
    if (!d) return;
    bool writes = (st.ds[0] && st.ds[1]) || (st.ds[3] && ((st.stencil_mask[0] | st.stencil_mask[1]) & 0xFF));
    bool is_dst = false;
    for (int i = 0; i < naliases; i++) is_dst |= aliases[i].dst == d;
    if (writes || is_dst) alias_before_write(d, 0, writes ? "depth write" : "dst bound");
}

// The attachments a draw writes: bit i color target i (its shader outputs it and its channel mask lets it through),
// bit 8 depth / stencil.
static uint32_t draw_writes(const Prog *pr) {
    uint32_t w = 0;
    for (int i = 0; i < st.rt.ncolor; i++)
        if (st.rt.color[i] && ((pr->fs_out_mask >> (i * 4)) & 0xF) && ((st.channel_mask >> (i * 4)) & 0xF)) w |= 1u << i;
    if (st.rt.depth && ((st.ds[0] && st.ds[1]) || (st.ds[3] && ((st.stencil_mask[0] | st.stencil_mask[1]) & 0xFF)))) w |= 1u << 8;
    return w;
}

static void resolve_feedback(Prog *pr, uint32_t draw_written) {
    nfeedback = 0;
    ninplace = 0;
    static int off = -1;
    if (off < 0) off = getenv("LARECOMP_NO_FEEDBACK") != NULL;
    if (off) return;
    // An attachment only read - not written by this draw nor by an earlier one of its pass - is sampled as it is: the
    // memory holds what the pass loaded, and Vulkan allows that read (no feedback loop without a write). BOTW's decals,
    // light and terrain passes test depth without writing it, or sample a target they mask out: ~15 copies a frame of
    // 1600x900 targets (~2.5 ms of GPU) each time it changed. LARECOMP_FEEDBACK_ALWAYS=1: a copy whenever bound.
    static int always = -1;
    if (always < 0) always = getenv("LARECOMP_FEEDBACK_ALWAYS") != NULL;
    uint32_t written = draw_written | (in_pass && !st.rt_dirty ? pass_written : 0);
    ShaderInfo *infos[2] = {pr->vi, pr->fi};
    for (int sg = 0; sg < 2; sg++)
        for (int i = 0; i < infos[sg]->ntex; i++) {
            NvnTexEntry *e = shader_texture_entry(sg, &infos[sg]->tex[i]);
            if (!is_attachment_entry(e)) continue;
            NvnTexture *t = e->tex;
            if (!always) {
                uint32_t bit = 0;
                if (t == st.rt.depth) bit |= 1u << 8;
                for (int k = 0; k < st.rt.ncolor; k++) if (st.rt.color[k] == t) bit |= 1u << k;
                if (bit && !(written & bit)) {
                    stat_feedback_reads++;
                    if (g_debug_frame && t == st.rt.depth) {  // (debug frames: the depth sampled in place, as it is now)
                        static int nd;
                        char path[128];
                        snprintf(path, sizeof path, "build/fbdepth_%03d_inplace.pgm", nd++);
                        vk_end_pass();
                        debug_save_depth(vk_tex(t, true), path);
                    }
                    continue;
                }
                // A color target the draw writes, sampled in place too (LARECOMP_FEEDBACK_COPY=1: copied, as before).
                // BOTW's terrain decals (fs f984e489, in the G-buffer pass) read and write two of its targets, a
                // barrier every one or two: 32 pairs of 1280x720 copies a frame on the Great Plateau, 11 of its 40 ms
                // of GPU. In place, where a copy was made the pass ends instead, if it wrote the target - begin_pass's
                // barrier makes those writes visible, as the copy had them - and the draws that would have shared the
                // copy (until a barrier, a change of targets or a write by a draw not reading it: the snapshot
                // bookkeeping) share that pass. Those passes of a few draws run in system memory on Turnip (~0.02 ms).
                // Only the writes before the game's last barrier (NVN's rule) left the ground dark: its draws don't
                // fence every write they then read. Sampling a target the pass writes is a feedback loop Vulkan leaves
                // undefined (without VK_EXT_attachment_feedback_loop_layout): on Turnip only, where it was checked
                // frame by frame on the Adreno 830 - Automatic keeps it to the Adreno 8xx (settings.h inplace_reads,
                // the start screen's Driver compatibility; LARECOMP_FEEDBACK_INPLACE=1 on any driver).
                if (g_inplace_copy < 0) {
                    extern bool vk_driver_is_turnip(void);
                    extern bool vk_turnip_path_on(int setting);
                    bool inplace = getenv("LARECOMP_FEEDBACK_INPLACE") || (vk_driver_is_turnip() && vk_turnip_path_on(g_settings.inplace_reads));
                    g_inplace_copy = getenv("LARECOMP_FEEDBACK_COPY") != NULL || !inplace;
                    LOG("[vk] targets a draw writes, sampled by it: %s (%s)\n", g_inplace_copy ? "copies" : "in place",
                        g_settings.inplace_reads < 0 ? "automatic" : "settings");
                }
                extern int vk_ab(const char *what);
                if (!g_inplace_copy && bit && bit < 1u << 8 && AB("copy") != 1) {
                    int si = -1;
                    for (int k = 0; k < 8; k++) if (snap_tex[k] == t) si = k;
                    if (si < 0 || !snap_ok[si]) {
                        if (in_pass && !st.rt_dirty && (pass_written & bit)) st.rt_dirty = true, stat_inplace_breaks++;
                        if (si < 0) { static int rr; si = rr++ & 7; snap_tex[si] = t; }
                        snap_ok[si] = true;
                        snap_fb_dirty[si] = false;
                    }
                    if (ninplace < 4) inplace_tex[ninplace++] = t;
                    stat_feedback_reads++;
                    continue;
                }
            }
            bool have = false;
            for (int k = 0; k < nfeedback; k++) have |= feedback_tex[k] == t;
            if (have || nfeedback == 4) continue;
            static int nosnap = -1;
            if (nosnap < 0) nosnap = getenv("LARECOMP_NO_SNAPSHOT_REUSE") != NULL;
            int si = -1;
            for (int k = 0; k < 8; k++) if (snap_tex[k] == t) si = k;
            TexBackend *src = vk_tex(t, true);
            Snap *existing = NULL;
            for (int k = 0; k < nsnaps; k++) if (snaps[k].key == t && snaps[k].copy.image) existing = &snaps[k];
            VkImageAspectFlags sa = src->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : src->aspect;
            static const VkComponentMapping id = {0};
            if (!nosnap && si >= 0 && snap_ok[si] && existing) {
                feedback_tex[nfeedback] = t;
                feedback_snap[nfeedback] = &existing->copy;
                feedback_view[nfeedback++] = vk_image_view(&existing->copy, VK_IMAGE_VIEW_TYPE_2D, src->format, 0, 1, 0, 1, id, sa);
                continue;
            }
            stat_feedback_copies++;
            if (ct_on()) LOG("[ct] snapshot %p %ux%u (was %s, si %d)\n", (void *)t, src->width, src->height, si >= 0 ? snap_why[si] : "new", si);
            vk_end_pass();
            TexBackend *dst = snapshot_image(t, src);
            VkCommandBuffer cb = vk_cmd();
            vk_full_barrier(cb);
            gp_mark(cb, "feedback snapshot %ux%u fmt %d", src->width, src->height, src->format);
            for (uint32_t lv = 0; lv < dst->levels; lv++) {
                uint32_t w = src->width >> lv, h = src->height >> lv;
                VkImageCopy rg = {.srcSubresource = {src->aspect, lv, 0, dst->layers}, .dstSubresource = {src->aspect, lv, 0, dst->layers},
                                  .extent = {w ? w : 1, h ? h : 1, 1}};
                vkCmdCopyImage(cb, src->image, VK_IMAGE_LAYOUT_GENERAL, dst->image, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
            }
            if (g_debug_frame && (src->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
                static int nd;
                char path[128];
                snprintf(path, sizeof path, "build/fbdepth_%03d_src.pgm", nd);
                debug_save_depth(src, path);
                snprintf(path, sizeof path, "build/fbdepth_%03d_snap.pgm", nd++);
                debug_save_depth(dst, path);
                cb = vk_cmd();
            }
            feedback_tex[nfeedback] = t;
            feedback_snap[nfeedback] = dst;
            feedback_view[nfeedback++] = vk_image_view(dst, VK_IMAGE_VIEW_TYPE_2D, src->format, 0, 1, 0, 1, id, sa);
            if (si < 0) { static int rr; si = rr++ & 7; snap_tex[si] = t; }
            snap_ok[si] = true;
            snap_fb_dirty[si] = false;
            st.rt_dirty = true;
        }
}

// ================================================================== resource binding
static VkDescriptorBufferInfo ubo_span(VkSpan s, uint64_t size) {
    uint64_t max = g_vk.props.limits.maxUniformBufferRange;
    return (VkDescriptorBufferInfo){s.buf, s.off, size > max ? max : size};
}

#ifdef __ANDROID__
// Constant buffers read in place (LARECOMP_UBO_DIRECT=1): with the guest heap placed in GPU memory (vk_heap_place) a
// constant buffer there can be bound as it is, at its offset in the heap buffer, instead of copied for every draw
// (~3 ms of a 60 fps frame in BOTW 1.8.2's world, ~8000 copies). Not the ones the game rewrites inside a command list
// (nvnCommandBufferUpdateUniformBuffer, about one per draw: a draw before the update must not see it, which only a
// copy keeps): their 256-byte blocks are marked when the update is recorded (cmdbuf.c), before the render thread
// translates that list, and stay copied.
enum { UBO_INLINE_SLOTS = 1 << 16 };
static _Atomic uint64_t ubo_inline[UBO_INLINE_SLOTS];  // block index + 1 (open addressing, never removed)
// (cbwin) beside each block, the bytes of it the updates wrote: first | end << 16 (the union of every update's)
static _Atomic uint32_t ubo_inline_span[UBO_INLINE_SLOTS];
static _Atomic uint32_t ubo_inline_gen;  // bumped when a block or its span grows (cbwin_rows' memo)
static int ubo_inline_slot(uint64_t blk) {  // its slot, -1 when not marked, -2 when the table is full
    for (uint32_t i = (uint32_t)(blk * 0x9E3779B97F4A7C15ull >> 48), n = 0; n < UBO_INLINE_SLOTS; i = (i + 1) & (UBO_INLINE_SLOTS - 1), n++) {
        uint64_t v = atomic_load_explicit(&ubo_inline[i], memory_order_acquire);
        if (!v) return -1;
        if (v == blk + 1) return (int)i;
    }
    return -2;
}
static bool ubo_inline_has(uint64_t blk) {
    return ubo_inline_slot(blk) != -1;  // (full: copy everything)
}
void vk_ubo_inline_mark(uint64_t addr, uint64_t size) {
    for (uint64_t blk = addr >> 8; size && blk <= (addr + size - 1) >> 8; blk++) {
        uint64_t lo = addr > blk << 8 ? addr - (blk << 8) : 0, hi = addr + size - (blk << 8);
        if (hi > 256) hi = 256;
        for (uint32_t i = (uint32_t)(blk * 0x9E3779B97F4A7C15ull >> 48), n = 0; n < UBO_INLINE_SLOTS; i = (i + 1) & (UBO_INLINE_SLOTS - 1), n++) {
            uint64_t v = atomic_load_explicit(&ubo_inline[i], memory_order_acquire);
            uint64_t z = 0;
            if (v != blk + 1 && !(!v && atomic_compare_exchange_strong(&ubo_inline[i], &z, blk + 1)) && z != blk + 1) continue;
            uint32_t s = atomic_load_explicit(&ubo_inline_span[i], memory_order_acquire), t;
            do {
                uint32_t a = s ? s & 0xFFFF : (uint32_t)lo, b = s ? s >> 16 : (uint32_t)hi;
                if (lo < a) a = (uint32_t)lo;
                if (hi > b) b = (uint32_t)hi;
                t = a | b << 16;
                if (t == s) break;
            } while (!atomic_compare_exchange_weak(&ubo_inline_span[i], &s, t));
            if (t != s) atomic_fetch_add(&ubo_inline_gen, 1);
            break;
        }
    }
}
static bool ubo_direct(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out);  // (below gmem_buf)
static bool cbwin_bind(int stage, int k, uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out);
static bool gmem_placed_(void);
static uint64_t cbwin_row_(uint64_t addr, uint64_t size);
#endif
// (cbwin) the patch buffers of the draw being bound, vertex and fragment: shader.h maxwell_cb_window
static struct { uint32_t m[4], rows[64][4]; } cbw_patch[2];
static inline void cbw_patch_clear(void) {
    for (int s = 0; s < 2; s++) {
        if (cbw_patch[s].m[0]) {
            uint32_t n = cbw_patch[s].m[2] <= 64 ? cbw_patch[s].m[2] : 64;
            memset(&cbw_patch[s], 0, sizeof cbw_patch[s].m + (size_t)n * sizeof cbw_patch[s].rows[0]);
        }
    }
}

// Constant buffer k of a stage (renderer.m bind_cbufs), copied into transient memory.
// BOTW's half-size passes on a scaled scene (from SavageWindRecomp's up_fix, MIT): the draws that bring its half-size
// buffers (lighting, the sun's shadow mask, the clouds) back to the full image pick, per pixel, the half-size texel whose
// depth is nearest (the deferred lighting's fs 966dae9aeabc743a and its variants, the clouds' fs c233c59930c7a676:
// textureGather of the half-size depth, then the sample point moved toward the best texel). The gather reads the scaled
// image's texels; the move is in the game's: the vertex shader takes the texel grid from a constant row (c[3] row 18 =
// 1600, 900, 1/1600, 1/900), the clouds their step from a fragment constant (1/800, 1/450). Scaled - Video > Internal
// resolution above the game's 1600x900 (75% or 100% of a 3200x1440 screen) - each pixel's lighting came from texels off
// at every depth edge: a dark mesh of dotted lines over the ground and along edges, gone at 50% (players, 2026-10-28).
// In draws that gather from a texture at their target's scale, a vertex constant row (w, h, 1/w, 1/h) with (w, h) the
// target's size times 1/4 .. 4 becomes that size times the gathered texture's own scale, and a fragment constant pair
// (1/w, 1/h) of the gathered texture's size its allocated texel. At the game's own size nothing changes.
// LARECOMP_NO_UPSAMPLE_FIX=1: as before.
static struct { uint32_t gw, gh; float sx, sy; uint32_t tw, th, aw, ah; } up_fix;  // (the draw in progress; sx 0: not one)

static bool up_patch(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out) {  // the vertex stage's texel grid
    const float *g = (const float *)(uintptr_t)addr;
    static float buf[0x10000 / 4];
    static int nlog;
    bool found = false;
    uint64_t nw = (size < sizeof buf ? size : sizeof buf) / 4;
    for (uint64_t i = 0; i + 3 < nw; i += 4) {  // (a vec4: 16-byte aligned)
        float w = g[i], h = g[i + 1];
        if (!(w >= 16 && h >= 16) || fabsf(w * g[i + 2] - 1) > 1e-5f || fabsf(h * g[i + 3] - 1) > 1e-5f) continue;
        bool match = false;
        for (int k = -2; k <= 2 && !match; k++) {
            float f = k < 0 ? 1.0f / (float)(1 << -k) : (float)(1 << k);
            match = w == (float)up_fix.gw * f && h == (float)up_fix.gh * f;
        }
        if (!match) continue;
        if (!found) memcpy(buf, g, nw * 4);
        found = true;
        buf[i] = w * up_fix.sx, buf[i + 1] = h * up_fix.sy;
        buf[i + 2] = g[i + 2] / up_fix.sx, buf[i + 3] = g[i + 3] / up_fix.sy;
        if (nlog < 4) {
            nlog++;
            LOG("[upsample] %ux%u target at %.2fx%.2f: texel grid %gx%g -> %gx%g (vertex constant buffer row %llu)\n", up_fix.gw,
                up_fix.gh, up_fix.sx, up_fix.sy, w, h, buf[i], buf[i + 1], (unsigned long long)(i / 4));
        }
    }
    if (found) *out = ubo_span(vk_transient_copy(buf, nw * 4, 256), nw * 4);
    return found;
}

static bool up_patch_frag(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out) {  // the fragment stage's step
    if (!up_fix.tw || !up_fix.th || (up_fix.tw == up_fix.aw && up_fix.th == up_fix.ah)) return false;
    const float *g = (const float *)(uintptr_t)addr;
    float tx = 1.0f / (float)up_fix.tw, ty = 1.0f / (float)up_fix.th;
    static float buf[0x10000 / 4];
    static int nlog;
    bool found = false;
    uint64_t nw = (size < sizeof buf ? size : sizeof buf) / 4;
    for (uint64_t i = 0; i + 1 < nw; i += 2) {  // (a vec2: 8-byte aligned)
        if (fabsf(g[i] - tx) > tx * 1e-5f || fabsf(g[i + 1] - ty) > ty * 1e-5f) continue;
        if (!found) memcpy(buf, g, nw * 4);
        found = true;
        buf[i] = 1.0f / (float)up_fix.aw, buf[i + 1] = 1.0f / (float)up_fix.ah;
        if (nlog < 4) {
            nlog++;
            LOG("[upsample] %ux%u texture at %ux%u: fragment texel size %g %g -> %g %g (word %llu)\n", up_fix.tw, up_fix.th,
                up_fix.aw, up_fix.ah, tx, ty, buf[i], buf[i + 1], (unsigned long long)i);
        }
    }
    if (found) *out = ubo_span(vk_transient_copy(buf, nw * 4, 256), nw * 4);
    return found;
}

// nn::ui2d: a pane (its vertex constants f, cb3, at least 0x230 bytes) at the layout's middle in x whose rectangle is
// as wide as the 1280-unit layout, centred - at any height and y (a full screen's black, a band across it). The
// rectangle drawn: cb3[33] (size, then origin), in the textured panes' vertex shaders and the window panes' alike (a
// window's frame pieces each; cb3[11] is the whole window's size - by it, every piece of the menu's 4590-wide windows
// counted, the hearts and the rupee too, and moved out g times farther: they jumped when the menu's page turned).
// Off the middle too when it still covers the wide screen there (half its width past the offset by 960 units: a
// menu's dark bands, 4590 wide, slide with its pages - clipped as narrower panes, they left lighter strips each side).
static bool full_width_pane(const float *f) {
    float ax = fabsf(f[19]);
    return f[132] >= 1279.5f && fabsf(f[134] + f[132] * 0.5f) < 0.5f && (ax < 1.0f || f[132] * 0.5f - ax >= 960.0f);
}

// ... or a piece of a window that is (cb3[11]: the window's size): not clipped to the 16:9 part in the menus - the
// menu's dimming is such a window, drawn in pieces (clipped, the cutout at its sides came back). Not moved by it.
static bool full_width_window(const float *f) {
    float ax = fabsf(f[19]);
    return full_width_pane(f) || (f[44] >= 1279.5f && f[44] < 100000.0f && f[45] > 0 && f[46] == 0 && f[47] == 0 &&
                                  (ax < 1.0f || f[44] * 0.5f - ax >= 960.0f));
}

// LARECOMP_LOG_PANEFIX=1 (diagnosis): each layout draw cbuf_info changes for the wide screen, and why
static void panefix_log(const char *why, const float *f) {
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_LOG_PANEFIX") != NULL;
    if (!on) return;
    extern bool framepace_in_menu(void);
    extern bool widescreen_in_menu(void);
    LOG("[panefix] frame %llu fs %016llx %s x %.1f r33 %.0f %.0f r11 %.0f %.0f menu %d/%d\n", (unsigned long long)renderer_present_count(),
        (unsigned long long)g_cur_fs_hash, why, f[19], f[132], f[133], f[44], f[45], framepace_in_menu(), widescreen_in_menu());
}

static VkDescriptorBufferInfo cbuf_info(int stage, ShaderInfo *si, int k, uint32_t gx, uint32_t gy, uint32_t gz) {
    static const uint8_t zeros[0x10000];
    if (k == 0) {
        uint64_t size = si->cbuf_size[0] > 0x800 ? 0x800 : (si->cbuf_size[0] ? si->cbuf_size[0] : 256);
        if (size < 0x500 && stage == 5) size = 0x500;
        bool any_sbuf = (stage == 5);
        if (!any_sbuf) {
            for (int i = 0; i < 16; i++) {
                if (st.sbuf[stage][i].addr || st.sbuf[stage][i].size) { any_sbuf = true; break; }
            }
        }
        if (!any_sbuf) {
            static const uint8_t zero_drv[0x800];
            return ubo_span(copy_dedupe(stage == 1 ? DEDUPE_DRV_F : DEDUPE_DRV_V, zero_drv, size, 256), size);
        }
        uint32_t drv[0x800 / 4] = {0};
        if (stage == 5) {
            drv[0x200 / 4] = gx; drv[0x204 / 4] = gy; drv[0x208 / 4] = gz;
            for (int i = 0; i < 16; i++) {
                uint32_t *u = &drv[(0x210 + 16 * i) / 4];
                u[0] = (uint32_t)st.ubuf[5][i].addr; u[1] = (uint32_t)(st.ubuf[5][i].addr >> 32); u[2] = (uint32_t)st.ubuf[5][i].size;
                uint32_t *e = &drv[(0x310 + 16 * i) / 4];
                e[0] = (uint32_t)st.sbuf[5][i].addr; e[1] = (uint32_t)(st.sbuf[5][i].addr >> 32); e[2] = (uint32_t)st.sbuf[5][i].size;
            }
        } else {
            uint32_t base = 0x110 + 0x100 * (stage == 1 ? 4 : 0);
            for (int i = 0; i < 16; i++) {
                uint32_t *e = &drv[(base + 16 * i) / 4];
                e[0] = (uint32_t)st.sbuf[stage][i].addr;
                e[1] = (uint32_t)(st.sbuf[stage][i].addr >> 32);
                e[2] = (uint32_t)st.sbuf[stage][i].size;
            }
        }
        return ubo_span(copy_dedupe(stage == 5 ? DEDUPE_DRV_C : stage == 1 ? DEDUPE_DRV_F : DEDUPE_DRV_V, drv, size, 256), size);
    }
    if (k == 1) {  // compiler constants stored after the shader code
        NvnShaderStage *ss = st_stage(stage);
        if (!ss || !ss->code_addr) return ubo_span(vk_transient_copy(zeros, 16, 256), 16);
        uint64_t size = ss->const_size ? ss->const_size : 16;
        if (size < si->cbuf_size[1]) size = si->cbuf_size[1];
        if (size > sizeof(zeros)) size = sizeof(zeros);
        uint64_t caddr = ss->code_addr + ss->const_offset;
        if (!ryza_guest_readable(caddr, size)) return ubo_span(vk_transient_copy(zeros, size, 256), size);
        return ubo_span(guest_copy(caddr, size), size);  // (constant: shared per submission)
    }
    int idx = k - 3;  // cbuf_base
    Range r = (idx >= 0 && idx < 18) ? st.ubuf[stage][idx] : (Range){0, 0};
    uint64_t size = si->cbuf_size[k] ? si->cbuf_size[k] : 256;
    if (!r.addr) return ubo_span(vk_transient_copy(zeros, size <= sizeof(zeros) ? size : sizeof(zeros), 256), size <= sizeof(zeros) ? size : sizeof(zeros));
    if ((si->cbuf_dynamic & (1u << k)) && r.size) size = r.size > 0x10000 ? 0x10000 : r.size;
    if (size > r.size && r.size) size = r.size;
    if (size < 16) size = 16;
    if (!ryza_guest_readable(r.addr, size)) {
        uint64_t zsz = size <= sizeof(zeros) ? size : sizeof(zeros);
        return ubo_span(vk_transient_copy(zeros, zsz, 256), zsz);
    }
    if (g_debug_frame && getenv("LARECOMP_DUMP_CBUF_FS")) {
        // (diagnosis) LARECOMP_DUMP_CBUF_FS=<fs hash>+<fs hash>...: in debug frames, every constant buffer of those
        // fragment shaders' draws, as floats (the first 0x400 bytes)
        static uint64_t want[16];
        static int nwant = -1;
        if (nwant < 0) {
            nwant = 0;
            for (const char *e = getenv("LARECOMP_DUMP_CBUF_FS"); *e && nwant < 16;) {
                want[nwant++] = strtoull(e, (char **)&e, 16);
                while (*e == '+' || *e == ',') e++;
            }
        }
        bool hit = false;
        for (int i = 0; i < nwant; i++) hit |= want[i] == g_cur_fs_hash;
        if (hit) {
            const float *f = (const float *)(uintptr_t)r.addr;
            uint64_t n = size < 0x400 ? size / 4 : 0x100;
            LOG("[cbdump] frame %llu fs %016llx stage %d cb%d size %llx:", (unsigned long long)renderer_present_count(),
                (unsigned long long)g_cur_fs_hash, stage, k, (unsigned long long)size);
            for (uint64_t i = 0; i < n; i++) LOG(" %g", f[i]);
            LOG("\n");
        }
    }
    {   // LARECOMP_LOG_FS_CB=<fs hash>:<stage 0 vs / 1 fs>:<cbuf>:<first row>:<rows> (diagnosis): that cbuf of the first
        // draw of that fragment shader each frame, as floats - a value that jumps for one frame shows here
        static uint64_t want = ~0ull, last_frame = ~0ull;
        static int wstage, wk, wrow, wrows;
        if (want == ~0ull) {
            const char *e = getenv("LARECOMP_LOG_FS_CB");
            want = 0;
            if (e) {
                unsigned long long h;
                if (sscanf(e, "%llx:%d:%d:%d:%d", &h, &wstage, &wk, &wrow, &wrows) == 5) want = h;
            }
        }
        if (want && g_cur_fs_hash == want && stage == wstage && k == wk && renderer_present_count() != last_frame) {
            last_frame = renderer_present_count();
            char line[2048];
            int n = 0;
            const float *f = (const float *)(uintptr_t)r.addr;
            for (int i = wrow * 4; i < (wrow + wrows) * 4 && (uint64_t)(i * 4) < size && n < (int)sizeof line - 32; i++)
                n += snprintf(line + n, sizeof line - n, "%s%g", i % 4 ? " " : " | ", f[i]);
            LOG("[fscb] frame %llu cb%d:%s\n", (unsigned long long)last_frame, k, line);
        }
    }
    {   // LARECOMP_DEBUG_ON_FS_CB=<fs hash>:<stage>:<cbuf>:<float index>:<below> (diagnosis): a debug frame (as F9) the
        // frame after that float of the first draw of that fragment shader drops under <below> - the moment a hit-stop
        // starts (cb10's time step), caught without timing a key press. Three times a run at most.
        static uint64_t want = ~0ull, last_frame = ~0ull;
        static int wstage, wk, wi, fired;
        static float below, prev = 1e30f;
        if (want == ~0ull) {
            const char *e = getenv("LARECOMP_DEBUG_ON_FS_CB");
            want = 0;
            if (e) {
                unsigned long long h;
                if (sscanf(e, "%llx:%d:%d:%d:%f", &h, &wstage, &wk, &wi, &below) == 5) want = h;
            }
        }
        if (want && g_cur_fs_hash == want && stage == wstage && k == wk && renderer_present_count() != last_frame &&
            (uint64_t)(wi * 4 + 4) <= size) {
            last_frame = renderer_present_count();
            float v = ((const float *)(uintptr_t)r.addr)[wi];
            if (v < below && prev >= below && fired < 3) {
                extern volatile int g_debug_frame_request;
                g_debug_frame_request = 1;
                fired++;
                LOG("[fscb] frame %llu cb%d[%d] %g -> %g: debug frame next\n", (unsigned long long)last_frame, k, wi, prev, v);
            }
            prev = v;
        }
    }
    {   // LARECOMP_LOG_CBUF=<fs hash>: the first floats of the draws of that fragment shader get in cb3 (its stage's
        // first game buffer), as copied - a race with the game's writes shows here without a debug frame's timing
        static uint64_t want = ~0ull;
        if (want == ~0ull) want = getenv("LARECOMP_LOG_CBUF") ? strtoull(getenv("LARECOMP_LOG_CBUF"), NULL, 16) : 0;
        if (want && g_cur_fs_hash == want && k == 3 && stage != 0) {
            const float *f = (const float *)(uintptr_t)r.addr;
            LOG("[cbuf] %llx: %.3f %.3f %.3f %.3f + %.3f %.3f %.3f %.3f\n", (unsigned long long)r.addr, f[0], f[1], f[2],
                f[3], f[4], f[5], f[6], f[7]);
        }
        if (want && g_cur_fs_hash == want && k == 3 && stage == 0) {  // (and the vertex stage's, 40 floats)
            const float *f = (const float *)(uintptr_t)r.addr;
            char line[640];
            int n = 0;
            for (int i = 0; i < 40 && i * 4 < (int)size; i++) n += snprintf(line + n, sizeof line - n, "%s%.3f", i % 4 ? " " : " | ", f[i]);
            LOG("[cbuf] vs %llx size %llx:%s\n", (unsigned long long)r.addr, (unsigned long long)size, line);
        }
    }
    if (up_fix.sx > 0 && (stage == 0 || stage == 1)) {  // (a scaled scene's half-size upsample: up_fix - before the
        VkDescriptorBufferInfo d;                       //  in-place reads, which would bind the game's own values)
        if (stage == 0 ? up_patch(r.addr, size, &d) : up_patch_frag(r.addr, size, &d)) return d;
    }
#ifdef __ANDROID__
    {
        VkDescriptorBufferInfo d;
        if (ubo_direct(r.addr, size, &d)) return d;
    }
#endif
    // snapshot: later CPU writes must not leak in. Shared by the draws of one submission binding the same range:
    // within a command list nothing writes guest memory (no inline UpdateUniformBuffer: that writes through below
    // and drops the shared copies).
    if (!g_is_ryza && stage == 0 && idx == 0 && size >= 64) {
        // Widescreen: what the HUD's layouts draw through the widened camera moves out towards the screen's edge
        // (widescreen.c widescreen_hud_shift), in its own copy. nn::ui2d's panes: the layout camera's projection in
        // cb3[0..3], the pane's matrix in cb3[4..6] (its x at [4][3]); its text: one matrix, projection times the pane's,
        // whose origin (the text's start) shows where it is - its rows 0 plus a share of row 3 move it on the screen.
        extern float widescreen_hud_shift(float x, float y);
        extern float widescreen_factor(void);
        extern bool widescreen_ui_centred(void);
        const float *f = (const float *)(uintptr_t)r.addr;
        NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
        {   // LARECOMP_LOG_PANES=n (finding the HUD's pieces: widescreen.c widescreen_hud_top): every nth frame (1: 600th), the
            // layouts' panes (x, y in layout units) and texts (their matrix)
            static int lp = -1;
            if (lp < 0) {
                const char *e = getenv("LARECOMP_LOG_PANES");
                lp = e ? atoi(e) > 1 ? atoi(e) : 600 : 0;
            }
            uint64_t pf = renderer_present_count();
            if (lp && pf % lp == 0 && t0 && f[12] == 0 && f[13] == 0 && f[14] == -1.0f && f[1] == 0 && f[2] == 0)
                LOG("[panes] frame %llu fs %016llx size %#llx %s x %.1f y %.1f sx %.3f sy %.3f proj %.4f %.4f row0 %.3f %.3f %.3f %.3f row1 %.3f %.3f %.3f %.3f w %.3f\n",
                    (unsigned long long)pf, (unsigned long long)g_cur_fs_hash, (unsigned long long)size, f[15] == 0 ? "pane" : "text",
                    size >= 0x230 ? f[19] : 0, size >= 0x230 ? f[23] : 0, size >= 0x230 ? f[16] : 0, size >= 0x230 ? f[21] : 0, f[0], f[5],
                    f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[15]);
        }
        if (t0 && vk_texture_scale_group(t0) == RS_OUT && f[12] == 0 && f[13] == 0 && f[14] == -1.0f && f[1] == 0 && f[2] == 0 &&
            f[0] > 0) {
            // The minimap group up top with the on-screen controls (widescreen.c widescreen_hud_top): a pane's y (f[23],
            // layout units) and a text's origin (its rows 1 plus a share of row 3: 360 layout units an NDC unit) - and
            // the widescreen move out to the edge below, done here too
            extern float widescreen_hud_top(float x, float y);
            extern float widescreen_hud_shift(float x, float y);
            bool centred = widescreen_ui_centred();
            float g = centred ? widescreen_factor() : 1.0f, a = fabsf(f[5] / f[0]);
            bool pane = size >= 0x230 && f[15] == 0 && (fabsf(a - 16.0f / 9.0f * g) < 0.01f || fabsf(a - 16.0f / 9.0f) < 0.01f);
            bool text = !pane && f[15] > 1.0f;
            float lx = pane ? f[19] : text ? f[3] / f[15] * g * 640.0f : 0, ly = pane ? f[23] : text ? f[7] / f[15] * 360.0f : 0;
            if (pane && g_cur_fs_hash == 0xd1d87dfe0c81ad63ull && lx > 290.0f && ly < -140.0f) {
                extern void widescreen_minimap_seen(void);  // (the minimap's disc, at 510, -240: it's on screen)
                widescreen_minimap_seen();
            }
            if (pane && g_cur_fs_hash == 0x9b989759db6e6606ull && fabsf(lx) < 1.0f && ly < -200.0f && ly > -270.0f) {
                extern void widescreen_talk_seen(void);  // (a talk's box, at 0, -235)
                widescreen_talk_seen();
            }
            float dy = pane || text ? widescreen_hud_top(lx, ly) : 0;
            if (dy != 0) {
                VkSpan c = vk_transient_copy(f, size, 256);
                extern float widescreen_hud_shift_text(float x, float y);
                float *m = (float *)c.ptr, dx = !centred ? 0 : pane ? widescreen_hud_shift(lx, ly) : widescreen_hud_shift_text(lx, ly);
                if (pane) m[23] += dy, m[19] += dx;
                else {
                    for (int i = 0; i < 4; i++) m[4 + i] += dy / 360.0f * m[12 + i];
                    for (int i = 0; dx != 0 && i < 4; i++) m[i] += dx / (640.0f * g) * m[12 + i];
                }
                return ubo_span(c, size);
            }
        }
        if (widescreen_ui_centred() && t0 && vk_texture_scale_group(t0) == RS_OUT && f[12] == 0 && f[13] == 0 && f[14] == -1.0f &&
            f[1] == 0 && f[2] == 0) {
            float g = widescreen_factor();
            extern bool framepace_in_menu(void);
            if (g_debug_frame && size >= 0x230 && f[15] == 0)
                LOG("[pane] fs %016llx x %.1f y %.1f m %.3f %.3f proj %.3f %.3f wide %d\n", (unsigned long long)g_cur_fs_hash, f[19],
                    f[23], f[16], f[21], f[0], f[5], g_wide_backdrop);
            if (size >= 0x230 && f[15] == 0 && f[0] > 0 && fabsf(f[5] / f[0] - 16.0f / 9.0f * g) < 0.01f && g_wide_backdrop &&
                fabsf(f[19]) < 1.0f && (g_cur_fs_hash == 0xd4fa32dabc35066cull || g_cur_fs_hash == 0xc94630386244616eull)) {
                // (the blurred world: nn::ui2d's textured pane shader, centred; and the pause menu's layer over it that
                // holds the 3D Link and the menu's darkening, c9463038 - left in the middle 16:9 part, it darkened only
                // that part: an edge each side, 2026-10-28)
                VkSpan c = vk_transient_copy(f, size, 256);  // (the pane's x row, about the layout's middle)
                for (int i = 16; i < 20; i++) ((float *)c.ptr)[i] *= g;
                return ubo_span(c, size);
            } else if (size >= 0x230 && f[15] == 0 && f[0] > 0 && fabsf(f[5] / f[0] - 16.0f / 9.0f * g) < 0.01f &&
                       full_width_pane(f)) {
                panefix_log("full-width", f);
                extern void widescreen_band_seen(void);  // (a screen of its own: the HUD stays put, widescreen_hud_shift)
                widescreen_band_seen();
                // A pane as wide as the layout, about its middle (the Game Over screen's black, a menu's dimming, a
                // loading screen's band) covers the widened screen, not only its middle 16:9 part (the world showed at
                // the sides, 2026-10-28), at any scale (the Game Over fade animates it)
                VkSpan c = vk_transient_copy(f, size, 256);
                for (int i = 16; i < 20; i++) ((float *)c.ptr)[i] *= g;
                if (g_cur_fs_hash == 0xe91b1fb6e1eb920bull) g_map_frame = renderer_present_count();  // (the map's terrain)
                return ubo_span(c, size);
            } else if (map_open(g) && size >= 0x230 && f[15] == 0 && f[0] > 0 &&
                       (fabsf(fabsf(f[5] / f[0]) - 16.0f / 9.0f * g) < 0.01f || fabsf(fabsf(f[5] / f[0]) - 16.0f / 9.0f) < 0.01f)) {
                // The map (map_open): its terrain is stretched g times across the wide screen (full-width above), so
                // everything placed on it - markers, names, the frame's pieces - goes g times farther from the middle,
                // keeping its own shape. In the middle 16:9 part they drifted off their places as the map moved
                // sideways, and the frame stopped short of the screen's sides (2026-11-02). (A layout through its own
                // 16:9 camera: narrowed to the widened camera's first, as below.)
                VkSpan c = vk_transient_copy(f, size, 256);
                float *m = (float *)c.ptr;
                if (fabsf(fabsf(f[5] / f[0]) - 16.0f / 9.0f) < 0.01f) for (int i = 0; i < 4; i++) m[i] /= g;
                // (A piece of a layout-wide window, or of the map's dark frame - four panes about the middle, their
                // rectangles reaching +-750, past the layout's sides: stretched whole, or they stopped 50 units short
                // of the screen's edges. A pane past the layout's side - the frame's side pillars, at +-699: moved by
                // the margin it gained, as far over the screen's edge as it was over the 16:9 part's.)
                bool past = fabsf(f[19]) < 1.0f && (f[134] < -640.5f || f[134] + f[132] > 640.5f);
                if (full_width_window(f) || past) for (int i = 16; i < 20; i++) m[i] *= g;
                else m[19] = fabsf(f[19]) <= 640.0f ? f[19] * g : f[19] + copysignf(640.0f * (g - 1), f[19]);
                return ubo_span(c, size);
            } else if (map_open(g) && f[15] > 1.0f && f[0] > 0) {  // (the map's texts: their origin, the same)
                VkSpan c = vk_transient_copy(f, size, 256);
                float *m = (float *)c.ptr;
                if (fabsf(fabsf(f[5] / f[0]) - 16.0f / 9.0f) < 0.01f) for (int i = 0; i < 3; i++) m[i] /= g;  // (narrowed, its
                else m[3] *= g;                                                                                // origin kept)
                return ubo_span(c, size);
            } else if (size >= 0x230 && f[15] == 0 && f[0] > 0 && g > 1.001f && fabsf(f[5] / f[0] - 16.0f / 9.0f) < 0.01f) {
                // A layout drawn through a camera of its own left at 16:9 - the inventory's cursor, the loading
                // screens - would stretch across the wide image (the cursor g times farther from the middle than the
                // rest): its projection's x row as the widened camera's, so it lands in the middle 16:9 part like the
                // others. A pane that is the whole layout (the loading screens' black) still covers the screen. The
                // loading screens were drawn stretched and squeezed back into 16:9 with bars by the present - the
                // image shrank to load and stretched back to the world (2026-10-28).
                panefix_log(full_width_pane(f) ? "16:9-cam full-width" : "16:9-cam", f);
                VkSpan c = vk_transient_copy(f, size, 256);
                float *m = (float *)c.ptr;
                for (int i = 0; i < 4; i++) m[i] /= g;
                if (full_width_pane(f)) {
                    for (int i = 16; i < 20; i++) m[i] *= g;
                    extern void widescreen_band_seen(void);
                    widescreen_band_seen();
                }
                return ubo_span(c, size);
            } else if (size >= 0x230 && f[15] == 0 && f[0] > 0 && fabsf(f[5] / f[0] - 16.0f / 9.0f * g) < 0.01f) {
                float d = widescreen_hud_shift(f[19], f[23]);
                if (d != 0) {
                    panefix_log("hud-shift", f);
                    VkSpan c = vk_transient_copy(f, size, 256);
                    ((float *)c.ptr)[19] += d;
                    return ubo_span(c, size);
                }
            } else if (f[15] > 1.0f && g > 1.001f && f[0] > 0 && fabsf(f[5] / f[0] - 16.0f / 9.0f) < 0.01f) {
                // Text through a layout camera left at 16:9 (a loading screen's tip): its x row narrowed like the
                // panes' projection above, or it sat apart from its box (2026-10-28)
                VkSpan c = vk_transient_copy(f, size, 256);
                for (int i = 0; i < 4; i++) ((float *)c.ptr)[i] /= g;
                return ubo_span(c, size);
            } else if (f[15] > 1.0f) {
                extern float widescreen_hud_shift_text(float x, float y);
                float d = widescreen_hud_shift_text(f[3] / f[15] * g * 640.0f, f[7] / f[15] * 360.0f);  // (layout x, y of the origin)
                if (d != 0) {
                    VkSpan c = vk_transient_copy(f, size, 256);
                    float *m = (float *)c.ptr, k = d / (640.0f * g);  // (that many NDC units)
                    for (int i = 0; i < 4; i++) m[i] += k * m[12 + i];
                    return ubo_span(c, size);
                }
            }
        }
    }
#ifdef __ANDROID__
    if (si->cbwin_mask >> k & 1u) {
        VkDescriptorBufferInfo d;
        if (cbwin_bind(stage, k, r.addr, size, &d)) return d;
    }
    static int log_cbwin = -1;
    if (log_cbwin < 0) log_cbwin = getenv("LARECOMP_LOG_CBWIN") != NULL;
    if (log_cbwin && (si->cbuf_dynamic >> k & 1u)) {  // (the dynamic ones left copied: why)
        static int n;
        if (n < 40 && !(renderer_present_count() % 97)) {
            n++;
            LOG("[cbwin] stage %d cb%d %llx+%llx mask %x placed %d row %llx\n", stage, k, (unsigned long long)r.addr,
                (unsigned long long)size, si->cbwin_mask, gmem_placed_(), (unsigned long long)cbwin_row_(r.addr, size));
        }
    }
#endif
    int dk = (si->cbuf_dynamic >> k) & 1;
    stat_cb_n[dk]++, stat_cb_bytes[dk] += size;
    if (dk && ct_on()) LOG("[ct] dyncbuf stage %d k %d addr %llx size %llx (bound %llx) fs %016llx\n", stage, k, (unsigned long long)r.addr,
                           (unsigned long long)size, (unsigned long long)r.size, (unsigned long long)g_cur_fs_hash);
    return ubo_span(guest_copy(r.addr, size), size);
}

// Global memory (shader LDG/STG, maxwell_gmem_base = HEAP_BASE): the guest heap imported as a GPU buffer
// (VK_EXT_external_memory_host), zero-copy like metal.m's g_guest_buffer, so compute results land in guest
// memory. The import pins its pages, so it covers only the heap the game set up (SetHeapSize), made on first use.
// LARECOMP_VK_NO_GMEM=1: no import, reads return zero.
static VkBuffer gmem_buf;
static VkDeviceMemory gmem_mem;
static uint64_t gmem_size;
#ifdef __ANDROID__
static bool gmem_placed;  // (gmem_buf is the guest heap itself, usable as a uniform buffer: vk_heap_place)

static bool ubo_direct(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("LARECOMP_UBO_DIRECT"); on = e ? atoi(e) != 0 : 1; }
    extern int vk_ab(const char *what);
    if (!(on || AB("ubo") == 1) || !gmem_placed || addr < HEAP_BASE || addr + size > HEAP_BASE + gmem_size) return false;
    uint64_t off = addr - HEAP_BASE;
    if ((off & (g_vk.props.limits.minUniformBufferOffsetAlignment - 1)) || size > g_vk.props.limits.maxUniformBufferRange)
        return false;
    for (uint64_t blk = addr >> 8; blk <= (addr + size - 1) >> 8; blk++)
        if (ubo_inline_has(blk)) return false;
    *out = (VkDescriptorBufferInfo){gmem_buf, off, size};
    return true;
}

// Constant buffers patched per draw (shader.h maxwell_cb_window). BOTW binds a 64 KB constant buffer, always at the
// same address and read with register indices, and rewrites 16 bytes of its first 656 (UpdateUniformBuffer, one row
// or another of them) before nearly every draw. The updates keep it out of ubo_direct, and as each draw needs its own
// snapshot, every draw copied all 64 KB (~14 MB a frame). Instead it is bound in place in the placed heap, and the draw
// copies only the rows the updates write, as they are when it runs (the render thread wrote them through:
// CMD_UPDATE_UNIFORM_BUFFER), into its stage's patch buffer, which its shaders read those rows from. Only for a buffer
// whose updated rows fit in 64 in a row, one such buffer per stage; anything else is copied as before.
// LARECOMP_CB_WINDOW=1: on (off by default, below); LARECOMP_AB=<frames>:cbwin alternates it (the shaders keep the test).
// Off by default since 2026-10-27: in play (1.9.0) the water turned white and the terrain showed stretched "curtains",
// and objects far away grew spikes on a hit - the buffer read in place while the CPU already writes the next frame's
// rows there (the sync lag lets the CPU run a frame ahead). LARECOMP_CB_WINDOW=1: on (a test).
static bool cbwin_wanted(void) {
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_CB_WINDOW") && atoi(getenv("LARECOMP_CB_WINDOW"));
    return on && gmem_placed;
}
// (the update marks are guest addresses: a reboot's game puts other things there)
RT_ON_RESET(ubo_inline_reset) {
    memset((void *)ubo_inline, 0, sizeof ubo_inline);
    memset((void *)ubo_inline_span, 0, sizeof ubo_inline_span);
    atomic_fetch_add(&ubo_inline_gen, 1);
}

// The rows updates write inside [addr, addr + size): the first one's guest address | (the row count (1..64) - 1) << 48,
// 0 without any (or more than 64 rows apart)
static uint64_t cbwin_rows(uint64_t addr, uint64_t size) {
    static struct { uint64_t addr, size, rows; uint32_t gen; } memo[64];
    uint32_t gen = atomic_load_explicit(&ubo_inline_gen, memory_order_acquire);
    uint32_t h = (uint32_t)((addr ^ size * 31) * 0x9E3779B97F4A7C15ull >> 58);
    if (memo[h].addr == addr && memo[h].size == size && memo[h].gen == gen) return memo[h].rows;
    uint64_t lo = ~0ull, hi = 0;
    bool ok = true;
    for (uint64_t blk = addr >> 8; ok && blk <= (addr + size - 1) >> 8; blk++) {
        int i = ubo_inline_slot(blk);
        if (i == -1) continue;
        uint32_t s = i >= 0 ? atomic_load_explicit(&ubo_inline_span[i], memory_order_acquire) : 0;
        if (!s) ok = false;
        uint64_t l = (blk << 8) + (s & 0xFFFF), e = (blk << 8) + (s >> 16);
        if (l < lo) lo = l;
        if (e > hi) hi = e;
    }
    lo &= ~15ull, hi = (hi + 15) & ~15ull;
    uint64_t rows = ok && hi > lo && hi - lo <= 1024 && lo >= addr && hi <= addr + size ? lo | ((hi - lo) / 16 - 1) << 48 : 0;
    static int nlog;
    if (getenv("LARECOMP_LOG_CBWIN") && nlog < 30 && hi)
        nlog++, LOG("[cbwin] %llx+%llx: updated %llx..%llx%s\n", (unsigned long long)addr, (unsigned long long)size,
                    (unsigned long long)lo, (unsigned long long)hi, rows ? "" : " - copied");
    memo[h].addr = addr, memo[h].size = size, memo[h].rows = rows, memo[h].gen = gen;
    return rows;
}

static bool cbwin_bind(int stage, int k, uint64_t addr, uint64_t size, VkDescriptorBufferInfo *out) {
    if ((stage != 0 && stage != 1) || !gmem_placed || cbw_patch[stage].m[0] || AB("cbwin") == 1) return false;
    if (addr < HEAP_BASE || addr + size > HEAP_BASE + gmem_size) return false;
    uint64_t off = addr - HEAP_BASE;
    if ((off & (g_vk.props.limits.minUniformBufferOffsetAlignment - 1)) || size > g_vk.props.limits.maxUniformBufferRange ||
        off > 0xFFFFFFFFull)
        return false;
    uint64_t rows = cbwin_rows(addr, size), first = rows & ((1ull << 48) - 1), n = (rows >> 48) + 1;
    if (!rows) return false;
    memcpy(cbw_patch[stage].rows, (const void *)(uintptr_t)first, n * 16);
    cbw_patch[stage].m[0] = (uint32_t)k + 1;
    cbw_patch[stage].m[1] = (uint32_t)((first - addr) >> 4);
    cbw_patch[stage].m[2] = (uint32_t)n;
    stat_cbwin++;
    *out = (VkDescriptorBufferInfo){gmem_buf, off, size};
    return true;
}
static bool gmem_placed_(void) { return gmem_placed; }
static uint64_t cbwin_row_(uint64_t addr, uint64_t size) { return cbwin_rows(addr, size); }
bool vk_gmem_placed(void) { return gmem_placed; }
#else
bool vk_gmem_placed(void) { return false; }
#endif

static bool gmem_import(uint64_t size) {
    PFN_vkGetMemoryHostPointerPropertiesEXT props =
        (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(g_vk.dev, "vkGetMemoryHostPointerPropertiesEXT");
    VkMemoryHostPointerPropertiesEXT mp = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (!props || props(g_vk.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)(uintptr_t)HEAP_BASE, &mp) != VK_SUCCESS ||
        !mp.memoryTypeBits)
        return false;
    VkImportMemoryHostPointerInfoEXT imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
                                            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                            .pHostPointer = (void *)(uintptr_t)HEAP_BASE};
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp, .allocationSize = size,
                               .memoryTypeIndex = (uint32_t)__builtin_ctz(mp.memoryTypeBits)};
    VkDeviceMemory mem;
    if (vkAllocateMemory(g_vk.dev, &ai, NULL, &mem) != VK_SUCCESS) return false;
    VkExternalMemoryBufferCreateInfo eb = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                                           .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &eb, .size = size,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT};
    VkBuffer buf;
    if (vkCreateBuffer(g_vk.dev, &bi, NULL, &buf) != VK_SUCCESS) { vkFreeMemory(g_vk.dev, mem, NULL); return false; }
    vkBindBufferMemory(g_vk.dev, buf, mem, 0);
    if (gmem_buf) {  // the heap grew: the old import may still be in use by submitted work
        vk_wait_seq(submit_seq);
        vkDestroyBuffer(g_vk.dev, gmem_buf, NULL);
        vkFreeMemory(g_vk.dev, gmem_mem, NULL);
    }
    gmem_buf = buf;
    gmem_mem = mem;
    gmem_size = size;
    LOG("[vk] guest heap imported for shader global memory: %llu MB\n", (unsigned long long)(size >> 20));
    return true;
}

static uint64_t gmem_tried;  // heap size the import was last attempted for (gmem_info imports / re-imports)

#ifdef __ANDROID__
// Turnip (VK_EXT_map_memory_placed): the guest heap *is* GPU memory. When the game sets its heap size (kernel.c
// SetHeapSize, before it writes there), host-visible device memory is mapped over the heap's range at HEAP_BASE itself
// (replacing the window's anonymous pages) and becomes the global memory buffer: shaders read and write the guest's
// own bytes, as with the desktop's import - no CPU copies (gcopy_prepare), and what a compute pass writes the next
// draw reads (the game's lighting: lights listed by compute, read by the fragment shaders). Freed on reset (vkFreeMemory
// unmaps it; runtime/main.c then remaps the whole window). LARECOMP_VK_NO_PLACED=1: off (CPU copies).
bool vk_heap_file_possible(void) { return g_vk.mem_fd; }  // (the start screen's Driver compatibility)

// The heap through an exported file asked for (the setting, or LARECOMP_VK_MEMFD) and possible here (vk_heap_place)
bool vk_heap_file_asked(void) {
    const char *e = getenv("LARECOMP_VK_MEMFD");
    return g_vk.mem_fd && (e ? atoi(e) != 0 : g_settings.heap_file);
}

static sigjmp_buf g_atomic64_probe_jmp;
static volatile sig_atomic_t g_atomic64_probe_active;
static void atomic64_probe_sigbus(int sig) {
    (void)sig;
    if (g_atomic64_probe_active) siglongjmp(g_atomic64_probe_jmp, 1);
    _exit(128 + sig);
}
static bool vk_probe_atomic64(void *page_ptr) {
    if (!page_ptr || page_ptr == MAP_FAILED) return false;
    struct sigaction sa = {0}, old_sa = {0};
    sa.sa_handler = atomic64_probe_sigbus;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGBUS, &sa, &old_sa);
    g_atomic64_probe_active = 1;
    bool ok = false;
    if (sigsetjmp(g_atomic64_probe_jmp, 1) == 0) {
        volatile uint64_t *p64 = (volatile uint64_t *)page_ptr;
        uint64_t expected = *p64;
        (void)__atomic_compare_exchange_n(p64, &expected, expected, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
        ok = true;
    }
    g_atomic64_probe_active = 0;
    sigaction(SIGBUS, &old_sa, NULL);
    return ok;
}

bool vk_heap_place(uint64_t size) {
#ifdef __ANDROID__
    extern void vk_async_drain(void);
    vk_async_drain();  // (the render thread idle: vulkan/async.c)
#endif
    if (!size) return false;
    vk_wait_ready();
    if (gmem_buf) return true;
    // Not placed: the heap stays CPU memory copied for the GPU, and the vertex cache and the texture checks need the
    // OS's write tracking - vk_exec_init turns it on only without placed memory at all, so a Turnip that has it but
    // isn't an Adreno 8xx (Automatic) had neither: every vertex and index buffer copied each frame, ~150 MB, 7-9 fps
    // on an Adreno 730 (issue #31). A page not tracked yet counts as written, so turning it on late is safe.
#define NOT_PLACED() (gcopy_mode ? (gres_init(), plat_write_tracking_enable(HEAP_BASE, HEAP_BASE + HEAP_MAX)) : (void)0, false)
    extern bool vk_heap_file_asked(void);
    extern bool vk_turnip_heap_on(int setting);
    extern bool vk_driver_is_turnip(void);
    extern bool vk_adreno_61x(const char *name);
    extern const char *vk_gpu_name(void);
    bool turnip = vk_driver_is_turnip();
    bool adreno_61x = vk_adreno_61x(vk_gpu_name());
    bool memfd = vk_heap_file_asked() || (!g_vk.map_placed && g_vk.mem_fd && (g_settings.gpu_heap > 0 || (g_settings.gpu_heap < 0 && turnip)));
    if (memfd && g_settings.gpu_heap < 0 && adreno_61x && !vk_heap_file_asked() && !getenv("LARECOMP_VK_MEMFD")) {
        LOG("[vk] skipping automatic memfd GPU heap on Adreno 61x (%s) to avoid SIGBUS on 64-bit atomics\n", vk_gpu_name());
        memfd = false;
    }
    if (g_settings.heap_file && !g_vk.mem_fd)
        LOG("[vk] game memory through a shared file: on in the settings, but this driver can't export its memory (no "
            "VK_KHR_external_memory_fd) - using persistent device-local host-visible coherent arena\n");
    if ((!g_vk.map_placed && !memfd) || getenv("LARECOMP_VK_NO_PLACED")) return NOT_PLACED();
    if (memfd ? g_settings.gpu_heap == 0 : !vk_turnip_heap_on(g_settings.gpu_heap)) {
        LOG("[vk] guest heap as GPU memory: off (%s) - using persistent device-local host-visible coherent arena\n",
            g_settings.gpu_heap < 0 ? "automatic: not Turnip" : "settings");
        return NOT_PLACED();
    }
    {
        long total_kb = 0, avail_kb = 0;
        FILE *f = fopen("/proc/meminfo", "r");
        if (f) {
            char line[128];
            while (fgets(line, sizeof line, f)) {
                long v = 0;
                if (!total_kb && sscanf(line, "MemTotal: %ld kB", &v) == 1) total_kb = v;
                else if (!avail_kb && sscanf(line, "MemAvailable: %ld kB", &v) == 1) avail_kb = v;
                if (total_kb && avail_kb) break;
            }
            fclose(f);
        }
        long budget_kb = (long)(rt_heap_max_bytes() >> 10);
        // Turnip placed/dma-buf heap mappings are demand-paged on KGSL/MSM; allow 6 GB devices (~5.5 GB MemTotal)
        // when at least 1.4 GB is available so Turnip doesn't fall back to CPU copies unnecessarily.
        long min_total_kb = turnip ? 5000L * 1024L : 6800L * 1024L;
        long need_kb = turnip ? 1400L * 1024L : (budget_kb + 512L * 1024L);
        if (((total_kb && total_kb < min_total_kb && g_settings.gpu_heap <= 0) || (avail_kb && avail_kb < need_kb)) &&
            !getenv("LARECOMP_HEAP_ANY_RAM")) {
            LOG("[vk] full guest heap placement deferred (MemTotal %ld MB, MemAvail %ld MB, budget %ld MB): "
                "using 128 MB persistent device-local host-visible coherent arena + dirty-range coalescing\n",
                total_kb >> 10, avail_kb >> 10, need_kb >> 10);
            return NOT_PLACED();
        }
    }
    uint64_t align = g_vk.placed_align > 65536 ? g_vk.placed_align : 65536;
    size = (size + align - 1) & ~(align - 1);
    if ((HEAP_BASE & (align - 1)) || size > HEAP_MAX) {
        LOG("[vk] heap placement: %llx / %llu MB doesn't fit (alignment %llu)\n", (unsigned long long)HEAP_BASE,
            (unsigned long long)(size >> 20), (unsigned long long)align);
        return NOT_PLACED();
    }
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &mp);
    const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkMemoryRequirements mr = {0};
    int type = -1;
    void *p = NULL;
    VkResult r = VK_ERROR_FEATURE_NOT_PRESENT;
    VkExternalMemoryHandleTypeFlagBits ht = g_vk.mem_dmabuf && getenv("LARECOMP_VK_MEMFD_DMABUF")
                                                ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                                                : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    // Try placed maps first (unless memfd was forced/preferred), then OPAQUE_FD, then DMA_BUF_BIT_EXT.
    for (int attempt = memfd ? 1 : 0; attempt < 3; attempt++) {
        bool try_memfd = (attempt > 0);
        if (try_memfd && !g_vk.mem_fd) break;
        if (attempt == 1) {
            ht = g_vk.mem_dmabuf && getenv("LARECOMP_VK_MEMFD_DMABUF")
                     ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                     : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        } else if (attempt == 2) {
            if (!g_vk.mem_dmabuf || ht == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) break;
            ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            LOG("[vk] game memory through a shared file: opaque fd unavailable/unusable - trying dma-buf fallback\n");
        }

        VkExternalMemoryBufferCreateInfo ebi = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = ht};
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = try_memfd ? &ebi : NULL, .size = size,
                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        p = NULL;
        type = -1;
        if (vkCreateBuffer(g_vk.dev, &bi, NULL, &buf) != VK_SUCCESS) {
            r = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        vkGetBufferMemoryRequirements(g_vk.dev, buf, &mr);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if (!(mr.memoryTypeBits & (1u << i)) || (f & need) != need) continue;
            if (type < 0 || (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) type = (int)i;
            if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) break;
        }
        {
            const char *e = getenv("LARECOMP_VK_MEMFD_TYPE");
            if (try_memfd && e && atoi(e) >= 0 && (uint32_t)atoi(e) < mp.memoryTypeCount && (mr.memoryTypeBits & (1u << atoi(e))))
                type = atoi(e);
        }
        VkExportMemoryAllocateInfo exi = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = ht};
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = try_memfd ? &exi : NULL,
                                   .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)type};
        r = type < 0 ? VK_ERROR_FEATURE_NOT_PRESENT : vkAllocateMemory(g_vk.dev, &ai, NULL, &mem);
        if (r == VK_SUCCESS) r = vkBindBufferMemory(g_vk.dev, buf, mem, 0);
        if (r == VK_SUCCESS && try_memfd) {
            int fd = -1;
            VkMemoryGetFdInfoKHR gi = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = mem, .handleType = ht};
            r = vkGetMemoryFdKHR(g_vk.dev, &gi, &fd);
            if (r == VK_SUCCESS && fd >= 0) {
                void *probe_p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                bool probe_ok = vk_probe_atomic64(probe_p);
                if (probe_p != MAP_FAILED) munmap(probe_p, 4096);
                if (!probe_ok) {
                    LOG("[vk] heap atomic64 probe failed (SIGBUS): skipping memfd MAP_FIXED at %llx\n",
                        (unsigned long long)HEAP_BASE);
                    r = VK_ERROR_FEATURE_NOT_PRESENT;
                } else {
                    p = mmap((void *)(uintptr_t)HEAP_BASE, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
                    if (p == MAP_FAILED) p = NULL, r = VK_ERROR_MEMORY_MAP_FAILED;
                }
                close(fd);
            } else if (fd >= 0) {
                close(fd);
            }
        } else if (r == VK_SUCCESS) {
            VkMemoryMapPlacedInfoEXT pl = {.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, .pPlacedAddress = (void *)(uintptr_t)HEAP_BASE};
            VkMemoryMapInfoKHR mi = {.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, .pNext = &pl, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT,
                                     .memory = mem, .offset = 0, .size = VK_WHOLE_SIZE};
            r = vkMapMemory2KHR(g_vk.dev, &mi, &p);
        }
        if (r == VK_SUCCESS && p == (void *)(uintptr_t)HEAP_BASE) {
            memfd = try_memfd;
            break;
        }
        LOG("[vk] heap placement attempt %d failed (%d, mapped at %p, type %d, types 0x%x%s)\n",
            attempt, r, p, type, mr.memoryTypeBits,
            try_memfd ? (ht == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT ? ", dma-buf" : ", opaque-fd") : ", placed");
        if (mem) vkFreeMemory(g_vk.dev, mem, NULL);
        if (p == (void *)(uintptr_t)HEAP_BASE) plat_reset_guest(HEAP_BASE, HEAP_BASE + size);
        if (buf) vkDestroyBuffer(g_vk.dev, buf, NULL);
        mem = VK_NULL_HANDLE;
        buf = VK_NULL_HANDLE;
    }

    if (r != VK_SUCCESS || p != (void *)(uintptr_t)HEAP_BASE || !buf) {
        LOG("[vk] heap placement failed (%d, mapped at %p, type %d): using persistent device-local host-visible coherent arena\n",
            r, p, type);
        return NOT_PLACED();
    }
    plat_write_tracking_reset_range(HEAP_BASE, HEAP_BASE + size);
    gmem_buf = buf;
    gmem_mem = mem;
    gmem_size = size;
    gmem_placed = true;
    gcopy_mode = false;
    gwin_mode = size > g_vk.props.limits.maxStorageBufferRange && !getenv("LARECOMP_VK_NO_GWIN");
    LOG("[vk] guest heap %llu MB is GPU memory (%s at %llx, memory type %d, flags 0x%x, storage range %llu MB)%s\n",
        (unsigned long long)(size >> 20), !memfd ? "placed" : ht == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT ? "a dma-buf mapped" : "an exported file mapped", (unsigned long long)HEAP_BASE, type,
        (unsigned)mp.memoryTypes[type].propertyFlags,
        (unsigned long long)(g_vk.props.limits.maxStorageBufferRange >> 20), gwin_mode ? "; draws reach global memory through windows" : "");
    return true;
}
#undef NOT_PLACED
#endif

static VkDescriptorBufferInfo gmem_info(void) {
    static int off = -1;
    if (off < 0) off = getenv("LARECOMP_VK_NO_GMEM") != NULL || !g_vk.host_import;
    uint64_t want = (kernel_heap_size() + 0xFFFF) & ~0xFFFFull;
    if (want > HEAP_MAX) want = HEAP_MAX;
    if (!off && want > gmem_size && !gmem_import(want)) {
        LOG("[vk] guest heap import failed (%llu MB): shader global memory reads return zero\n", (unsigned long long)(want >> 20));
        off = 1;
    }
#ifdef __ANDROID__
    if (gmem_buf) {  // (a storage buffer's range is limited: 2 GB on Adreno; the heap may be larger)
        uint64_t range = gmem_size < g_vk.props.limits.maxStorageBufferRange ? gmem_size : g_vk.props.limits.maxStorageBufferRange & ~3ull;
        return (VkDescriptorBufferInfo){gmem_buf, 0, range};
    }
#endif
    if (gmem_buf) return (VkDescriptorBufferInfo){gmem_buf, 0, gmem_size};
    static uint32_t zero[1024];
    VkSpan s = vk_transient_copy(zero, sizeof zero, 256);
    return (VkDescriptorBufferInfo){s.buf, s.off, sizeof zero};
}

// Compute dispatches that use global memory: the imported heap is host memory across PCIe on a discrete GPU, and a
// shader storing to it in a loop crawls (the little chain chomps in Madam MeowMeow's house: ~8 ms a frame on a GTX 1660
// Super and on an RTX 3080 Ti alike, which the game then waits for on its fence - 49-53 fps there on the 1660). Before
// such a dispatch its bound storage buffers (sorted, merged) are copied into a device-local buffer, the address table
// (binding GMAP_BUFFER_INDEX) tells the shader (translate.c, GLSL compute) where each range sits, loads and stores
// inside them use that copy, and a shader that stores gets the ranges copied back to the heap right after it (the
// game alternates its buffer sets per frame: the CPU isn't writing them meanwhile). Accesses outside the table use
// the heap as before. LARECOMP_VK_GMEM_FAST=0: no copy (empty table: everything goes to the heap, the old behaviour).
#define GFAST_SIZE (32ull << 20)
static VkBuffer gfast_buf;
static VmaAllocation gfast_mem;
static uint32_t gmap_tab[(GMAP_MAX + 1) * 4];  // this dispatch's table (stage_set copies it into binding 20)
static VkBufferCopy gfast_cp[GMAP_MAX];       // its copies heap -> gfast_buf (reversed after a storing dispatch)
static int gfast_n;

#ifdef __ANDROID__
static VkDescriptorBufferInfo gfast_win;  // (gfast_prepare, heap placed: a window of the heap instead of a copy)
#endif

static VkDescriptorBufferInfo gfast_info(void) {
#ifdef __ANDROID__
    if ((gcopy_mode || gwin_mode) && gc_size) return (VkDescriptorBufferInfo){gc_span.buf, gc_span.off, gc_size};
    if (gfast_win.buffer) return gfast_win;
#endif
    if (!gfast_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = GFAST_SIZE,
                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &gfast_buf, &gfast_mem, NULL));
    }
    return (VkDescriptorBufferInfo){gfast_buf, 0, GFAST_SIZE};
}

static void gfast_prepare(VkCommandBuffer cb) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("LARECOMP_VK_GMEM_FAST"); on = !e || atoi(e) != 0; }
    memset(gmap_tab, 0, sizeof gmap_tab);
    gfast_n = 0;
#ifdef __ANDROID__
    gfast_win = (VkDescriptorBufferInfo){0};
    if (!gcopy_mode) gc_size = 0;  // (a draw's gsnap_prepare copy: not this dispatch's)
#endif
    gmem_info();  // (the heap import, made on first use)
    gfast_info();
    if (!on || !gmem_buf) return;
    struct { uint64_t lo, hi; } r[16];
    int n = 0;
    for (int i = 0; i < 16; i++) {  // heap offsets of the bound storage buffers, 256-aligned
        uint64_t a = st.sbuf[5][i].addr, sz = st.sbuf[5][i].size;
        if (!a || !sz || a < HEAP_BASE || a - HEAP_BASE + sz > gmem_size) continue;
        uint64_t lo = (a - HEAP_BASE) & ~255ull, hi = (a - HEAP_BASE + sz + 255) & ~255ull;
        if (hi > gmem_size) hi = gmem_size;
        int k = n++;
        while (k > 0 && r[k - 1].lo > lo) { r[k] = r[k - 1]; k--; }  // (insertion sort by start)
        r[k].lo = lo; r[k].hi = hi;
    }
    int m = 0;
    for (int i = 0; i < n; i++) {  // merge overlapping / nearby ranges (a small gap costs less than another table entry)
        if (m && r[i].lo <= r[m - 1].hi + 4096) { if (r[i].hi > r[m - 1].hi) r[m - 1].hi = r[i].hi; }
        else r[m++] = r[i];
    }
#ifdef __ANDROID__
    // The heap placed in GPU memory (vk_heap_place) is already where the GPU works best (one memory, no bus): a
    // copy of the ranges and back, with full barriers around each dispatch, only cost time (~3 ms a frame of the
    // overworld's light lists). Only its descriptor's reach is limited (maxStorageBufferRange, 2 GB on Adreno, the
    // heap is larger): the table points into a window of the heap that starts at the first range instead.
    if (gmem_buf && !g_vk.host_import && m && m <= GMAP_MAX) {
        uint64_t al = g_vk.props.limits.minStorageBufferOffsetAlignment ? g_vk.props.limits.minStorageBufferOffsetAlignment : 256;
        uint64_t base = r[0].lo / al * al;
        uint64_t reach = g_vk.props.limits.maxStorageBufferRange & ~3ull;
        if (reach > gmem_size - base) reach = gmem_size - base;
        if (r[m - 1].hi - base <= reach) {
            for (int i = 0; i < m; i++) {
                gmap_tab[i * 4 + 0] = (uint32_t)r[i].lo;
                gmap_tab[i * 4 + 1] = (uint32_t)(r[i].hi - r[i].lo);
                gmap_tab[i * 4 + 2] = (uint32_t)((r[i].lo - base) >> 2);
            }
            gmap_tab[GMAP_MAX * 4] = (uint32_t)m;
            gfast_win = (VkDescriptorBufferInfo){gmem_buf, base, reach};
            return;  // (gfast_n 0: nothing to copy back)
        }
    }
#endif
    VkBufferCopy cp[16];
    uint64_t off = 0;
    for (int i = 0; i < m; i++) {
        uint64_t len = r[i].hi - r[i].lo;
        if (m > GMAP_MAX || off + len > GFAST_SIZE) return;  // (too much: the heap as before)
        cp[i] = (VkBufferCopy){r[i].lo, off, len};
        gmap_tab[i * 4 + 0] = (uint32_t)r[i].lo;
        gmap_tab[i * 4 + 1] = (uint32_t)len;
        gmap_tab[i * 4 + 2] = (uint32_t)(off >> 2);
        off += (len + 255) & ~255ull;
    }
    if (!m) return;
    if (getenv("LARECOMP_LOG_GFAST")) {  // (debug) =<shader code address hex>: that shader's first tables
        static int nlog;
        if (st.program->stages[5].code_addr == strtoull(getenv("LARECOMP_LOG_GFAST"), NULL, 16) && nlog++ < 40) {
            LOG("[gfast] cs %llx: %d ranges, %llu KB:", (unsigned long long)st.program->stages[5].code_addr, m, (unsigned long long)(off >> 10));
            for (int i = 0; i < m; i++) LOG(" %llx+%llx", (unsigned long long)(r[i].lo + HEAP_BASE), (unsigned long long)(r[i].hi - r[i].lo));
            LOG("\n");
        }
    }
    vkCmdCopyBuffer(cb, gmem_buf, gfast_buf, (uint32_t)m, cp);
    vk_full_barrier(cb);
    gmap_tab[GMAP_MAX * 4] = (uint32_t)m;
    memcpy(gfast_cp, cp, (size_t)m * sizeof cp[0]);
    gfast_n = m;
}

// Dispatches one after another with no barrier of the game's between them: NVN orders them only on
// nvnCommandBufferBarrier, so the game keeps them independent - and each full barrier around a small dispatch drains
// the GPU (from TOTKRecompAndroid: ~60 dispatches a frame there, most 1x1x1, GPU -1.3 ms). Between such dispatches no
// barrier then; the one owed after a storing dispatch comes before the next thing that isn't a dispatch, a bind or
// state. LARECOMP_VK_DISPATCH_CHAIN=0: a barrier before every dispatch, as before; LARECOMP_AB=<n>:dbar alternates.
static bool dchain;              // the last GPU work recorded was a dispatch; since then only binds and state
static VkCommandBuffer dchain_cb;
static bool dchain_after;        // that dispatch's barrier after it is still owed
static bool dchain_ok(void) {
    int ab = AB("dbar");
    if (ab >= 0) return ab == 1;
    static int on = -1;
    if (on < 0) on = !getenv("LARECOMP_VK_DISPATCH_CHAIN") || atoi(getenv("LARECOMP_VK_DISPATCH_CHAIN")) != 0;
    return on;
}
static bool dchain_keeps(uint32_t op) {  // (records no GPU work: binds, state, the CPU's uniform updates, list jumps)
    return (op >= CMD_BIND_PROGRAM && op <= CMD_SET_RENDER_ENABLE) || op == CMD_END || op == CMD_JUMP || op == CMD_CALL ||
           op == CMD_UPDATE_UNIFORM_BUFFER || op == CMD_SET_COPY_STRIDES || op == CMD_SET_DEPTH_CLAMP ||
           op == CMD_BIND_TEXTURES_DEFERRED;
}

// After a storing dispatch: its ranges back to the heap (before anything else reads them: draws, the CPU after the fence).
static void gfast_finish(VkCommandBuffer cb) {
#ifdef __ANDROID__
    if (gfast_win.buffer) {  // (stored into the heap itself: visible to what follows)
        if (dchain_ok()) dchain_after = true;
        else vk_full_barrier(cb);
        return;
    }
#endif
    if (!gfast_n) return;
    VkBufferCopy back[GMAP_MAX];
    for (int i = 0; i < gfast_n; i++) back[i] = (VkBufferCopy){gfast_cp[i].dstOffset, gfast_cp[i].srcOffset, gfast_cp[i].size};
    vk_full_barrier(cb);
    vkCmdCopyBuffer(cb, gfast_buf, gmem_buf, (uint32_t)gfast_n, back);
    vk_full_barrier(cb);
    gfast_n = 0;
}

#ifdef __ANDROID__
// ---- global memory without the heap import (Android: neither the Qualcomm driver nor Turnip has
// VK_EXT_external_memory_host). Every stage then reaches global memory through the GMap table (translate.c,
// maxwell_gmem_map_all): before a draw or dispatch whose shaders access it, the storage buffers bound to their stages
// are copied by the CPU into the transient ring (on Adreno the same memory as the CPU's) and the table points there.
// What a storing shader wrote goes back to guest memory once its submission is done (gcopy_retire: from vk_transient
// before the ring reuses a chunk, and after every wait). Without this, global loads read zero: the game's text is
// drawn by a vertex shader that reads its vertices that way (nothing of it showed).
typedef struct { const uint8_t *src; uint64_t addr, len, seq; uint8_t *shadow; const uint64_t *bseq; } GcBack;  // (arena)
static GcBack gc_back[256];
static int gc_nback;
static pthread_mutex_t gc_lock = PTHREAD_MUTEX_INITIALIZER;

static void gcopy_retire(uint64_t done) {
    pthread_mutex_lock(&gc_lock);
    uint64_t ct0 = gc_nback ? plat_now_ns() : 0;
    int k = 0;
    for (int i = 0; i < gc_nback; i++) {
        if (gc_back[i].seq <= done) {
            if (!gc_back[i].shadow) {
                memcpy((void *)(uintptr_t)gc_back[i].addr, gc_back[i].src, gc_back[i].len);
                continue;
            }
            // (the arena: 256 bytes at a time, what the GPU changed since the last upload - the shadow - and the CPU
            // didn't: a block the CPU wrote meanwhile stays the CPU's (gres_sync uploads it); copying whole ranges
            // back undid the CPU's writes made since, for good - wrong shadows while moving)
            uint8_t *g = (uint8_t *)(uintptr_t)gc_back[i].addr, *sh = gc_back[i].shadow;
            const uint8_t *src = gc_back[i].src;
            ga_invalidate(src, gc_back[i].len);
            for (uint64_t b = 0; b < gc_back[i].len; b += 256) {
                uint64_t n = gc_back[i].len - b < 256 ? gc_back[i].len - b : 256;
                // (a block the CPU's newer data was uploaded into after this submission: the shadow is that data
                // already while the slot may not have it yet - comparing them took the slot's older bytes for the
                // GPU's and wrote them over the CPU's: the game's allocator lists looped, the game hung)
                if (gc_back[i].bseq[b / 256] > gc_back[i].seq) continue;
                if (!memcmp(src + b, sh + b, n) || memcmp(g + b, sh + b, n)) continue;  // (GPU unchanged / CPU wrote)
                memcpy(g + b, src + b, n);
                memcpy(sh + b, src + b, n);
            }
        } else gc_back[k++] = gc_back[i];
    }
    gc_nback = k;
    pthread_mutex_unlock(&gc_lock);
    if (ct0) atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
}


// ---- the arena: shader global memory that stays on the GPU (LARECOMP_VK_NO_GRES=1: off)
// The copies above are taken when a draw is translated, but a compute shader's output only reaches guest memory once
// its submission is done. The game's lighting is such a case: each frame a compute dispatch writes the light list
// (~34 KB) and then over a hundred draws' fragment shaders read it - from copies made before the dispatch had run:
// no lighting on Qualcomm's driver (Turnip reads the heap itself). So every draw and dispatch reaches global memory
// through one buffer, the arena: a range a shader stores to gets a slot there for good (resident), and everything
// after it that touches that range - the dispatch itself next frame, the draws - uses the slot, in GPU order; the
// other ranges are copied per draw into the arena's ring, as before. The CPU's writes to a resident range (the game
// clearing a counter each frame) are found by comparing the range with what was last uploaded, 256 bytes at a time,
// and copied into the slot by the GPU at the start of the submission. What a shader stored also goes back to guest
// memory once its submission is done (the game reads some of it as uniform buffers, vertices, textures), and to the
// range's last-uploaded copy, so that isn't taken for the CPU's write.
typedef struct { uint64_t lo, hi; bool store, learned; } GcRange;  // heap offsets, 256-aligned; learned: gres_learn
#define GA_SIZE (128ull << 20)  // (the minimum maxStorageBufferRange)
#define GA_RES (48ull << 20)    // [0, GA_RES): resident slots; the rest: the ring
#define GA_SEG (8ull << 20)
#define GA_NRES 512
typedef struct {
    uint64_t lo, hi, off, checked;
    uint8_t *shadow;
    bool live;
    uint64_t *bseq;  // (per 256 B)
    bool learned, stored;  // (made by gres_learn; a shader has stored into it: never let go)
    bool spare;            // (a learned window out of gl_learned: let go when the space runs out - ga_res_alloc)
    uint64_t dead_seq;     // (let go: its space reusable once that submission is done - ga_free)
    uint32_t pt_gen;       // page write-tracking generation to skip full memcmp scans when CPU pages are clean
} GaRes;
static GaRes ga_res[GA_NRES];
static int ga_nres;
static VkBuffer ga_buf;
static VmaAllocation ga_mem;
#ifdef __ANDROID__
static AHardwareBuffer *ga_ahb;
static VkDeviceMemory ga_ahb_mem;
#endif
static uint8_t *ga_ptr;
static uint64_t ga_res_top, ga_head = GA_RES, ga_seg_seq[GA_SIZE / GA_SEG], ga_seg_gen[GA_SIZE / GA_SEG];
int vk_pages_changed(uint64_t addr, uint64_t size, uint32_t since, uint32_t *now);
static int gres_state = -1;
static uint64_t stat_gres_res, stat_gres_sync;  // (resident ranges used, CPU-changed bytes uploaded)

// The arena's memory not coherent (Mali: its cached type 0xb; no type is both cached and coherent): what the CPU
// writes there is flushed before the next submission (ga_wrote, ga_flush_dirty), what the GPU stored is invalidated
// before the CPU reads it (ga_invalidate). Without them the GPU read copies still in the CPU's cache and the CPU took
// stale lines for the GPU's results - null pointers, doubled text (#71); 0.2.3 used the coherent type instead, which
// on Mali is uncached: the CPU's reads and writes there crawled, 2-9 fps in the world (#88, #89, #93).
#define GA_NDIRTY 64
static bool ga_noncoherent;
static struct { uint64_t lo, hi; } ga_dirty[GA_NDIRTY];
static int ga_ndirty;

static void ga_flush_dirty(void) {
    if (!ga_ndirty) return;
    VmaAllocation a[GA_NDIRTY];
    VkDeviceSize o[GA_NDIRTY], sz[GA_NDIRTY];
    for (int i = 0; i < ga_ndirty; i++) a[i] = ga_mem, o[i] = ga_dirty[i].lo, sz[i] = ga_dirty[i].hi - ga_dirty[i].lo;
    vmaFlushAllocations(g_vk.vma, (uint32_t)ga_ndirty, a, o, sz);
    ga_ndirty = 0;
}

// The CPU wrote [off, off + len) of the arena (render thread): flushed with the next submission. The ring's copies
// follow each other, so they mostly extend the last range.
static void ga_wrote(uint64_t off, uint64_t len) {
    if (!ga_noncoherent || !len) return;
    if (ga_ndirty && ga_dirty[ga_ndirty - 1].hi == off) { ga_dirty[ga_ndirty - 1].hi = off + len; return; }
    if (ga_ndirty == GA_NDIRTY) ga_flush_dirty();
    ga_dirty[ga_ndirty].lo = off, ga_dirty[ga_ndirty].hi = off + len;
    ga_ndirty++;
}

// The GPU's stores in the arena at p, once their submission is done, before the CPU reads them
static void ga_invalidate(const void *p, uint64_t len) {
    if (ga_noncoherent) vmaInvalidateAllocation(g_vk.vma, ga_mem, (VkDeviceSize)((const uint8_t *)p - ga_ptr), len);
}
static uint64_t stat_gres_fail[5];  // (fell back to the plain copies: 0 no entry/space, 1 table full, 2 ring, 3 too big;
                                     // 4 not a fall-back: a learned range left out for lack of table slots)

static bool gres_init(void) {
    if (gres_state >= 0) return gres_state;
    gres_state = 0;
    if (getenv("LARECOMP_VK_NO_GRES")) return false;
    if (g_vk.props.limits.maxStorageBufferRange < GA_SIZE) return false;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = GA_SIZE,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
    // (cached: the CPU reads the GPU's stores back. Adreno's Turnip has a cached coherent type; Mali's cached one
    // isn't coherent - flushed and invalidated by hand, ga_noncoherent)
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                  .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  .flags = (getenv("LARECOMP_GA_UNCACHED") ? VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                                                                           : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};  // (LARECOMP_GA_UNCACHED=1, a test)
#ifdef __ANDROID__
    // ARM Mali (vendor 0x13B5) exposes type 0x7 (uncached coherent) and type 0xb (cached non-coherent);
    // prefer HOST_CACHED so CPU reads (ga_load_copy memcmp, write-back) do not crawl on uncached memory.
    // ga_noncoherent automatically enables ga_flush_dirty() / ga_invalidate().
    if (!getenv("LARECOMP_GA_UNCACHED") && g_vk.props.vendorID == 0x13B5) {
        ai.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    }
#endif
    if (getenv("LARECOMP_GA_NONCOHERENT")) {  // (a test: Mali's case on an Adreno - a cached type that isn't coherent)
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                ai.memoryTypeBits |= 1u << i;
    }
    VmaAllocationInfo inf = {0};
    bool vma_ok = vmaCreateBuffer(g_vk.vma, &bi, &ai, &ga_buf, &ga_mem, &inf) == VK_SUCCESS && inf.pMappedData != NULL;
#ifdef __ANDROID__
    if (!vma_ok && g_vk.mem_ahb) {
        AHardwareBuffer_Desc ahb_desc = {
            .width = (uint32_t)GA_SIZE,
            .height = 1,
            .layers = 1,
            .format = AHARDWAREBUFFER_FORMAT_BLOB,
            .usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                     AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER,
        };
        AHardwareBuffer *ahb = NULL;
        PFN_vkGetAndroidHardwareBufferPropertiesANDROID fn_ahb_props =
            (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)vkGetDeviceProcAddr(g_vk.dev, "vkGetAndroidHardwareBufferPropertiesANDROID");
        if (fn_ahb_props && AHardwareBuffer_allocate(&ahb_desc, &ahb) == 0 && ahb) {
            VkExternalMemoryBufferCreateInfo ebi = {
                .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
            };
            VkBufferCreateInfo abi = bi;
            abi.pNext = &ebi;
            VkBuffer abuf = VK_NULL_HANDLE;
            if (vkCreateBuffer(g_vk.dev, &abi, NULL, &abuf) == VK_SUCCESS) {
                VkAndroidHardwareBufferPropertiesANDROID ahbp = {
                    .sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
                };
                if (fn_ahb_props(g_vk.dev, ahb, &ahbp) == VK_SUCCESS && ahbp.memoryTypeBits) {
                    uint32_t mti = (uint32_t)__builtin_ctz(ahbp.memoryTypeBits);
                    VkImportAndroidHardwareBufferInfoANDROID imp = {
                        .sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
                        .buffer = abuf ? NULL : NULL,
                    };
                    imp.buffer = ahb;
                    VkMemoryDedicatedAllocateInfo dai = {
                        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                        .pNext = &imp,
                        .buffer = abuf,
                    };
                    VkMemoryAllocateInfo mai = {
                        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        .pNext = &dai,
                        .allocationSize = ahbp.allocationSize,
                        .memoryTypeIndex = mti,
                    };
                    VkDeviceMemory amem = VK_NULL_HANDLE;
                    void *aptr = NULL;
                    if (vkAllocateMemory(g_vk.dev, &mai, NULL, &amem) == VK_SUCCESS &&
                        vkBindBufferMemory(g_vk.dev, abuf, amem, 0) == VK_SUCCESS &&
                        AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                             -1, NULL, &aptr) == 0 && aptr) {
                        ga_buf = abuf;
                        ga_ahb = ahb;
                        ga_ahb_mem = amem;
                        ga_ptr = (uint8_t *)aptr;
                        gres_state = 1;
                        ga_noncoherent = false;
                        LOG("[vk] global memory arena: %llu MB backed by zero-copy AHardwareBuffer (type %u)\n",
                            (unsigned long long)(GA_SIZE >> 20), mti);
                        return true;
                    }
                    if (amem) vkFreeMemory(g_vk.dev, amem, NULL);
                }
                vkDestroyBuffer(g_vk.dev, abuf, NULL);
            }
            AHardwareBuffer_release(ahb);
        }
    }
#endif
    if (!vma_ok) {
        LOG("[vk] global memory arena: not available\n");
        return false;
    }
    ga_ptr = inf.pMappedData;
    gres_state = 1;
    VkMemoryPropertyFlags mf;
    vmaGetMemoryTypeProperties(g_vk.vma, inf.memoryType, &mf);
    ga_noncoherent = !(mf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    LOG("[vk] global memory arena: %llu MB (what shaders store stays on the GPU), memory type %u (flags 0x%x%s)\n",
        (unsigned long long)(GA_SIZE >> 20), inf.memoryType, (unsigned)mf, ga_noncoherent ? ": flushed and invalidated" : "");
    return true;
}

// A copy's place in the arena's ring (~0: none - too big, or the ring went round within one submission)
static uint64_t ga_ring(uint64_t size) {
    size = (size + 255) & ~255ull;
    if (size > GA_SEG) return ~0ull;
    if (ga_head / GA_SEG != (ga_head + size - 1) / GA_SEG || ga_head + size > GA_SIZE - 4096) {  // (the last 4 KB: GMISS)
        ga_head = (ga_head / GA_SEG + 1) * GA_SEG;
        if (ga_head >= GA_SIZE) ga_head = GA_RES;
        uint64_t seg = ga_head / GA_SEG;
        ga_seg_gen[seg]++;
        uint64_t q = ga_seg_seq[seg];
        if (q >= vk_pending_seq()) return ~0ull;
        if (q) {
            wait_why = "ga ring";
            vk_wait_seq(q);  // (the segment's last readers done)
        }
    }
    uint64_t off = ga_head;
    ga_head += size;
    ga_seg_seq[off / GA_SEG] = vk_pending_seq();
    return off;
}

// The CPU's writes to a resident range since its last upload, into its slot (by the GPU, first thing in the
// submission: once per frame - its first submission using the range - before any of its uses; once per submission
// compared the learned ranges, hundreds of KB, ~6 times a frame with the chunked submissions: memcmp was ~8% of
// the render thread)
static void gres_sync(GaRes *e) {
    uint64_t pend = vk_pending_seq(), frame = renderer_present_count() + 1;
    if (e->checked == frame) return;
    e->checked = frame;
    const uint8_t *g = (const uint8_t *)(uintptr_t)(HEAP_BASE + e->lo);
    uint64_t len = e->hi - e->lo;
    uint32_t now_pt = 0;
    int chg = vk_pages_changed(HEAP_BASE + e->lo, len, e->pt_gen, &now_pt);
    if (now_pt) e->pt_gen = now_pt;
    if (chg == 0) return;
    VkCommandBuffer barrier_cb = VK_NULL_HANDLE;
    for (uint64_t b = 0; b < len;) {
        if (!memcmp(g + b, e->shadow + b, 256)) { b += 256; continue; }
        uint64_t s0 = b;
        while (b < len && memcmp(g + b, e->shadow + b, 256)) b += 256;
        uint64_t n = b - s0;
        VkSpan sp = vk_transient(n, 256);
        memcpy(sp.ptr, g + s0, n);
        memcpy(e->shadow + s0, g + s0, n);
        for (uint64_t k = s0 / 256; k < (s0 + n + 255) / 256; k++) e->bseq[k] = pend;
        VkCommandBuffer up = vk_upload_cmd();
        if (up != barrier_cb) { vk_full_barrier(up); barrier_cb = up; }  // once per upload command buffer
        VkBufferCopy cp = {sp.off, e->off + s0, n};
        vkCmdCopyBuffer(up, sp.buf, ga_buf, 1, &cp);
        stat_gres_sync += n;
    }
}

// The resident part's space let go (merged slots, spare learned windows - gres_learn) and taken again: a slot only
// ever took new space, and a long session filled the 48 MB - every learned window stayed resident (114 in 6 minutes
// in Hateno, #89): new ranges no longer fit, the draws fell back to plain copies and the shaders' misses went
// unlearned, the frame rate falling until the game restarted. A dead slot's space and index come back once its
// submission is done and no write-back still points into it (gc_back).
static bool ga_backs_into(uint64_t off, uint64_t len) {  // (a write-back still to come reads arena [off, off + len))
    bool any = false;
    pthread_mutex_lock(&gc_lock);
    for (int i = 0; i < gc_nback && !any; i++) {
        uint64_t s = (uint64_t)(gc_back[i].src - ga_ptr);
        any = s < off + len && off < s + gc_back[i].len;
    }
    pthread_mutex_unlock(&gc_lock);
    return any;
}
static void gres_reclaim(void) {
    uint64_t done = vk_completed_seq();
    for (int i = 0; i < ga_nres; i++) {
        GaRes *e = &ga_res[i];
        if (e->live || !e->shadow || e->dead_seq > done || ga_backs_into(e->off, e->hi - e->lo)) continue;
        free(e->shadow), free(e->bseq);
        e->shadow = NULL, e->bseq = NULL;  // (its index free: gres_get)
    }
    while (ga_nres && !ga_res[ga_nres - 1].live && !ga_res[ga_nres - 1].shadow) ga_nres--;
}

// Space for len bytes in the resident part: the top if it fits there, else the lowest gap between the slots in use
// (live, or dead but not reclaimed yet) - ~0 when none
static uint64_t ga_res_alloc(uint64_t len) {
    static uint64_t cap;  // (LARECOMP_GA_RES_MB=<n>, a test: a smaller resident part, to see it reused)
    if (!cap) { const char *e = getenv("LARECOMP_GA_RES_MB"); cap = e && atoi(e) > 0 && ((uint64_t)atoi(e) << 20) < GA_RES ? (uint64_t)atoi(e) << 20 : GA_RES; }
    len = (len + 255) & ~255ull;
    if (ga_res_top + len <= cap) { uint64_t off = ga_res_top; ga_res_top += len; return off; }
    for (int i = 0; i < ga_nres; i++)  // (out of room: the spare learned windows let go - a miss there learns it again)
        if (ga_res[i].live && ga_res[i].spare) ga_res[i].live = false, ga_res[i].dead_seq = vk_pending_seq();
    gres_reclaim();
    uint64_t at = 0;
    for (;;) {  // (first fit: the slots in use sorted by place, a gap before each)
        uint64_t next = ~0ull, end = 0;
        for (int i = 0; i < ga_nres; i++) {
            GaRes *e = &ga_res[i];
            if (!e->live && !e->shadow) continue;
            uint64_t eo = e->off, ee = e->off + ((e->hi - e->lo + 255) & ~255ull);
            if (ee > at && eo < next) next = eo, end = ee;
        }
        if (next == ~0ull) {  // (nothing in use from here on: up to the resident part's end)
            if (at + len > cap) return ~0ull;
            if (at + len > ga_res_top) ga_res_top = at + len;
            return at;
        }
        if (next >= at + len) return at;
        at = end;
    }
}

#ifdef __ANDROID__
static void gm_note_gpu_write(uint64_t lo, uint64_t hi);
#endif
// The live resident entry covering heap [lo, hi); create: else a new one for it (and any it overlaps)
static GaRes *gres_get(uint64_t lo, uint64_t hi, bool create) {
    for (int i = 0; i < ga_nres; i++)
        if (ga_res[i].live && ga_res[i].lo <= lo && hi <= ga_res[i].hi) return &ga_res[i];
    if (!create) return NULL;
    uint64_t ulo = lo, uhi = hi;
    int over[GA_NRES], no = 0;
    for (bool grew = true; grew;) {  // (the union of the range and the entries it overlaps)
        grew = false;
        no = 0;
        for (int i = 0; i < ga_nres; i++) {
            GaRes *e = &ga_res[i];
            if (!e->live || e->hi <= ulo || e->lo >= uhi) continue;
            over[no++] = i;
            if (e->lo < ulo) { ulo = e->lo; grew = true; }
            if (e->hi > uhi) { uhi = e->hi; grew = true; }
        }
    }
    if (no && in_pass) vk_end_pass();  // (merging copies slot to slot: outside any render pass)
    uint64_t len = uhi - ulo;
    int slot = -1;
    for (int pass = 0; pass < 2 && slot < 0; pass++) {
        if (pass) gres_reclaim();
        for (int i = 0; i < ga_nres; i++) if (!ga_res[i].live && !ga_res[i].shadow) { slot = i; break; }
        if (slot < 0 && ga_nres < GA_NRES) slot = ga_nres++;
    }
    uint64_t at = slot < 0 ? ~0ull : ga_res_alloc(len);
    if (at == ~0ull) {
        static int told;
        if (!told++) LOG("[vk] global memory arena: its resident part is full (%d slots, %.1f of %llu MB in use)\n", ga_nres,
                         ga_res_top / 1048576.0, (unsigned long long)(GA_RES >> 20));
        if (slot >= 0 && slot == ga_nres - 1 && !ga_res[slot].shadow) ga_nres--;  // (the index taken back)
        return NULL;
    }
#ifdef __ANDROID__
    gm_note_gpu_write(ulo, uhi);
#endif
    GaRes *n = &ga_res[slot];
    uint8_t *shadow = malloc(len);
    uint64_t *bseq = calloc((len + 255) / 256, sizeof *bseq);
    if (!shadow || !bseq) { free(shadow); free(bseq); if (slot == ga_nres - 1) ga_nres--; return NULL; }
    const uint8_t *g = (const uint8_t *)(uintptr_t)(HEAP_BASE + ulo);
    uint32_t init_pt = 0;
    (void)vk_pages_changed(HEAP_BASE + ulo, len, 0, &init_pt);
    *n = (GaRes){ulo, uhi, at, renderer_present_count() + 1, shadow, true, bseq, false, false, false, 0, init_pt};  // (synced: this frame)
    memcpy(shadow, g, len);
    memcpy(ga_ptr + n->off, g, len);  // (a new slot: nothing on the GPU uses it yet)
    ga_wrote(n->off, len);
    if (no) {  // the overlapped slots may hold the GPU's results: into the new one, in GPU order
        VkCommandBuffer cb = vk_cmd();
        vk_full_barrier(cb);
        for (int k = 0; k < no; k++) {
            GaRes *e = &ga_res[over[k]];
            gres_sync(e);
            VkBufferCopy cp = {e->off, n->off + (e->lo - ulo), e->hi - e->lo};
            vkCmdCopyBuffer(cb, ga_buf, ga_buf, 1, &cp);
            n->stored |= e->stored;
            e->live = false, e->dead_seq = vk_pending_seq();  // (its space and index back once that's done: gres_reclaim)
        }
        vk_full_barrier(cb);
    }
    return n;
}

// This draw's / dispatch's ranges through the arena: false - not possible here, the plain copies instead
// Learned ranges: shaders also reach global memory through pointers, outside the storage buffers bound to them -
// the lighting's draws read the light count, next to a light list a compute dispatch writes, without having the list
// bound (~950k reads a frame, all zero: a dark scene). The shaders record such misses (gmiss, at the arena's end); a
// miss inside a resident range makes that range part of every table from then on, pointing at its slot.
#define GL_MAX 16
static GcRange gl_learned[GL_MAX];
static int gl_n;

static void gres_learn(uint32_t off) {
    for (int i = 0; i < gl_n; i++) if (gl_learned[i].lo <= off && off < gl_learned[i].hi) return;
    GaRes *in = NULL;
    for (int i = 0; i < ga_nres && !in; i++)
        if (ga_res[i].live && ga_res[i].lo <= off && off < ga_res[i].hi) in = &ga_res[i];
    if (in) in->spare = false;
    if (!in) {  // (data the CPU writes, reached by pointer - the lights' parameters, objects' data: resident too, a
                // window around it between the ranges already resident - 64 KB before, 256 KB after: the objects'
                // data grows upward as the game allocates (walking around: a miss, and wrong shadows, for every
                // 16 KB until learned); gres_sync keeps it current)
        uint64_t base = off & ~0xFFFFull;
        uint64_t lo = base > 0x10000 ? base - 0x10000 : 0, hi = base + 0x40000;
        if (hi > HEAP_MAX) hi = HEAP_MAX;
        for (int i = 0; i < ga_nres; i++) {
            GaRes *e = &ga_res[i];
            if (!e->live) continue;
            if (e->hi <= off && e->hi > lo) lo = e->hi;
            if (e->lo > off && e->lo < hi) hi = e->lo;
        }
        if (hi <= lo || !(in = gres_get(lo, hi, true))) return;
        in->learned = true;
    }
    if (gl_n == GL_MAX) {  // (the oldest out - its window a spare, if only learning made it: ga_res_alloc)
        for (int i = 0; i < ga_nres; i++) {
            GaRes *e = &ga_res[i];
            if (e->live && e->learned && !e->stored && e->lo == gl_learned[0].lo && e->hi == gl_learned[0].hi) e->spare = true;
        }
        memmove(gl_learned, gl_learned + 1, sizeof gl_learned[0] * --gl_n);
    }
    gl_learned[gl_n++] = (GcRange){in->lo, in->hi};
    sbuf_gen++;
    LOG("[vk] global memory: shaders reach heap %x outside their tables - %llx+%llx goes in every table\n", off,
        (unsigned long long)in->lo, (unsigned long long)(in->hi - in->lo));
}

#ifdef __ANDROID__
// mhrise-arch v2: Persistent Page-Tracked GPU Mirrors for large read-only global memory ranges (>= 64 KB).
// Backed by a bounded 16 MB mirror budget inside ga_buf; refreshed page-by-page (4 KB dirty pages) via
// plat_written_pages() / vc_page_gen with zero full-buffer memcmp() and zero arena ring thrashing.
#define GM_MAX 128
#define GM_MIN_SIZE 65536ull
#define GM_MAX_SIZE (4ull << 20)
#define GM_BUDGET (16ull << 20)
typedef struct {
    uint64_t lo, hi, off, synced_seq, used_seq;
    uint32_t pt_gen;
    bool live;
} GmMirror;
static GmMirror gm_tab[GM_MAX];
static uint64_t gm_bytes;
static uint64_t stat_gm_hits, stat_gm_dirty_pages, stat_gm_evicts;
static int vk_sync_dirty_pages_to_arena(uint64_t lo, uint64_t hi, uint32_t since, uint64_t ga_off, uint32_t *now_pt);

static void gm_note_gpu_write(uint64_t lo, uint64_t hi) {
    for (int i = 0; i < GM_MAX; i++) {
        if (!gm_tab[i].live) continue;
        if (gm_tab[i].hi > lo && gm_tab[i].lo < hi) {
            gm_tab[i].live = false;
            stat_gm_evicts++;
        }
    }
}

static void gm_reset(void) {
    memset(gm_tab, 0, sizeof gm_tab);
    gm_bytes = 0;
}

static uint64_t gm_lookup_or_create(uint64_t at, uint64_t size) {
    if (!g_settings.gpu_mirrors || size < GM_MIN_SIZE || size > GM_MAX_SIZE || !ga_ptr) return ~0ull;
    uint64_t lo = at & ~4095ull;
    uint64_t hi = (at + size + 4095ull) & ~4095ull;
    if (hi > HEAP_MAX || hi <= lo) return ~0ull;
    uint64_t len = hi - lo;
    uint64_t seq = vk_pending_seq();
    int free_slot = -1;
    int reusable_slot = -1;
    for (int i = 0; i < GM_MAX; i++) {
        GmMirror *m = &gm_tab[i];
        if (m->live && m->lo <= at && at + size <= m->hi) {
            m->used_seq = seq;
            if (m->synced_seq != seq) {
                uint32_t now_pt = 0;
                uint64_t ct0 = plat_now_ns();
                int dirty = vk_sync_dirty_pages_to_arena(m->lo, m->hi, m->pt_gen, m->off, &now_pt);
                if (dirty > 0) {
                    stat_gm_dirty_pages += (uint64_t)dirty;
                    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
                }
                if (now_pt) m->pt_gen = now_pt;
                m->synced_seq = seq;
            }
            stat_gm_hits++;
            return m->off + (at - m->lo);
        }
        if (!m->live && !m->hi && free_slot < 0) free_slot = i;
        if (!m->live && m->hi > m->lo && (m->hi - m->lo) >= len && m->used_seq < seq && reusable_slot < 0)
            reusable_slot = i;
    }
    int slot = reusable_slot >= 0 ? reusable_slot : free_slot;
    uint64_t off = ~0ull;
    if (reusable_slot >= 0) {
        off = gm_tab[reusable_slot].off;
    } else if (slot >= 0 && gm_bytes + len <= GM_BUDGET) {
        off = ga_res_alloc(len);
        if (off != ~0ull) gm_bytes += len;
    }
    if (off == ~0ull || slot < 0) return ~0ull;
    uint64_t ct0 = plat_now_ns();
    memcpy(ga_ptr + off, (const void *)(uintptr_t)(HEAP_BASE + lo), len);
    ga_wrote(off, len);
    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
    uint32_t init_pt = 0;
    (void)vk_pages_changed(HEAP_BASE + lo, len, 0, &init_pt);
    gm_tab[slot] = (GmMirror){.lo = lo, .hi = hi, .off = off, .synced_seq = seq, .used_seq = seq, .pt_gen = init_pt, .live = true};
    return off + (at - lo);
}
#endif

// Load-only arena copies are immutable until their submission retires. Coalesce across batched lists and submissions
// using persistent GPU mirrors + page write-tracking and guest-RAM hashing so unchanged ranges are not re-copied.
static uint64_t ga_load_copy(uint64_t at, uint64_t size) {
#ifdef __ANDROID__
    if (g_settings.gpu_mirrors && size >= GM_MIN_SIZE && size <= GM_MAX_SIZE) {
        uint64_t moff = gm_lookup_or_create(at, size);
        if (moff != ~0ull) return moff;
    }
#endif
    static struct { uint64_t at, size, off, seg_gen, gen, hash; uint32_t pt_gen; bool valid; } cache[256];
    static int reuse = -1;
    if (reuse < 0) { const char *e = getenv("LARECOMP_GCOPY_REUSE"); reuse = !e || atoi(e) != 0; }
    uint64_t seq = vk_pending_seq();
    unsigned slot = (unsigned)((at >> 8) ^ (size >> 8) ^ (at >> 16)) & 255;
    const uint8_t *src = (const uint8_t *)(uintptr_t)(HEAP_BASE + at);
    if (reuse && cache[slot].valid && cache[slot].at == at && cache[slot].size == size) {
        uint64_t seg = cache[slot].off / GA_SEG;
        uint64_t cur_seg = ga_head / GA_SEG;
        uint64_t next_seg = cur_seg + 1 >= GA_SIZE / GA_SEG ? GA_RES / GA_SEG : cur_seg + 1;
        if (cache[slot].seg_gen == ga_seg_gen[seg] && seg != next_seg) {
            if (cache[slot].gen == gcopy_gen && ga_seg_seq[seg] == seq) {
                return cache[slot].off;
            }
            uint32_t now_pt = 0;
            int chg = vk_pages_changed(HEAP_BASE + at, size, cache[slot].pt_gen, &now_pt);
            bool same = (chg == 0);
            if (!same && size <= 65536) {
                uint64_t cur_h = hmix(1469598103934665603ull, src, (size_t)size);
                same = (cur_h == cache[slot].hash);
            } else if (!same) {
                same = !memcmp(ga_ptr + cache[slot].off, src, size);
            }
            if (same) {
                if (now_pt) cache[slot].pt_gen = now_pt;
                cache[slot].gen = gcopy_gen;
                if (ga_seg_seq[seg] < seq) ga_seg_seq[seg] = seq;
                return cache[slot].off;
            }
        }
    }
    uint64_t ct0 = plat_now_ns();
    uint64_t off = ga_ring(size);
    if (off == ~0ull) return off;
    memcpy(ga_ptr + off, src, size);
    ga_wrote(off, size);
    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
    uint64_t seg = off / GA_SEG;
    uint32_t now_pt = 0;
    (void)vk_pages_changed(HEAP_BASE + at, size, 0, &now_pt);
    cache[slot].at = at; cache[slot].size = size; cache[slot].off = off;
    cache[slot].seg_gen = ga_seg_gen[seg]; cache[slot].gen = gcopy_gen;
    cache[slot].hash = size <= 65536 ? hmix(1469598103934665603ull, src, (size_t)size) : 0;
    cache[slot].pt_gen = now_pt; cache[slot].valid = true;
    return off;
}

// The table entries a load range takes (gres_prepare: its resident parts and the gaps between them, one each)
static int gres_need(uint64_t lo, uint64_t hi) {
    int n = 0;
    for (uint64_t at = lo; at < hi; n++) {
        GaRes *in = NULL;
        uint64_t next = hi;
        for (int k = 0; k < ga_nres; k++) {
            GaRes *e = &ga_res[k];
            if (!e->live) continue;
            if (e->lo <= at && at < e->hi) { in = e; break; }
            if (e->lo > at && e->lo < next) next = e->lo;
        }
        at = in ? (hi < in->hi ? hi : in->hi) : next;
    }
    return n;
}

static bool gres_prepare(const GcRange *r, int m, bool store) {
    if (!gres_init()) return false;
    {   // LARECOMP_GMISS: the arena's state every ~5 s
        static uint64_t last;
        if (renderer_present_count() - last >= 100) {
            last = renderer_present_count();
            int live = 0;
            for (int i = 0; i < ga_nres; i++) live += ga_res[i].live;
            LOG("[gres] frame %llu: %d resident ranges (%d entries), %.1f of %llu MB, %d learned, %.1f KB synced; plain copies "
                "instead: %llu no entry/space, %llu table full, %llu ring, %llu too big; %llu learned ranges left out\n",
                (unsigned long long)last, live, ga_nres, ga_res_top / 1048576.0, (unsigned long long)(GA_RES >> 20), gl_n,
                stat_gres_sync / 1024.0, (unsigned long long)stat_gres_fail[0], (unsigned long long)stat_gres_fail[1],
                (unsigned long long)stat_gres_fail[2], (unsigned long long)stat_gres_fail[3], (unsigned long long)stat_gres_fail[4]);
            stat_gres_sync = 0;
            memset(stat_gres_fail, 0, sizeof stat_gres_fail);
        }
    }
    if (maxwell_gmem_miss_log) {  // the accesses outside the tables lately: learned (and logged with LARECOMP_GMISS)
        static uint64_t calls, last_frame;
        if (++calls % 256 == 0 && renderer_present_count() - last_frame >= 30) {
            last_frame = renderer_present_count();
            static int logit = 1;
            uint32_t *w = (uint32_t *)(ga_ptr + (uint64_t)GMISS_WORD * 4);
            ga_invalidate(w, 4096);
            uint32_t cnt = __atomic_load_n(&w[0], __ATOMIC_RELAXED);
            if (cnt) {
                char b[1024];
                int o = 0, ns = 0;
                uint32_t seen[64];
                for (uint32_t i = 0; i < cnt && i < 64; i++) {
                    uint32_t a = w[1 + i] & ~255u;
                    bool dup = false;
                    for (int k = 0; k < ns; k++) dup |= seen[k] == a;
                    if (dup) continue;
                    seen[ns++] = a;
                    if (o < 980) o += snprintf(b + o, sizeof b - o, " %x", w[1 + i]);
                    gres_learn(w[1 + i]);
                }
                if (logit) LOG("[gmiss] frame %llu: %u accesses outside the tables, at:%s\n", (unsigned long long)last_frame, cnt, b);
                w[0] = 0;
                ga_wrote((uint64_t)GMISS_WORD * 4, 4);
            }
        }
    }
    // Learned ranges take only the slots the draw's own ranges leave: a table they filled failed the whole draw over
    // to the plain copies - every range copied by the CPU, megabytes a draw. After loads (a teleport, out of a shrine)
    // the learned ranges fill up: 15 GB of copies every 2 s and 6 fps on a Mali-G925 until the game restarted (#89),
    // the same on a Mali-G720 before its crashes (#131). A learned range left out reads zero there, as before learning.
    int need[6 * 16 + GL_MAX], after[6 * 16 + GL_MAX + 1];  // (entries each range takes; the bound ones' from i on)
    after[m] = 0;
    for (int i = m - 1; i >= 0; i--) {
        need[i] = r[i].store ? 1 : gres_need(r[i].lo, r[i].hi);
        after[i] = after[i + 1] + (r[i].learned ? 0 : need[i]);
    }
    uint32_t tab[(GMAP_MAX + 1) * 4];
    memset(tab, 0, sizeof tab);
    int n = 0;
#define GRES_ADD(at, len, off)                                                                                        \
    do {                                                                                                               \
        if (n == GMAP_MAX) { stat_gres_fail[1]++; return false; }                                                      \
        tab[n * 4 + 0] = (uint32_t)(at);                                                                               \
        tab[n * 4 + 1] = (uint32_t)(len);                                                                              \
        tab[n * 4 + 2] = (uint32_t)((off) >> 2);                                                                       \
        n++;                                                                                                           \
    } while (0)
    for (int i = 0; i < m; i++) {
        uint64_t lo = r[i].lo, hi = r[i].hi;
        if (r[i].learned && n + need[i] + after[i + 1] > GMAP_MAX && AB("glskip") != 0) { stat_gres_fail[4]++; continue; }
        if (r[i].store) {  // a storing shader's bound ranges: resident from now on
            GaRes *e = gres_get(lo, hi, true);
            if (!e) { stat_gres_fail[0]++; return false; }
            e->stored = true;
            gres_sync(e);
            GRES_ADD(lo, hi - lo, e->off + (lo - e->lo));
            stat_gres_res++;
            // and back into guest memory once done, as on Turnip (where the GPU writes the heap itself): the game
            // also reads what its compute shaders wrote as uniform buffers, vertices and textures, which come from
            // guest memory (gcopy_retire, at the game's waits)
            pthread_mutex_lock(&gc_lock);
            if (gc_nback < 256)
                gc_back[gc_nback++] = (GcBack){ga_ptr + e->off + (lo - e->lo), HEAP_BASE + lo, hi - lo, vk_pending_seq(),
                                               e->shadow + (lo - e->lo), e->bseq + (lo - e->lo) / 256};
            pthread_mutex_unlock(&gc_lock);
            continue;
        }
        for (uint64_t at = lo; at < hi;) {  // loads: resident parts from their slots, the rest copied
            GaRes *in = NULL;
            uint64_t next = hi;
            for (int k = 0; k < ga_nres; k++) {
                GaRes *e = &ga_res[k];
                if (!e->live) continue;
                if (e->lo <= at && at < e->hi) { in = e; break; }
                if (e->lo > at && e->lo < next) next = e->lo;
            }
            if (in) {
                uint64_t end = hi < in->hi ? hi : in->hi;
                if (end < hi && n == GMAP_MAX - 1) {  // (one table slot left: copy the whole tail rather than overflow)
                    uint64_t off = ga_load_copy(at, hi - at);
                    if (off == ~0ull) { stat_gres_fail[hi - at > GA_SEG ? 3 : 2]++; return false; }
                    GRES_ADD(at, hi - at, off);
                    break;
                }
                gres_sync(in);
                GRES_ADD(at, end - at, in->off + (at - in->lo));
                stat_gres_res++;
                at = end;
                continue;
            }
            if (next < hi && n == GMAP_MAX - 1) next = hi;
            uint64_t off = ga_load_copy(at, next - at);
            if (off == ~0ull) { stat_gres_fail[next - at > GA_SEG ? 3 : 2]++; return false; }
            GRES_ADD(at, next - at, off);
            at = next;
        }
    }
#undef GRES_ADD
    tab[GMAP_MAX * 4] = (uint32_t)n;
    memcpy(gmap_tab, tab, sizeof tab);
    gc_span = (VkSpan){.buf = ga_buf, .off = 0, .ptr = ga_ptr};
    gc_size = GA_SIZE;
    return true;
}

// The shaders' miss log (binding GMISS_BUFFER_INDEX): the arena's last 4 KB, else (no arena) a scratch buffer
static VkDescriptorBufferInfo gmiss_info(void) {
    if (gres_init()) return (VkDescriptorBufferInfo){ga_buf, (uint64_t)GMISS_WORD * 4, 4096};
    static const uint32_t zero[1024];
    VkSpan sp = vk_transient_copy(zero, sizeof zero, 256);
    return (VkDescriptorBufferInfo){sp.buf, sp.off, sizeof zero};
}

static void gres_reset(void) {
    pthread_mutex_lock(&gc_lock);
    gc_nback = 0;  // (their shadow / bseq pointers and guest addresses belong to the boot being torn down)
    pthread_mutex_unlock(&gc_lock);
    for (int i = 0; i < ga_nres; i++) { free(ga_res[i].shadow); free(ga_res[i].bseq); }
#ifdef __ANDROID__
    gm_reset();
#endif
    memset(ga_res, 0, sizeof ga_res);
    ga_nres = 0;
    ga_res_top = 0;
    ga_head = GA_RES;
    ga_ndirty = 0;
    gl_n = 0;
    memset(ga_seg_seq, 0, sizeof ga_seg_seq);
    memset(ga_seg_gen, 0, sizeof ga_seg_gen);
}

// The storage buffers of the stages in stage_mask (bit = st.sbuf index) into the ring; store: copied back later.
// The heap placed in GPU memory but larger than one storage buffer reaches (maxStorageBufferRange, 2 GB on Adreno;
// BOTW's heap is ~3 GB): a vertex or fragment shader's global loads past that read zero - BOTW's text, whose glyphs a
// vertex shader reads from a buffer ~2.7 GB into the heap, didn't show. Draws then work like gfast_prepare's window:
// the table (GMap) lists the storage buffers bound to the draw's stages (with gcopy_prepare's margin before each), all
// inside one window of the heap that starts at the first of them (GFast's descriptor: gmem_buf from that offset).
// Accesses outside the table go to the heap from its start, as before.
static void gwin_prepare(unsigned stage_mask) {
    memset(gmap_tab, 0, sizeof gmap_tab);
    gfast_n = 0;
    gc_size = 0;
    gmem_info();
    uint64_t reach = g_vk.props.limits.maxStorageBufferRange & ~3ull;
    gfast_win = (VkDescriptorBufferInfo){gmem_buf, 0, reach < gmem_size ? reach : gmem_size};
    if (!gmem_buf) return;
    GcRange r[6 * 16];
    int n = 0;
    for (int s = 0; s < 6; s++) {
        if (!(stage_mask & (1u << s))) continue;
        for (int i = 0; i < 16; i++) {  // heap offsets, 256-aligned, 4 KB of margin before (gcopy_prepare)
            uint64_t a = st.sbuf[s][i].addr, sz = st.sbuf[s][i].size;
            if (!a || !sz || a < HEAP_BASE || a - HEAP_BASE + sz > gmem_size) continue;
            uint64_t lo = (a - HEAP_BASE) & ~255ull, hi = (a - HEAP_BASE + sz + 255) & ~255ull;
            lo = lo > 4096 ? (lo - 4096) & ~255ull : 0;
            if (hi > gmem_size) hi = gmem_size;
            int k = n++;
            while (k > 0 && r[k - 1].lo > lo) { r[k] = r[k - 1]; k--; }
            r[k].lo = lo; r[k].hi = hi;
        }
    }
    int m = 0;
    for (int i = 0; i < n; i++) {  // merged
        if (m && r[i].lo <= r[m - 1].hi + 4096) { if (r[i].hi > r[m - 1].hi) r[m - 1].hi = r[i].hi; }
        else r[m++] = r[i];
    }
    if (!m) return;
    uint64_t al = g_vk.props.limits.minStorageBufferOffsetAlignment ? g_vk.props.limits.minStorageBufferOffsetAlignment : 256;
    uint64_t base = r[0].lo / al * al;
    if (reach > gmem_size - base) reach = gmem_size - base;
    int k = 0;
    for (int i = 0; i < m && k < GMAP_MAX; i++) {
        if (r[i].hi - base > reach) break;  // (out of the window's reach: the heap from its start, as before)
        gmap_tab[k * 4 + 0] = (uint32_t)r[i].lo;
        gmap_tab[k * 4 + 1] = (uint32_t)(r[i].hi - r[i].lo);
        gmap_tab[k * 4 + 2] = (uint32_t)((r[i].lo - base) >> 2);
        k++;
    }
    gmap_tab[GMAP_MAX * 4] = (uint32_t)k;
    gfast_win = (VkDescriptorBufferInfo){gmem_buf, base, reach};
}

// The heap placed (gwin_mode), a draw whose only global memory is its vertex shader's loads, a little of it: those
// ranges copied as the draw is recorded, as its constant buffers are, instead of read through the heap's window when
// the GPU runs. BOTW's text draws its glyphs from a buffer the game fills each frame: with the sync lag the CPU was
// already writing the next frame's into it, and the Game Over title showed only "ME" - other glyphs' places - until
// the game left the screen (2026-10-28). false: too much, or nothing bound (gwin_prepare then).
static bool gsnap_prepare(void) {
    memset(gmap_tab, 0, sizeof gmap_tab);
    gfast_n = 0;
    gc_size = 0;
    GcRange r[16];
    int n = 0;
    for (int i = 0; i < 16; i++) {
        uint64_t a = st.sbuf[0][i].addr, sz = st.sbuf[0][i].size;
        if (!a || !sz || a < HEAP_BASE || a - HEAP_BASE + sz > gmem_size) continue;
        uint64_t lo = (a - HEAP_BASE) & ~255ull, hi = (a - HEAP_BASE + sz + 255) & ~255ull;
        if (hi > gmem_size) hi = gmem_size;
        int k = n++;
        while (k > 0 && r[k - 1].lo > lo) { r[k] = r[k - 1]; k--; }
        r[k].lo = lo; r[k].hi = hi;
    }
    int m = 0;
    uint64_t total = 0;
    for (int i = 0; i < n; i++) {
        if (m && r[i].lo <= r[m - 1].hi) { if (r[i].hi > r[m - 1].hi) r[m - 1].hi = r[i].hi; }
        else r[m++] = r[i];
    }
    for (int i = 0; i < m; i++) total += r[i].hi - r[i].lo;
    if (!m || m > GMAP_MAX || total > (64u << 10)) return false;
    uint64_t ct0 = plat_now_ns();
    gc_span = vk_transient(total, 256);
    uint64_t off = 0;
    for (int i = 0; i < m; i++) {
        uint64_t len = r[i].hi - r[i].lo;
        memcpy((uint8_t *)gc_span.ptr + off, (const void *)(uintptr_t)(HEAP_BASE + r[i].lo), len);
        gmap_tab[i * 4 + 0] = (uint32_t)r[i].lo;
        gmap_tab[i * 4 + 1] = (uint32_t)len;
        gmap_tab[i * 4 + 2] = (uint32_t)(off >> 2);
        off += len;
    }
    gc_size = total;
    gmap_tab[GMAP_MAX * 4] = (uint32_t)m;
    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
    return true;
}

static struct {
    uint64_t seq, gcopy_gen, sbuf_gen, gc_size;
    unsigned stage_mask;
    int m;
    GcRange r[GMAP_MAX];
    uint32_t pt_gen[GMAP_MAX];
    uint32_t tab[(GMAP_MAX + 1) * 4];
    VkSpan span;
} s_gprep_cache;

static void gcopy_prepare(unsigned stage_mask, bool store) {
    if (!store && s_gprep_cache.seq == vk_pending_seq() && s_gprep_cache.sbuf_gen == sbuf_gen &&
        s_gprep_cache.stage_mask == stage_mask && s_gprep_cache.gc_size > 0) {
        bool clean = true;
        if (s_gprep_cache.gcopy_gen != gcopy_gen) {
            for (int i = 0; i < s_gprep_cache.m; i++) {
                uint32_t now_pt = 0;
                if (vk_pages_changed(HEAP_BASE + s_gprep_cache.r[i].lo,
                                     s_gprep_cache.r[i].hi - s_gprep_cache.r[i].lo,
                                     s_gprep_cache.pt_gen[i], &now_pt) != 0) {
                    clean = false;
                    break;
                }
            }
            if (clean) s_gprep_cache.gcopy_gen = gcopy_gen;
        }
        if (clean) {
            memcpy(gmap_tab, s_gprep_cache.tab, sizeof gmap_tab);
            gc_span = s_gprep_cache.span;
            gc_size = s_gprep_cache.gc_size;
            gfast_n = 0;
            return;
        }
    }
    memset(gmap_tab, 0, sizeof gmap_tab);
    gfast_n = 0;
    gc_size = 0;
    GcRange r[6 * 16];
    int n = 0;
    // a margin before each bound range (LARECOMP_GMARGIN bytes, 4 KB): the lighting's shaders read a header 0x100-0x200
    // bytes before the light list's bound address (the light count: ~950k reads a frame outside the tables - zero
    // lights, a dark scene - LARECOMP_GMISS); on Turnip the heap itself is there
    static long margin = -1;
    if (margin < 0) { const char *e = getenv("LARECOMP_GMARGIN"); margin = e ? atol(e) : 4096; }
    for (int s = 0; s < 6; s++) {
        if (!(stage_mask & (1u << s))) continue;
        for (int i = 0; i < 16; i++) {  // heap offsets, 256-aligned
            uint64_t a = st.sbuf[s][i].addr, sz = st.sbuf[s][i].size;
            if (!a || !sz || a < HEAP_BASE || a - HEAP_BASE + sz > HEAP_MAX) continue;
            uint64_t lo = (a - HEAP_BASE) & ~255ull, hi = (a - HEAP_BASE + sz + 255) & ~255ull;
            lo = lo > (uint64_t)margin ? (lo - (uint64_t)margin) & ~255ull : 0;
            int k = n++;
            while (k > 0 && r[k - 1].lo > lo) { r[k] = r[k - 1]; k--; }
            r[k] = (GcRange){lo, hi, store};
        }
    }
    int m = 0;
    for (int i = 0; i < n; i++) {  // merged (nearby bound ranges too: a table entry costs more than a small gap)
        if (m && r[i].lo <= r[m - 1].hi + 4096) { if (r[i].hi > r[m - 1].hi) r[m - 1].hi = r[i].hi; }
        else r[m++] = r[i];
    }
    if (m > GMAP_MAX) m = GMAP_MAX;
    // The learned ranges (reached through pointers - gres_learn): newest first while table slots remain, never
    // expanding a storing range's write-back or collapsing unrelated heap regions into one multi-megabyte span.
    for (int i = gl_n - 1; i >= 0 && m < GMAP_MAX - 2; i--) {
        uint64_t lo = gl_learned[i].lo, hi = gl_learned[i].hi;
        bool covered = false;
        for (int k = 0; k < m && !covered; k++) {
            if (r[k].lo <= lo && hi <= r[k].hi) { covered = true; break; }
            if (!r[k].store && lo <= r[k].hi + 4096 && hi + 4096 >= r[k].lo) {
                if (lo < r[k].lo) r[k].lo = lo;
                if (hi > r[k].hi) r[k].hi = hi;
                covered = true;
            }
        }
        if (covered) continue;
        int k = m++;
        while (k > 0 && r[k - 1].lo > lo) { r[k] = r[k - 1]; k--; }
        r[k] = (GcRange){lo, hi, false, true};
    }
    uint64_t total = 0;
    for (int i = 0; i < m; i++) total += (r[i].hi - r[i].lo + 255) & ~255ull;
    {   // LARECOMP_LOG_GCOPY=n: every copy of one frame in n (which stages, storing or not, the ranges) - diagnostics
        static long logn = -1;
        if (logn < 0) { const char *e = getenv("LARECOMP_LOG_GCOPY"); logn = e ? atol(e) : 100; }
        if (logn > 0 && renderer_present_count() % (uint64_t)logn == 0) {
            char b[512];
            int o = 0;
            for (int i = 0; i < m && o < 440; i++)
                o += snprintf(b + o, sizeof b - o, " %llx+%llx", (unsigned long long)r[i].lo, (unsigned long long)(r[i].hi - r[i].lo));
            LOG("[gcopy] frame %llu stages %x %s %d ranges %.1f KB:%s%s\n", (unsigned long long)renderer_present_count(),
                stage_mask, store ? "STORE" : "load", m, total / 1024.0, b, total > RING_SLICE_SIZE ? " (TOO MUCH: skipped)" : "");
        }
    }
    if (m && gres_prepare(r, m, store)) {
        if (!store && m <= GMAP_MAX) {
            s_gprep_cache.seq = vk_pending_seq();
            s_gprep_cache.gcopy_gen = gcopy_gen;
            s_gprep_cache.sbuf_gen = sbuf_gen;
            s_gprep_cache.stage_mask = stage_mask;
            s_gprep_cache.gc_size = gc_size;
            s_gprep_cache.m = m;
            for (int i = 0; i < m; i++) {
                s_gprep_cache.r[i] = r[i];
                uint32_t now_pt = 0;
                (void)vk_pages_changed(HEAP_BASE + r[i].lo, r[i].hi - r[i].lo, 0, &now_pt);
                s_gprep_cache.pt_gen[i] = now_pt;
            }
            memcpy(s_gprep_cache.tab, gmap_tab, sizeof gmap_tab);
            s_gprep_cache.span = gc_span;
        }
        return;  // (the arena: what shaders store stays on the GPU)
    }
    memset(gmap_tab, 0, sizeof gmap_tab);
    gc_size = 0;
    if (!m || total > RING_SLICE_SIZE) return;  // (too much: those loads read zero, as without this)
    uint64_t ct0 = plat_now_ns();
    gc_span = vk_transient(total, 256);
    gc_size = total;
    uint64_t off = 0, seq = vk_pending_seq();
    pthread_mutex_lock(&gc_lock);
    for (int i = 0; i < m; i++) {
        uint64_t len = r[i].hi - r[i].lo;
        memcpy((uint8_t *)gc_span.ptr + off, (const void *)(uintptr_t)(HEAP_BASE + r[i].lo), len);
        gmap_tab[i * 4 + 0] = (uint32_t)r[i].lo;
        gmap_tab[i * 4 + 1] = (uint32_t)len;
        gmap_tab[i * 4 + 2] = (uint32_t)(off >> 2);
        if (r[i].store && !gres_init() && gc_nback < 256)
            gc_back[gc_nback++] = (GcBack){(const uint8_t *)gc_span.ptr + off, HEAP_BASE + r[i].lo, len, seq, NULL, NULL};
        off += (len + 255) & ~255ull;
    }
    pthread_mutex_unlock(&gc_lock);
    gmap_tab[GMAP_MAX * 4] = (uint32_t)m;
    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - ct0, memory_order_relaxed);
}
#endif

// ---- vertex / index cache
// Reading vertex / index data in place from the imported heap crosses PCIe for every vertex fetched on a discrete GPU
// (outdoors at 3x internal resolution on an RTX 3080 Ti: ~0.7-1.9 ms of GPU a frame; more on PCIe 3.0), and copying it
// per draw instead moves about as much onto the CPU. So each range bound for drawing gets a device-local copy, refreshed
// only where the CPU wrote since (the OS's page write tracking, plat_written_pages, asked at submission: vc_flush): one
// sequential GPU copy of the written pages in the submission's upload buffer (which completes before its draws) instead
// of fetches across the bus. Overlapping ranges are separate entries; the per-page generation keeps them all current.
// Pages the GPU writes itself (a compute dispatch's copy-back, gfast_finish) are never cached: draws over them read the
// heap in place as before, and so does everything when the OS gives no write tracking. LARECOMP_VK_VCACHE=0: off.
#define VC_PAGE 4096ull
#define VC_TAB 8192                   // entries (open addressing)
#define VC_MAX_RANGE (64ull << 20)    // larger bound ranges: read in place
static uint64_t vc_budget_bytes(void) {
    static uint64_t budget = 0;
    if (!budget) {
        const char *e = getenv("LARECOMP_VK_VC_BUDGET_MB");
#ifdef __ANDROID__
        uint64_t mb = e ? (uint64_t)atoll(e) : 192ull;  // unified memory: 192 MB keeps PSS well below Android LMK
#else
        uint64_t mb = e ? (uint64_t)atoll(e) : 768ull;
#endif
        if (mb < 32) mb = 32;
        if (mb > 1024) mb = 1024;
        budget = mb << 20;
    }
    return budget;
}
typedef struct {
    uint64_t lo, hi, used_seq;
    uint32_t gen, epoch;
    VkBuffer buf;
    VmaAllocation mem;
    bool gpu;
#ifdef __ANDROID__
    // mhrise-arch v2: 3-Copy Direct Mirror promotion for frequently rewritten vertex/index buffers
    bool direct;
    bool promote_pending;
    bool direct_noncoherent;
    uint8_t direct_slot;
    uint8_t rewrite_streak;
    VkBuffer direct_buf[3];
    VmaAllocation direct_mem[3];
    uint8_t *direct_ptr[3];
#endif
} VcEnt;
static uint64_t stat_mirror_direct_promos, stat_mirror_direct_hits;
static VcEnt vc_tab[VC_TAB];
static uint32_t vc_pend[VC_TAB];  // entries the pending submission draws from (vc_flush brings them up to date)
static int vc_npend;
static uint32_t *vc_page_gen;  // per heap page: the generation of its last CPU write seen (vc_gen when observed)
static uint8_t *vc_page_gpu;   // per heap page: written by the GPU
static uint32_t vc_gen = 1, vc_epoch = 1;  // (epoch: bumped when pages turn GPU-written: entries check again)
static uint64_t vc_bytes;
#define VC_DEAD 1024
static struct { VkBuffer b; VmaAllocation m; uint64_t seq; } vc_dead[VC_DEAD];
static int vc_ndead;
static int vc_on = -1;
// (profiler: draws served / read in place, bytes refreshed, write tracking queries, written pages seen, query time)
uint64_t prof_vc_hits, prof_vc_bypass, prof_vc_copied, prof_vc_queries, prof_vc_scan_pages, prof_vc_scan_ns;

static void vc_free_dead(bool all) {
    uint64_t done = vk_completed_seq();
    int k = 0;
    for (int i = 0; i < vc_ndead; i++) {
        if (!all && vc_dead[i].seq > done) { vc_dead[k++] = vc_dead[i]; continue; }
        vmaDestroyBuffer(g_vk.vma, vc_dead[i].b, vc_dead[i].m);
    }
    vc_ndead = k;
}

static bool vc_drop(VcEnt *e) {  // (freed once the submissions that may read it are done)
    int need_dead = 1;
#ifdef __ANDROID__
    if (e->direct) need_dead = 3;
#endif
    if (vc_ndead + need_dead > VC_DEAD) { wait_why = "vcache drop"; vk_wait_seq(vk_pending_seq() - 1); vc_free_dead(false); }
    if (vc_ndead + need_dead > VC_DEAD) return false;  // (all read by the pending submission: keep it)
#ifdef __ANDROID__
    if (e->direct) {
        for (int k = 0; k < 3; k++) {
            vc_dead[vc_ndead].b = e->direct_buf[k];
            vc_dead[vc_ndead].m = e->direct_mem[k];
            vc_dead[vc_ndead++].seq = e->used_seq;
        }
        vc_bytes -= (e->hi - e->lo) * 3ull;
    } else
#endif
    {
        vc_dead[vc_ndead].b = e->buf; vc_dead[vc_ndead].m = e->mem; vc_dead[vc_ndead++].seq = e->used_seq;
        vc_bytes -= e->hi - e->lo;
    }
    memset(e, 0, sizeof *e);
    return true;
}

#ifdef __ANDROID__
// mhrise-arch v2: Promote a frequently rewritten VcEnt (3+ consecutive frames >=50% dirty) to a
// 3-ring persistently mapped Direct Mirror (zero staging allocation, zero vkCmdCopyBuffer, zero transfer barrier).
static void vc_promote_direct(VcEnt *e) {
    uint64_t len = e->hi - e->lo;
    if (e->direct || !g_settings.gpu_mirrors || len == 0 || len > (8ull << 20)) {
        e->promote_pending = false;
        return;
    }
    if (vc_bytes + len * 2ull > vc_budget_bytes() || vc_ndead >= VC_DEAD) {
        e->promote_pending = false;
        return;
    }
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = len,
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    };
    VmaAllocationCreateInfo ai = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    };
    VkBuffer bufs[3] = {0};
    VmaAllocation mems[3] = {0};
    uint8_t *ptrs[3] = {0};
    bool noncoh = false;
    for (int k = 0; k < 3; k++) {
        VmaAllocationInfo inf = {0};
        if (vmaCreateBuffer(g_vk.vma, &bi, &ai, &bufs[k], &mems[k], &inf) != VK_SUCCESS || !inf.pMappedData) {
            for (int j = 0; j < k; j++) vmaDestroyBuffer(g_vk.vma, bufs[j], mems[j]);
            e->promote_pending = false;
            return;
        }
        ptrs[k] = (uint8_t *)inf.pMappedData;
        VkMemoryPropertyFlags mf = 0;
        vmaGetMemoryTypeProperties(g_vk.vma, inf.memoryType, &mf);
        if (!(mf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) noncoh = true;
    }
    // Retire the single device-local buffer safely once its last submission finishes
    vc_dead[vc_ndead].b = e->buf;
    vc_dead[vc_ndead].m = e->mem;
    vc_dead[vc_ndead++].seq = e->used_seq;
    e->buf = bufs[0];  // keeps c->buf != NULL invariant for open-addressing probes
    e->mem = VK_NULL_HANDLE;
    for (int k = 0; k < 3; k++) {
        e->direct_buf[k] = bufs[k];
        e->direct_mem[k] = mems[k];
        e->direct_ptr[k] = ptrs[k];
    }
    e->direct_noncoherent = noncoh;
    e->direct_slot = 0;
    e->direct = true;
    e->promote_pending = false;
    vc_bytes += len * 2ull;  // net +2x (3 copies replace 1)
    stat_mirror_direct_promos++;
}
#endif

static void vc_trim_to(uint64_t target_bytes) {
    uint64_t pend = vk_pending_seq();
    while (vc_bytes > target_bytes) {
        int lru = -1;
        for (int i = 0; i < VC_TAB; i++)
            if (vc_tab[i].buf && vc_tab[i].used_seq < pend &&
                (lru < 0 || vc_tab[i].used_seq < vc_tab[lru].used_seq))
                lru = i;
        if (lru < 0 || !vc_drop(&vc_tab[lru])) break;
    }
    if (vc_ndead) vc_free_dead(false);
}

#ifdef __ANDROID__
static uint64_t read_proc_rss_mb(void) {
    FILE *f = fopen("/proc/self/status", "re");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            kb = strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb / 1024;
}

void vk_memory_pressure_tick(uint64_t frame) {
    if (vc_ndead) vc_free_dead(false);
    vk_collect_dead();
    vk_transient_trim(false);
    if ((frame % 60) != 0) return;
    static uint64_t soft_limit_mb = 0;
    if (!soft_limit_mb) {
        const char *e = getenv("LARECOMP_MEM_SOFT_LIMIT_MB");
        soft_limit_mb = e ? (uint64_t)atoll(e) : 2200ull;
        if (soft_limit_mb < 1024) soft_limit_mb = 1024;
    }
    uint64_t rss_mb = read_proc_rss_mb();
    if (rss_mb > soft_limit_mb) {
        vc_trim_to(vc_budget_bytes() / 2);
        vk_texture_snapshots_trim();
        vk_transient_trim(true);
    }
}
#endif

// The page tables (vc_page_gen / vc_page_gpu) exist whenever the OS gives write tracking: the vertex cache and the
// texture upload checks (vk_pages_changed) share them. Each write tracking query resets the OS bits, so every query
// stamps the pages it saw written with a new generation, and each user compares against the generation it last saw.
static int pt_state = -1;  // 1: tracking, 0: none
static bool pt_init(void) {
    if (pt_state > 0) return true;
    uint64_t pg = VC_PAGE, one;
    int n = plat_written_pages(HEAP_BASE, VC_PAGE, &one, 1, &pg);  // (is there write tracking?)
    if (n >= 0 && pg == VC_PAGE) {
        pt_state = 1;
        if (!vc_page_gen) vc_page_gen = calloc(HEAP_MAX / VC_PAGE, sizeof *vc_page_gen);
        if (!vc_page_gpu) vc_page_gpu = calloc(HEAP_MAX / VC_PAGE, 1);
        vc_page_gen[0] = ++vc_gen;  // (the probe took page 0's tracking)
        return true;
    }
    return false;
}

// Texture upload checks (textures.c): may guest memory [addr, addr + size) have changed since generation `since`?
// 0: no CPU write since, 1: written, -1: unknown (no tracking, outside the heap, or pages the GPU writes).
// *now: the generation to pass next time.
int vk_pages_changed(uint64_t addr, uint64_t size, uint32_t since, uint32_t *now) {
    if (!size || addr < HEAP_BASE || addr - HEAP_BASE + size > HEAP_MAX || !pt_init()) return -1;
    uint64_t lo = (addr - HEAP_BASE) & ~(VC_PAGE - 1), hi = (addr - HEAP_BASE + size + VC_PAGE - 1) & ~(VC_PAGE - 1);
    static uint64_t pages[4096];
    uint64_t pg = VC_PAGE;
    int n = plat_written_pages(HEAP_BASE + lo, hi - lo, pages, 4096, &pg);
    if (n < 0) return -1;
    uint32_t g = ++vc_gen;
    if (n >= 4096) for (uint64_t p = lo / VC_PAGE; p < hi / VC_PAGE; p++) vc_page_gen[p] = g;
    else for (int k = 0; k < n; k++) vc_page_gen[(pages[k] - HEAP_BASE) / VC_PAGE] = g;
    *now = g;
    int changed = 0;
    for (uint64_t p = lo / VC_PAGE; p < hi / VC_PAGE; p++) {
        if (vc_page_gpu[p]) return -1;
        if (vc_page_gen[p] > since) changed = 1;
    }
    return changed;
}

#ifdef __ANDROID__
// mhrise-arch v2: Copy ONLY dirty 4 KB pages in [lo, hi) into arena offset ga_off using shared vc_page_gen[].
static int vk_sync_dirty_pages_to_arena(uint64_t lo, uint64_t hi, uint32_t since, uint64_t ga_off, uint32_t *now_pt) {
    uint32_t g = 0;
    int chg = vk_pages_changed(HEAP_BASE + lo, hi - lo, since, &g);
    if (now_pt) *now_pt = g;
    if (chg == 0) return 0;
    if (chg < 0 || !vc_page_gen) {
        memcpy(ga_ptr + ga_off, (const void *)(uintptr_t)(HEAP_BASE + lo), hi - lo);
        ga_wrote(ga_off, hi - lo);
        return (int)((hi - lo) / VC_PAGE);
    }
    int dirty = 0;
    uint64_t p_lo = lo / VC_PAGE, p_hi = hi / VC_PAGE;
    for (uint64_t p = p_lo; p < p_hi;) {
        if (since && vc_page_gen[p] <= since) { p++; continue; }
        uint64_t run_start = p;
        while (p < p_hi && (!since || vc_page_gen[p] > since)) p++;
        uint64_t off = (run_start - p_lo) * VC_PAGE;
        uint64_t len = (p - run_start) * VC_PAGE;
        memcpy(ga_ptr + ga_off + off, (const void *)(uintptr_t)(HEAP_BASE + lo + off), len);
        ga_wrote(ga_off + off, len);
        dirty += (int)(p - run_start);
    }
    return dirty;
}
#endif

// Heap pages [lo, hi) (offsets) written by the GPU: never cached from now on.
static void vc_mark_gpu(uint64_t lo, uint64_t hi) {
    if (!pt_init()) return;
    for (uint64_t p = lo / VC_PAGE; p < (hi + VC_PAGE - 1) / VC_PAGE && p < HEAP_MAX / VC_PAGE; p++) vc_page_gpu[p] = 1;
    vc_epoch++;
}

// A storing shader (stage 0 / 1 / 5) may write any of its bound storage buffers.
// The last store's submission (sync lag), and LARECOMP_LOG_STORES=<frame>: that frame's storing draws and dispatches -
// the stage, its shader's code address, the submission and the storage buffers bound (where its stores may land)
static void note_gmem_store(int stage) {
    atomic_store(&g_gmem_store_seq, vk_pending_seq());
    static long at = -2;
    if (at == -2) at = getenv("LARECOMP_LOG_STORES") ? atol(getenv("LARECOMP_LOG_STORES")) : -1;
    if (at < 0 || (long)renderer_present_count() != at || !st.program) return;
    char line[700];
    int o = snprintf(line, sizeof line, "[stores] frame %ld seq %llu stage %d code %llx:", at, (unsigned long long)vk_pending_seq(),
                     stage, (unsigned long long)st.program->stages[stage].code_addr);
    for (int i = 0; i < 16 && o < (int)sizeof line - 48; i++)
        if (st.sbuf[stage][i].addr)
            o += snprintf(line + o, sizeof line - o, " sb%d %llx+%llx", i, (unsigned long long)st.sbuf[stage][i].addr,
                          (unsigned long long)st.sbuf[stage][i].size);
    LOG("%s\n", line);
}

static void vc_mark_sbufs(int stage) {
    for (int i = 0; i < 16; i++) {
        uint64_t a = st.sbuf[stage][i].addr, sz = st.sbuf[stage][i].size;
        if (a >= HEAP_BASE && sz && a - HEAP_BASE < HEAP_MAX) vc_mark_gpu(a - HEAP_BASE, a - HEAP_BASE + sz);
    }
}

static bool vcache_lookup(uint64_t addr, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
#ifdef __ANDROID__
    if (gmem_buf) {
        const char *e = getenv("LARECOMP_VK_VCACHE");
        if (!e || atoi(e) <= 0) {
            prof_vc_bypass++;
            return false;
        }
    }
#endif
    if (vc_on < 0 || !vc_on) {
        const char *e = getenv("LARECOMP_VK_VCACHE");
        vc_on = (!e || atoi(e) != 0) && pt_init();
    }
#ifdef __ANDROID__
    bool cpu_fill = !gmem_buf && gcopy_mode;  // (Qualcomm's driver: filled from the CPU - vc_flush)
#else
    bool cpu_fill = false;
#endif
    if (!vc_on || (!gmem_buf && !cpu_fill) || size > VC_MAX_RANGE) return false;
    uint64_t lo = (addr - HEAP_BASE) & ~(VC_PAGE - 1), hi = (addr - HEAP_BASE + size + VC_PAGE - 1) & ~(VC_PAGE - 1);
    if (hi > (gmem_buf ? gmem_size : HEAP_MAX)) return false;
    uint64_t pend = vk_pending_seq();
    uint64_t h = (lo * 0x9E3779B97F4A7C15ull) ^ (hi * 0xC2B2AE3D27D4EB4Full);
    uint32_t slot = (uint32_t)(h ^ (h >> 32)) & (VC_TAB - 1), free_slot = ~0u, old_slot = ~0u;
    VcEnt *e = NULL;
    for (int probe = 0; probe < 16; probe++, slot = (slot + 1) & (VC_TAB - 1)) {
        VcEnt *c = &vc_tab[slot];
        if (c->buf && c->lo == lo && c->hi == hi) { e = c; break; }
        if (!c->buf && free_slot == ~0u) free_slot = slot;
        if (c->buf && c->used_seq < pend && (old_slot == ~0u || c->used_seq < vc_tab[old_slot].used_seq)) old_slot = slot;
    }
    if (!e) {  // a new range: its own device-local buffer (gen 0: copied whole at the submission)
        if (vc_npend == VC_TAB) return false;
        if (vc_ndead) vc_free_dead(false);
        if (free_slot == ~0u) {
            if (old_slot == ~0u || !vc_drop(&vc_tab[old_slot])) return false;
            free_slot = old_slot;
        }
        uint64_t budget = vc_budget_bytes();
        while (vc_bytes + (hi - lo) > budget) {  // over budget: the least recently used entry goes
            int lru = -1;
            for (int i = 0; i < VC_TAB; i++)
                if (vc_tab[i].buf && vc_tab[i].used_seq < pend && (lru < 0 || vc_tab[i].used_seq < vc_tab[lru].used_seq)) lru = i;
            if (lru < 0 || !vc_drop(&vc_tab[lru])) return false;
        }
        e = &vc_tab[free_slot];
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = hi - lo,
                                 .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateBuffer(g_vk.vma, &bi, &ai, &e->buf, &e->mem, NULL) != VK_SUCCESS) { memset(e, 0, sizeof *e); return false; }
        e->lo = lo; e->hi = hi;
        vc_bytes += hi - lo;
    }
    if (e->epoch != vc_epoch) {  // (pages turned GPU-written since: is this range one of them?)
        e->gpu = false;
        for (uint64_t p = lo / VC_PAGE; p < hi / VC_PAGE && !e->gpu; p++) e->gpu = vc_page_gpu[p];
        e->epoch = vc_epoch;
    }
    if (e->gpu) { prof_vc_bypass++; return false; }
    if (e->used_seq != pend) {  // first use in this submission: brought up to date by vc_flush before it runs
#ifdef __ANDROID__
        if (e->promote_pending && !e->direct) vc_promote_direct(e);
        if (e->direct) e->direct_slot = (uint8_t)((e->direct_slot + 1u) % 3u);
#endif
        e->used_seq = pend;
        vc_pend[vc_npend++] = (uint32_t)(e - vc_tab);
    }
    prof_vc_hits++;
#ifdef __ANDROID__
    if (e->direct) {
        *buf = e->direct_buf[e->direct_slot];
        *off = addr - HEAP_BASE - lo;
        return true;
    }
#endif
    *buf = e->buf;
    *off = addr - HEAP_BASE - lo;
    return true;
}

static int vc_pend_cmp(const void *a, const void *b) {
    uint64_t x = vc_tab[*(const uint32_t *)a].lo, y = vc_tab[*(const uint32_t *)b].lo;
    return x < y ? -1 : x > y;
}

// At submission (vk_submit_extra, before the upload buffer closes): the pages the CPU wrote in the ranges this
// submission draws from - one write tracking query per run of nearby ranges (a query costs about as much as scanning
// ~64 pages: ranges closer than that share one) - and their copies into the cache, ahead of the draws.
void vc_flush(void) {
    if (!vc_npend) return;
    qsort(vc_pend, (size_t)vc_npend, sizeof vc_pend[0], vc_pend_cmp);
    uint32_t g = ++vc_gen;
    static uint64_t pages[4096];
    uint64_t t0 = SDL_GetTicksNS();
    for (int i = 0; i < vc_npend;) {
#ifdef __ANDROID__
        if (vc_tab[vc_pend[i]].direct) { i++; continue; }
#endif
        uint64_t lo = vc_tab[vc_pend[i]].lo, hi = vc_tab[vc_pend[i]].hi;
        int j = i + 1;
        for (; j < vc_npend; j++) {
#ifdef __ANDROID__
            if (vc_tab[vc_pend[j]].direct) continue;
#endif
            if (vc_tab[vc_pend[j]].lo > hi + 64 * VC_PAGE) break;
            if (vc_tab[vc_pend[j]].hi > hi) hi = vc_tab[vc_pend[j]].hi;
        }
        uint64_t pg = VC_PAGE;
        int n = plat_written_pages(HEAP_BASE + lo, hi - lo, pages, 4096, &pg);
        prof_vc_queries++;
        if (n < 0 || n >= 4096) for (uint64_t p = lo / VC_PAGE; p < hi / VC_PAGE; p++) vc_page_gen[p] = g;  // (all)
        else for (int k = 0; k < n; k++) vc_page_gen[(pages[k] - HEAP_BASE) / VC_PAGE] = g;
        if (n > 0) prof_vc_scan_pages += (uint64_t)n;
        i = j;
    }
    prof_vc_scan_ns += SDL_GetTicksNS() - t0;
    uint64_t vc_cp_t0 = plat_now_ns();
    VkCommandBuffer cb = VK_NULL_HANDLE;
    for (int i = 0; i < vc_npend; i++) {
        VcEnt *e = &vc_tab[vc_pend[i]];
#ifdef __ANDROID__
        if (e->direct) {
            uint64_t len = e->hi - e->lo;
            uint8_t slot = e->direct_slot;
            memcpy(e->direct_ptr[slot], (const void *)(uintptr_t)(HEAP_BASE + e->lo), len);
            if (e->direct_noncoherent) vmaFlushAllocation(g_vk.vma, e->direct_mem[slot], 0, len);
            prof_vc_copied += len;
            stat_mirror_direct_hits++;
            e->gen = g;
            continue;
        }
#endif
        VkBufferCopy cp[64];
        int nc = 0;
        uint64_t dirty_pages = 0;
        for (uint64_t p = e->lo / VC_PAGE; p < e->hi / VC_PAGE; p++) {
            if (e->gen && vc_page_gen[p] <= e->gen) continue;
            dirty_pages++;
            uint64_t o = p * VC_PAGE;
            if (nc && cp[nc - 1].srcOffset + cp[nc - 1].size == o) { cp[nc - 1].size += VC_PAGE; continue; }
            if (nc == 64) { nc = 1; cp[0] = (VkBufferCopy){e->lo, 0, e->hi - e->lo}; break; }  // (scattered: the whole range)
            cp[nc++] = (VkBufferCopy){o, o - e->lo, VC_PAGE};
        }
        if (nc && !cb) cb = vk_upload_cmd();
        if (nc && gmem_buf) vkCmdCopyBuffer(cb, gmem_buf, e->buf, (uint32_t)nc, cp);
        else if (nc) {  // (copy mode: no heap buffer - the written pages go through the upload ring)
            uint64_t tot = 0, o = 0;
            for (int k = 0; k < nc; k++) tot += cp[k].size;
            VkSpan sp = vk_transient(tot, 256);
            for (int k = 0; k < nc; k++) {
                memcpy((uint8_t *)sp.ptr + o, (const void *)(uintptr_t)(HEAP_BASE + cp[k].srcOffset), cp[k].size);
                cp[k].srcOffset = sp.off + o;
                o += cp[k].size;
            }
            vkCmdCopyBuffer(cb, sp.buf, e->buf, (uint32_t)nc, cp);
        }
#ifdef __ANDROID__
        if (g_settings.gpu_mirrors && !gmem_buf && (e->hi - e->lo) <= (8ull << 20)) {
            uint64_t tot_pages = (e->hi - e->lo) / VC_PAGE;
            if (dirty_pages > 0 && dirty_pages * 2ull >= tot_pages) {
                if (e->rewrite_streak < 255) e->rewrite_streak++;
                if (e->rewrite_streak >= 3) e->promote_pending = true;
            } else {
                e->rewrite_streak = 0;
            }
        }
#endif
        for (int k = 0; k < nc; k++) prof_vc_copied += cp[k].size;
        e->gen = g;
    }
    vc_npend = 0;
    atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - vc_cp_t0, memory_order_relaxed);
}

// Vertex / index data from the imported guest heap (renderer.m bind_guest reads g_guest_buffer the same way): the
// device-local cache above, else read in place - no per-draw copy, no index scan for the copy size. The game fences its
// CPU writes as on the Switch. Falls back to copies outside the heap or without the import; LARECOMP_VK_COPY_VERTICES=1
// forces copies.
#ifdef __ANDROID__
static bool gres_direct(uint64_t addr, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
    if (!ga_buf || addr < HEAP_BASE || !size || addr - HEAP_BASE + size > HEAP_MAX) return false;
    uint64_t lo = addr - HEAP_BASE, hi = lo + size;
    for (int i = 0; i < ga_nres; i++) {
        GaRes *e = &ga_res[i];
        if (e->live && e->stored && e->lo <= lo && hi <= e->hi) {
            gres_sync(e);
            *buf = ga_buf;
            *off = e->off + (lo - e->lo);
            return true;
        }
    }
    return false;
}
#endif

static bool guest_direct(uint64_t addr, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
    static int copy = -1;
    if (copy < 0) copy = getenv("LARECOMP_VK_COPY_VERTICES") != NULL;
    if (copy || addr < HEAP_BASE) return false;
#ifdef __ANDROID__
    if (gcopy_mode && !gmem_buf)
        return addr + size <= HEAP_BASE + HEAP_MAX &&
               (vcache_lookup(addr, size, buf, off) || gres_direct(addr, size, buf, off));
#endif
    if (addr + size > HEAP_BASE + gmem_size && kernel_heap_size() != gmem_tried) { gmem_tried = kernel_heap_size(); gmem_info(); }
    if (!gmem_buf || addr + size > HEAP_BASE + gmem_size) return false;
    if (vcache_lookup(addr, size, buf, off)) return true;
    *buf = gmem_buf;
    *off = addr - HEAP_BASE;
    return true;
}

static int g_cs_n;  // (compute program table below)

// In-place reboot (device.c backend_reset; GPU idle): drop what is keyed by guest addresses - programs by code
// address (the old Prog / Pipe objects are leaked, so pipeline keys holding their pointers can't collide), compute
// programs, shared copies - and the heap import: its pages are replaced (re-imported on first use).
void vk_exec_reset(void) {
    memset(prog_tab, 0, sizeof prog_tab);
    memset(pipe_tab, 0, sizeof pipe_tab);
    g_cs_n = 0;
    gcopy_gen++;
    desc_epoch++;
    for (int i = 0; i < RING_SLOTS; i++) {
        ring_free_slot_ovf(i);
        g_ring.head[i] = 0;
        g_ring.seq[i] = 0;
    }
    g_ring.slot = 0;
    if (gmem_buf) {
        vkDestroyBuffer(g_vk.dev, gmem_buf, NULL);
        vkFreeMemory(g_vk.dev, gmem_mem, NULL);
        gmem_buf = VK_NULL_HANDLE;
        gmem_mem = VK_NULL_HANDLE;
    }
    gmem_size = gmem_tried = 0;
    g_inplace_copy = -1;  // (the next boot reads the setting again: resolve_feedback)
#ifdef __ANDROID__
    gcopy_mode = !g_vk.host_import && !getenv("LARECOMP_VK_NO_GCOPY");  // (until the next heap is placed: vk_heap_place)
    gres_reset();  // (the arena's resident ranges: keyed by the old heap's addresses)
#endif
    pthread_mutex_lock(&wb_lock);
    for (int i = 0; i < WB_SLOTS; i++) wb_ent[i].busy = false;
    for (int k = 0; k < WB_CACHE_MAX; k++) {
        wb_cache[k].valid = false;
        wb_cache[k].hits = 0;
    }
    atomic_store_explicit(&wb_busy_count, 0, memory_order_release);
    atomic_store_explicit(&wb_guest_busy_count, 0, memory_order_release);
    pthread_mutex_unlock(&wb_lock);
    pthread_mutex_lock(&cq_lock);
    for (int i = 0; i < SUBS; i++) { cq[i].n = 0; cq[i].ts = false; }
    pthread_mutex_unlock(&cq_lock);
    for (int i = 0; i < VC_TAB; i++) {  // (the vertex cache & 3-ring direct mirrors: copies of the old pages)
#ifdef __ANDROID__
        if (vc_tab[i].direct) {
            for (int k = 0; k < 3; k++)
                if (vc_tab[i].direct_buf[k]) vmaDestroyBuffer(g_vk.vma, vc_tab[i].direct_buf[k], vc_tab[i].direct_mem[k]);
        } else
#endif
        if (vc_tab[i].buf) vmaDestroyBuffer(g_vk.vma, vc_tab[i].buf, vc_tab[i].mem);
    }
    memset(vc_tab, 0, sizeof vc_tab);
    vc_npend = 0;
    vc_free_dead(true);
    vc_bytes = 0;
    if (vc_page_gpu) memset(vc_page_gpu, 0, HEAP_MAX / VC_PAGE);
    vc_epoch++;
    st_defaults();
}

static void texture_info(int stage, ShaderInfo *si, int i, VkDescriptorImageInfo *out, float sc[2], uint32_t wh[2]) {
    ShaderTexture *st_ = &si->tex[i];
    uint64_t h = shader_texture_handle(stage, st_);
    VkImageView view = VK_NULL_HANDLE;
    VkSampler smp = VK_NULL_HANDLE;
    uint32_t tic = h & 0xFFFFF, tsc = (uint32_t)(h >> 20) & 0xFFF;
    sc[0] = sc[1] = 1;
    wh[0] = wh[1] = 0;
    if (h && st.tpool && tic < (uint32_t)st.tpool->count) {
        NvnTexEntry *e = &((NvnTexEntry *)st.tpool->entries)[tic];
        if (e->tex) {
            // Per-frame memo: ~2400 lookups per overworld frame recomputed the view (format / range math, cache
            // probe). The first lookup of a frame still runs vk_view (upload check); a view that may have been
            // destroyed (eviction, image re-created) bumps vk_view_gen. LARECOMP_VK_NO_TEX_MEMO=1 disables.
            extern uint32_t vk_view_gen;
            extern uint64_t vk_frame_counter(void);
            static int nomemo = -1;
            if (nomemo < 0) nomemo = getenv("LARECOMP_VK_NO_TEX_MEMO") != NULL;
            static struct { NvnTexture *tex; uint64_t vh, frame; uint32_t gen; uint8_t type, has_view; VkImageView view; } memo[1024];
            uint64_t vh = e->has_view ? hash_words(0, &e->view, sizeof e->view) : 0, frame = vk_frame_counter();
            uint32_t ms = (uint32_t)((((uintptr_t)e->tex >> 4) ^ vh ^ (uint64_t)st_->type * 0x9E3779B97F4A7C15ull) & 1023);
            if (!nomemo && memo[ms].tex == e->tex && memo[ms].vh == vh && memo[ms].frame == frame && memo[ms].gen == vk_view_gen &&
                memo[ms].type == st_->type && memo[ms].has_view == e->has_view) {
                view = memo[ms].view;
            } else {
                view = vk_view(naliases ? alias_read(e->tex) : e->tex, &e->view, e->has_view, false, st_->type);
                memo[ms].tex = e->tex; memo[ms].vh = vh; memo[ms].frame = frame; memo[ms].gen = vk_view_gen;
                memo[ms].type = (uint8_t)st_->type; memo[ms].has_view = e->has_view; memo[ms].view = view;
            }
            renderer_texture_scale(e->tex, &sc[0], &sc[1]);
            if (e->tex == scene_up.t && stage == 1) { view = scene_up_view(e); sc[0] = scene_up.sx; sc[1] = scene_up.sy; }
            wh[0] = e->tex->width; wh[1] = e->tex->height;
            for (int k = 0; k < nfeedback; k++)
                if (e->tex == feedback_tex[k] && is_attachment_entry(e) && (st_->type == TEXTYPE_2D || st_->type == TEXTYPE_2D_ARRAY)) {
                    view = feedback_view[k];
                    TexBackend *sn = feedback_snap[k];
                    if (sn && (st_->type == TEXTYPE_2D_ARRAY || sn->layers > 1 || sn->levels > 1)) {
                        // (the entry's own levels / layers, as vk_view takes them, over the full copy)
                        const NvnTextureView *v = e->has_view ? &e->view : NULL;
                        uint32_t lv0 = v && (v->setmask & 1) ? v->base_level : 0, ly0 = v && (v->setmask & 2) ? v->min_layer : 0;
                        if (lv0 >= sn->levels) lv0 = sn->levels - 1;
                        if (ly0 >= sn->layers) ly0 = sn->layers - 1;
                        uint32_t nlv = v && (v->setmask & 1) && v->num_levels ? v->num_levels : sn->levels - lv0;
                        uint32_t nly = v && (v->setmask & 2) && v->num_layers ? v->num_layers : sn->layers - ly0;
                        if (lv0 + nlv > sn->levels) nlv = sn->levels - lv0;
                        if (ly0 + nly > sn->layers) nly = sn->layers - ly0;
                        static const VkComponentMapping idm = {0};
                        VkImageAspectFlags sa2 = sn->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : sn->aspect;
                        view = st_->type == TEXTYPE_2D_ARRAY
                             ? vk_image_view(sn, VK_IMAGE_VIEW_TYPE_2D_ARRAY, sn->format, lv0, nlv, ly0, nly, idm, sa2)
                             : vk_image_view(sn, VK_IMAGE_VIEW_TYPE_2D, sn->format, lv0, nlv, ly0, 1, idm, sa2);
                    } else if (st_->type == TEXTYPE_2D_ARRAY) view = vk_dummy_view(TEXTYPE_2D_ARRAY);
                }
        }
    }
    if (h && st.spool && tsc < (uint32_t)st.spool->count) {
        NvnSamplerDesc *sd = &((NvnSamplerDesc *)st.spool->entries)[tsc];
        smp = st_->shadow ? vk_sampler(sd) : vk_sampler_plain(sd);
    }
    {   // (diagnosis) LARECOMP_VS_NEAREST=1: the vertex stage's textures through a nearest, clamped sampler - the terrain
        // reads its heights there, and a seam between two tiles that closes with it comes from the filtering
        static int nearest = -1;
        static VkSampler ns;
        if (nearest < 0) nearest = getenv("LARECOMP_VS_NEAREST") != NULL;
        if (nearest && stage == 0 && !st_->shadow) {
            if (!ns) {
                VkSamplerCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                                          .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                          .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                          .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                          .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 16};
                vkCreateSampler(g_vk.dev, &ci, NULL, &ns);
            }
            smp = ns;
        }
    }
    if (!view) view = vk_dummy_view(st_->type);
    if (!smp) smp = vk_default_sampler(true);
    *out = (VkDescriptorImageInfo){smp, view, VK_IMAGE_LAYOUT_GENERAL};
}

// Writes the descriptor set of one stage. gx..gz: compute group counts (driver constants).
// pre_ii: texture descriptors already resolved by the caller (draw: fragment textures, needed earlier for the
// viewport decision), or NULL.
static float g_mirror_w;  // mirror mode's composite: its render target width (rscale[65].x; 0 otherwise)


// dyn / ndyn: the set's dynamic uniform buffer offsets, in binding order (its bindings of that type: compile_program)
static VkDescriptorSet stage_set(VkCommandBuffer cb, VkPipelineBindPoint bp, Prog *p, VkDescriptorSetLayout layout, uint32_t set,
                                 int stage, ShaderInfo *si, const float *rscale_row0, const float tint[8], uint32_t gx, uint32_t gy,
                                 uint32_t gz, const VkDescriptorImageInfo *pre_ii, uint32_t *dyn, uint32_t *ndyn) {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkWriteDescriptorSet w[MAX_BIND];
    VkDescriptorBufferInfo bi[MAX_BIND];
    VkDescriptorImageInfo ii[MAX_BIND];
    int n = 0;
    int sg = stage == 1 ? 1 : 0;
#ifdef __ANDROID__
    static int planned = -1;
    if (planned < 0) {
        const char *e = getenv("LARECOMP_VK_DESCRIPTOR_PLAN");
        planned = !e || atoi(e) != 0;  // DescriptorPlan handles both static & dynamic UBOs; set =0 to disable
    }
    const DescriptorPlan *plan = &p->descriptor_plans[set];
#endif
#ifdef __ANDROID__
    static __thread float rs_buf[2][66][4];  // per-stage TLS zero-init avoids 1056-byte memset per draw
    static __thread int rs_prev_ntex[2];
#else
    float rs[66][4] = {{1, 1, 0, 0}};  // ([65]: mirror mode, renderer.m)
    if (rscale_row0) memcpy(rs[0], rscale_row0, 16);
    rs[65][0] = g_mirror_w;
#endif
#ifdef __ANDROID__
    int regular_count = planned ? plan->nregular : p->nbinds;
    for (int i = 0; i < regular_count; i++) {
        VkBindingInfo *b = &p->binds[planned ? plan->regular[i] : i];
#else
    for (int i = 0; i < p->nbinds; i++) {
        VkBindingInfo *b = &p->binds[i];
#endif
        if (b->set != set) continue;
        w[n] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = b->binding,
                                      .descriptorCount = 1, .descriptorType = b->type};
        if (b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && b->binding >= 32) {
            int ti = (int)b->binding - 32;
            float sc[2]; uint32_t wh[2];
            if (ti < si->ntex && pre_ii && ti < 64) { ii[n] = pre_ii[ti]; sc[0] = tex_sc[sg][ti][0]; sc[1] = tex_sc[sg][ti][1]; wh[0] = tex_wh[sg][ti][0]; wh[1] = tex_wh[sg][ti][1]; }
            else if (ti < si->ntex) texture_info(stage, si, ti, &ii[n], sc, wh);
            else { ii[n] = (VkDescriptorImageInfo){vk_default_sampler(true), vk_dummy_view(TEXTYPE_2D), VK_IMAGE_LAYOUT_GENERAL}; sc[0] = sc[1] = 1; wh[0] = wh[1] = 0; }
            if (ti < 64) {
                tex_sc[sg][ti][0] = sc[0]; tex_sc[sg][ti][1] = sc[1];
                tex_wh[sg][ti][0] = wh[0]; tex_wh[sg][ti][1] = wh[1];
            }
            w[n].pImageInfo = &ii[n];
        } else if (is_ubo(b->type) && b->binding < 17) {
            uint64_t tc_ = prof > 0 ? plat_now_ns() : 0;
            bi[n] = cbuf_info(stage, si, (int)b->binding, gx, gy, gz);
            if (prof > 0) prof_cbuf += plat_now_ns() - tc_;
            w[n].pBufferInfo = &bi[n];
        } else if (b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
#ifdef __ANDROID__
            if (b->binding == GMISS_BUFFER_INDEX) bi[n] = gmiss_info();
            else
#endif
            bi[n] = b->binding == GFAST_BUFFER_INDEX ? gfast_info() : gmem_info();
            w[n].pBufferInfo = &bi[n];
#ifdef __ANDROID__
            if (!gmem_buf && b->binding != GFAST_BUFFER_INDEX && b->binding != GMISS_BUFFER_INDEX) {  // (diagnostic: global memory without the heap import)
                static const void *seen[256];
                static int nseen;
                bool known = false;
                for (int k = 0; k < nseen && !known; k++) known = seen[k] == si;
                if (!known && nseen < 256) {
                    seen[nseen++] = si;
                    LOG("[vk] gmem off: stage %d shader %p %s (%d such shaders)\n", stage, (const void *)si,
                        si->uses_gmem_store ? "STORES" : "loads", nseen);
                }
            }
#endif
        } else {
            continue;  // rscale / tint: written below, once the textures (and their scales) are known
        }
        n++;
    }
#ifdef __ANDROID__
    int deferred_count = planned ? plan->ndeferred : p->nbinds;
    for (int i = 0; i < deferred_count; i++) {
        VkBindingInfo *b = &p->binds[planned ? plan->deferred[i] : i];
#else
    for (int i = 0; i < p->nbinds; i++) {
        VkBindingInfo *b = &p->binds[i];
#endif
        if (b->set != set || !is_ubo(b->type) ||
            (b->binding != 18 && b->binding != 19 && b->binding != GMAP_BUFFER_INDEX && b->binding != CBPATCH_BUFFER_INDEX)) continue;
        w[n] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = b->binding,
                                      .descriptorCount = 1, .descriptorType = b->type};
        if (b->binding == CBPATCH_BUFFER_INDEX) {  // the rows cbwin_bind took for this stage (its cbuf_info calls: above)
            bi[n] = ubo_span(copy_dedupe(sg ? DEDUPE_CBP_F : DEDUPE_CBP_V, &cbw_patch[sg], sizeof cbw_patch[sg], 256),
                             sizeof cbw_patch[sg]);
        } else if (b->binding == GMAP_BUFFER_INDEX) {  // (compute) this dispatch's fast-copy table: gfast_prepare
#ifdef __ANDROID__
            bi[n] = ubo_span(gmap_copy(), sizeof gmap_tab);
#else
            bi[n] = ubo_span(vk_transient_copy(gmap_tab, sizeof gmap_tab, 256), sizeof gmap_tab);
#endif
        } else if (b->binding == 18) {
#ifdef __ANDROID__
            static struct { uint64_t seq; float row0[4]; float mirror_w; int ntex; float sc[64][2]; VkSpan span; } rs_cache[2];
            int ntex = si->ntex < 64 ? si->ntex : 64;
            uint64_t rs_seq = vk_pending_seq() ^ (desc_epoch << 40);
            float r0[4] = {1, 1, 0, 0};
            if (rscale_row0) memcpy(r0, rscale_row0, 16);
            if (rs_cache[sg].seq == rs_seq && rs_cache[sg].ntex == ntex &&
                rs_cache[sg].mirror_w == g_mirror_w &&
                memcmp(rs_cache[sg].row0, r0, 16) == 0 &&
                (!ntex || memcmp(rs_cache[sg].sc, tex_sc[sg], (size_t)ntex * sizeof(float[2])) == 0)) {
                bi[n] = ubo_span(rs_cache[sg].span, sizeof rs_buf[sg]);
            } else {
                float (*rs)[4] = rs_buf[sg];
                memcpy(rs[0], r0, 16);
                rs[65][0] = g_mirror_w;
                for (int t = 0; t < ntex; t++) { rs[1 + t][0] = tex_sc[sg][t][0]; rs[1 + t][1] = tex_sc[sg][t][1]; }
                if (ntex < rs_prev_ntex[sg])
                    memset(&rs[1 + ntex], 0, (size_t)(rs_prev_ntex[sg] - ntex) * sizeof rs_buf[0][0]);
                rs_prev_ntex[sg] = ntex;
                VkSpan sp = copy_dedupe(sg ? DEDUPE_RSCALE_F : DEDUPE_RSCALE_V, rs_buf[sg], sizeof rs_buf[sg], 256);
                rs_cache[sg].seq = rs_seq;
                memcpy(rs_cache[sg].row0, r0, 16);
                rs_cache[sg].mirror_w = g_mirror_w;
                rs_cache[sg].ntex = ntex;
                if (ntex) memcpy(rs_cache[sg].sc, tex_sc[sg], (size_t)ntex * sizeof(float[2]));
                rs_cache[sg].span = sp;
                bi[n] = ubo_span(sp, sizeof rs_buf[sg]);
            }
#else
            for (int t = 0; t < si->ntex && t < 64; t++) { rs[1 + t][0] = tex_sc[sg][t][0]; rs[1 + t][1] = tex_sc[sg][t][1]; }
            bi[n] = ubo_span(copy_dedupe(sg ? DEDUPE_RSCALE_F : DEDUPE_RSCALE_V, rs, sizeof rs, 256), sizeof rs);
#endif
        } else {
            float zero[8] = {0};
            bi[n] = ubo_span(copy_dedupe(DEDUPE_TINT, tint ? tint : zero, 32, 256), 32);
        }
        w[n].pBufferInfo = &bi[n];
        n++;
    }
    {   // dynamic uniform buffers: their offsets out of the set (in binding order), the descriptors at offset 0
        uint32_t nd = 0, bind[MAX_BIND];
        for (int i = 0; i < n; i++) {
            if (w[i].descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) continue;
            uint32_t k = nd++;
            while (k > 0 && bind[k - 1] > w[i].dstBinding) { bind[k] = bind[k - 1]; if (dyn) dyn[k] = dyn[k - 1]; k--; }
            bind[k] = w[i].dstBinding;
            if (dyn) dyn[k] = (uint32_t)bi[i].offset;
            bi[i].offset = 0;
        }
        if (ndyn) *ndyn = nd;
    }
    if (p->push_set0 && set == 0) {
        if (ndyn) *ndyn = 0;
        if (n && cb) {
            static VkDevice pfn_dev;
            static PFN_vkCmdPushDescriptorSetKHR pfn_push;
            if (pfn_dev != g_vk.dev) {
                pfn_dev = g_vk.dev;
                pfn_push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(g_vk.dev, "vkCmdPushDescriptorSetKHR");
            }
            if (pfn_push) pfn_push(cb, bp, p->layout, 0, (uint32_t)n, w);
        }
        return VK_NULL_HANDLE;
    }
#ifdef __ANDROID__
    // Draws of one material in a row write the same set over and over (same buffers / offsets / views / samplers): a
    // set written this submission with the same contents (two independent 64-bit hashes of them) is bound again
    // instead of allocating and writing another - the descriptor writes were a good part of the driver's time per
    // draw. Sets live as long as the submission's pools. LARECOMP_NO_SET_CACHE=1: off.
    {
        static int off = -1;
        if (off < 0) off = getenv("LARECOMP_NO_SET_CACHE") != NULL;
        uint64_t h1 = (uint64_t)(uintptr_t)layout * 0x9E3779B97F4A7C15ull, h2 = (uint64_t)(uintptr_t)layout ^ 0xC2B2AE3D27D4EB4Full;
#define DS_MIX(v) do { uint64_t v_ = (uint64_t)(v); h1 = (h1 ^ v_) * 0x100000001B3ull; h1 ^= h1 >> 29; \
                       h2 = (h2 + v_) * 0xFF51AFD7ED558CCDull; h2 ^= h2 >> 33; } while (0)
        for (int i = 0; i < n; i++) {
            DS_MIX(w[i].dstBinding | (uint64_t)w[i].descriptorType << 32);
            if (w[i].pImageInfo) { DS_MIX((uintptr_t)w[i].pImageInfo->sampler); DS_MIX((uintptr_t)w[i].pImageInfo->imageView); DS_MIX(w[i].pImageInfo->imageLayout); }
            else { DS_MIX((uintptr_t)w[i].pBufferInfo->buffer); DS_MIX(w[i].pBufferInfo->offset); DS_MIX(w[i].pBufferInfo->range); }
        }
#undef DS_MIX
        static struct { uint64_t seq, h1, h2; VkDescriptorSet ds; } cache[4096];
        uint64_t seq = vk_pending_seq() ^ (desc_epoch << 40);
        uint32_t slot = (uint32_t)(h1 ^ (h1 >> 32)) & 4095;
        if (!off && cache[slot].seq == seq && cache[slot].h1 == h1 && cache[slot].h2 == h2) {
            prof_set_hits++;
            return cache[slot].ds;
        }
        prof_set_miss++;
        uint64_t tw_ = prof > 0 ? plat_now_ns() : 0;
        ds = vk_alloc_set(layout);
        for (int i = 0; i < n; i++) w[i].dstSet = ds;
        if (n) vkUpdateDescriptorSets(g_vk.dev, (uint32_t)n, w, 0, NULL);
        if (prof > 0) prof_dsw += plat_now_ns() - tw_;
        cache[slot].seq = seq, cache[slot].h1 = h1, cache[slot].h2 = h2, cache[slot].ds = ds;
        return ds;
    }
#else
    ds = vk_alloc_set(layout);
    for (int i = 0; i < n; i++) w[i].dstSet = ds;
    if (n) vkUpdateDescriptorSets(g_vk.dev, (uint32_t)n, w, 0, NULL);
    return ds;
#endif
}

// ================================================================== compute
typedef struct { Prog p; ShaderInfo *si; VkPipeline pipe; uint32_t local[3]; uint64_t code_addr; } CsProg;

static void build_compute(void *arg) {
    CsProg *cp = arg;
    size_t n = 0;
    uint32_t *spv = vk_glsl_to_spirv(cp->si->msl, STAGE_COMPUTE, "cs", &n);
    if (!spv) { build_mark_done(&cp->p.state, 2); return; }
    cp->p.nbinds = vk_reflect(spv, n, cp->p.binds, MAX_BIND);
    VkShaderModule m = vk_module(spv, n);
    cp->p.push_set0 = prog_can_push_set0(&cp->p);
    cp->p.layout = make_layout(&cp->p, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0);
    VkSpecializationMapEntry me[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    VkSpecializationInfo spec = {3, me, 12, cp->local};
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main",
                                                .pSpecializationInfo = &spec},
                                      .layout = cp->p.layout};
    VkResult r = vkCreateComputePipelines(g_vk.dev, g_vk.pcache, 1, &ci, NULL, &cp->pipe);
    atomic_fetch_add(&stat_compiles, 1);
    atomic_fetch_add(&cum_compiles, 1);
    build_mark_done(&cp->p.state, r == VK_SUCCESS ? 1 : 2);
    if (r != VK_SUCCESS || getenv("LARECOMP_LOG_CS_PIPELINES"))
        LOG("[compute] pipeline %llx: result %d, local %ux%ux%u, %zu SPIR-V words, %d bindings\n",
            (unsigned long long)cp->code_addr, r, cp->local[0], cp->local[1], cp->local[2], n, cp->p.nbinds);
    if (r != VK_SUCCESS && getenv("LARECOMP_SAVE_MSL")) {
        char path[1100];
        snprintf(path, sizeof path, "%s/build/glsl/%llx_cs.spv", rt_data_root(), (unsigned long long)cp->code_addr);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(spv, 4, n, f); fclose(f); }
    }
    vkDestroyShaderModule(g_vk.dev, m, NULL);
    free(spv);
}

static struct CsEnt { uint64_t addr; CsProg *cp; } g_cs_tab[256];  // compute programs by code address

static CsProg *compute_program(NvnProgram *np) {
    NvnShaderStage *ss = &np->stages[5];
    if (!ss->code_addr) return NULL;
    struct CsEnt *tab = g_cs_tab;
    int n = g_cs_n;
    for (int i = 0; i < n; i++) if (tab[i].addr == ss->code_addr) return tab[i].cp;
    CsProg *cp = calloc(1, sizeof *cp);
    cp->code_addr = ss->code_addr;
    if (n < 256) { tab[n].addr = ss->code_addr; tab[n].cp = cp; g_cs_n = n + 1; }
    pthread_mutex_lock(&translate_lock);  // (the translator's globals too: the translator thread sets them for graphics)
    maxwell_gmem_base = HEAP_BASE;
    maxwell_gmem_size = HEAP_MAX;
#ifdef __ANDROID__
    maxwell_no_int64 = !g_vk.shader_int64 || g_settings.shader_int32 || getenv("LARECOMP_VK_INT32") != NULL;
    maxwell_gmem_map_all = gcopy_mode || gwin_mode;
    maxwell_gmem_miss_log = gcopy_mode && !getenv("LARECOMP_NO_GMISS");
    if (getenv("LARECOMP_GMISS_STAGES"))  // (a test: which stages log misses - 1 vertex, 2 fragment, 32 compute)
        maxwell_gmem_miss_stages = (unsigned)strtoul(getenv("LARECOMP_GMISS_STAGES"), NULL, 0);
    maxwell_brx_window = !getenv("LARECOMP_BRX_ALL_LABELS");
    maxwell_static_stacks = !getenv("LARECOMP_DYN_STACKS");
    maxwell_structured = structure_on();
    maxwell_struct_skips = !getenv("LARECOMP_NO_STRUCT_SKIPS");
    maxwell_no_switch = qcom_no_switch();
    maxwell_no_local_struct = qcom_no_switch() && !getenv("LARECOMP_QCOM_LOCAL");
    maxwell_native_half = !getenv("LARECOMP_BITWISE_HALF");
    maxwell_vs_native_half = false;
    maxwell_fp16_half = false;
    maxwell_fast_minmax = !getenv("LARECOMP_SAFE_MATH");
#endif
    ShaderKey k = {0};
    k.glsl = 1;
#ifdef __ANDROID__
    {   // Keep the cached binary lookup for graphics and Turnip; Qualcomm rejects it in large compute shaders.
        extern bool vk_driver_is_qualcomm(void);
        k.gmem_linear_lookup = vk_driver_is_qualcomm();
    }
#endif
    cp->si = maxwell_translate((const uint8_t *)(uintptr_t)ss->code_addr, ss->const_offset ? ss->const_offset : 0x10000, STAGE_COMPUTE, &k);
    pthread_mutex_unlock(&translate_lock);
    cp->p.vi = cp->si;
    if (!cp->si->msl) {
        LOG("[compute] translate failed: %s (code %llx)\n", cp->si->error, (unsigned long long)ss->code_addr);
        atomic_store(&cp->p.state, 2);
        return cp;
    }
    for (int i = 0; i < 3; i++) {
        cp->local[i] = ss->control ? *(const uint32_t *)(ss->control + 0x748 + 4 * i) : 1;
        if (!cp->local[i]) cp->local[i] = 1;
    }
    save_glsl(cp->si->msl, ss->code_addr, "cs");
    atomic_fetch_add(&stat_compiles_pending, 1);
    run_job(build_compute, cp);
    return cp;
}

static void dispatch_compute(uint32_t gx, uint32_t gy, uint32_t gz) {
    snap_reason = "compute"; snapshots_invalidate(NULL);
    if (!st.program || !gx || !gy || !gz) return;
    {   extern uint64_t nvn_watch_texaddr(void);
        uint64_t wa = nvn_watch_texaddr();
        for (int i = 0; wa && i < 16; i++)
            if (st.sbuf[5][i].addr <= wa && wa < st.sbuf[5][i].addr + st.sbuf[5][i].size)
                LOG("[watch] frame %llu: dispatch %ux%ux%u cs %llx, storage buffer %d %llx+%llx\n", (unsigned long long)renderer_present_count(),
                    gx, gy, gz, (unsigned long long)st.program->stages[5].code_addr, i, (unsigned long long)st.sbuf[5][i].addr,
                    (unsigned long long)st.sbuf[5][i].size);
    }
    CsProg *cp = compute_program(st.program);
    if (!cp || atomic_load(&cp->p.state) != 1) { stat_skipped++; return; }
    {   // LARECOMP_SKIP_CS=<code address hex>[,...] (debug): skip those compute shaders' dispatches, to see what they do;
        // "store": every one that stores to global memory
        static uint64_t skip[16];
        static int nskip = -1, skip_store;
        if (nskip < 0) {
            nskip = 0;
            const char *e = getenv("LARECOMP_SKIP_CS");
            if (e && !strcmp(e, "store")) skip_store = 1;
            else
                for (; e && *e && nskip < 16; e += *e == ',') skip[nskip++] = strtoull(e, (char **)&e, 16);
        }
        if (skip_store && cp->si->uses_gmem_store) { stat_skipped++; return; }
        for (int i = 0; i < nskip; i++)
            if (st.program->stages[5].code_addr == skip[i]) { stat_skipped++; return; }
    }
    if (cp->si->uses_gmem && getenv("LARECOMP_LOG_CS_SBUF")) {  // (debug) the storage buffers bound to gmem dispatches
        static uint64_t seen_cs[16];
        static int seen_n[16];
        int k = 0;
        while (k < 15 && seen_cs[k] && seen_cs[k] != st.program->stages[5].code_addr) k++;
        seen_cs[k] = st.program->stages[5].code_addr;
        if (seen_n[k]++ < 24) {
            LOG("[cs] %llx %ux%ux%u:", (unsigned long long)st.program->stages[5].code_addr, gx, gy, gz);
            for (int i = 0; i < 16; i++)
                if (st.sbuf[5][i].addr) LOG(" sb%d %llx+%llx", i, (unsigned long long)st.sbuf[5][i].addr, (unsigned long long)st.sbuf[5][i].size);
            LOG("\n");
        }
    }
    vk_end_pass();
#ifdef __ANDROID__
    vk_bc_shadows_resolve(NULL, NULL, NULL, 0);  // (BC textures drawn into: decoded before anything outside a pass reads them)
#endif
    VkCommandBuffer cb = vk_cmd();
    bool chained = dchain && cb == dchain_cb && dchain_ok();
    if (chained) stat_dchained++;
    else vk_full_barrier(cb);
    dchain = false;
    dchain_after = false;
    gp_mark(cb, "dispatch %ux%ux%u (local %ux%ux%u) cs %llx gmem %d", gx, gy, gz, cp->local[0], cp->local[1], cp->local[2],
            (unsigned long long)st.program->stages[5].code_addr, cp->si->uses_gmem);
    dl_note("dispatch %ux%ux%u cs %llx gmem %d", gx, gy, gz, (unsigned long long)st.program->stages[5].code_addr, cp->si->uses_gmem);
    nfeedback = 0;
    if (ct_on()) {
        LOG("[ct] dispatch cs %llx %ux%ux%u | tex", (unsigned long long)st.program->stages[5].code_addr, gx, gy, gz);
        for (int i = 0; i < cp->si->ntex; i++) {
            NvnTexture *t = shader_texture_object(5, &cp->si->tex[i]);
            if (t) LOG(" %s%p/%#x", cp->si->tex[i].is_image ? "I:" : "", (void *)t, t->format);
        }
        LOG("\n");
    }
#ifdef __ANDROID__
    if (gcopy_mode && cp->si->uses_gmem_map) gcopy_prepare(1u << 5, cp->si->uses_gmem_store);
    else
#endif
    if (cp->si->uses_gmem_map) gfast_prepare(cb);
    VkDescriptorSet ds = stage_set(cb, VK_PIPELINE_BIND_POINT_COMPUTE, &cp->p, cp->p.set_layout[0], 0, 5, cp->si, NULL, NULL, gx, gy, gz, NULL, NULL, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipe);
    if (!cp->p.push_set0)
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp->p.layout, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cb, gx, gy, gz);
    vk_mark_cb_dirty(cb);
    if (cp->si->uses_gmem_map && cp->si->uses_gmem_store) gfast_finish(cb);
    if (cp->si->uses_gmem_store) vc_mark_sbufs(5), note_gmem_store(5);
    stat_dispatches++;
#ifdef __ANDROID__
    dchain = !gcopy_mode && !gfast_n;  // (a copy mode's ranges go through gfast_buf: those keep their barriers)
#endif
    dchain_cb = cb;
}

// ================================================================== draws
static void debug_draw(Prog *pr, CmdRec *r, bool indexed);
static void ryza_forensic_inspect_draw(Prog *pr, const PipeKey *pk, CmdRec *r, bool use_index, uint32_t count, uint32_t icount, uint32_t itype, uint64_t iaddr, int32_t base_vertex);

// Quads / fans / polygons as a 32-bit triangle index list.
static uint32_t *expand_indices(uint32_t mode, uint32_t count, const void *indices, int itype, uint32_t first, uint32_t *out_count) {
    uint32_t tris = mode == 7 ? count / 4 * 2 : count >= 3 ? count - 2 : 0;
    uint32_t *out = malloc(tris * 3 * 4 + 4);
    uint32_t n = 0;
#define IDX(i) (indices ? (itype == 0 ? ((const uint8_t *)indices)[i] : itype == 1 ? ((const uint16_t *)indices)[i] : ((const uint32_t *)indices)[i]) : first + (i))
    if (mode == 7) {
        for (uint32_t q = 0; q + 3 < count; q += 4) {
            out[n++] = IDX(q); out[n++] = IDX(q + 1); out[n++] = IDX(q + 2);
            out[n++] = IDX(q); out[n++] = IDX(q + 2); out[n++] = IDX(q + 3);
        }
    } else {
        for (uint32_t i = 1; i + 1 < count; i++) { out[n++] = IDX(0); out[n++] = IDX(i); out[n++] = IDX(i + 1); }
    }
#undef IDX
    *out_count = n;
    return out;
}

static bool topology(uint32_t mode, VkPrimitiveTopology *t, uint8_t *cls) {
    switch (mode) {
    case 0: *t = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; *cls = 0; return true;
    case 1: *t = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; *cls = 1; return true;
    case 3: *t = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; *cls = 1; return true;
    case 4: *t = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; *cls = 2; return true;
    case 5: *t = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; *cls = 2; return true;
    default: *t = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; *cls = 2; return false;
    }
}

static void draw_(CmdRec *r, bool indexed);
// (diagnosis: dark frames) the first skipped draws into a large target - which passes still skip while their shaders
// build: their target's size and whether it has depth
static void skip_note(const char *what) {
    static int n;
    NvnTexture *t = st.rt.ncolor ? st.rt.color[0] : st.rt.depth;
    if (!t || t->width < 640 || n >= 40) return;
    n++;
    LOG("[vk] frame %llu: a draw into %ux%u%s skipped (%s still building)\n", (unsigned long long)renderer_present_count(),
        t->width, t->height, st.rt.depth ? " with depth" : "", what);
}
// (debugging, from SavageWindRecomp's SAVAGEWIND_DEBUG_PICK, MIT) LARECOMP_DEBUG_PICK=<x>,<y>[;<x>,<y>...] (up to 4
// points, in the game's 1600x900 coordinates): in a debug frame each draw copies those pixels of its target afterwards
// (ending its pass), and vk_pick_report logs per point the draws that changed it ("[pick]": the last one is what the
// frame shows there). LARECOMP_DEBUG_PICK_RT=<i>: each pass's target i instead of the first (a G-buffer's other ones).
typedef struct { uint64_t vs, fs, hash; void *img; uint32_t w, h, fmt, no; } PickRec;
static struct { VkBuffer buf; VmaAllocation mem; uint8_t *ptr; int n, npt, on, rt; int pt[4][2]; uint32_t draws; PickRec rec[4096]; } pick = {.on = -1};

static void pick_after_draw(void) {
    char file_pts[256] = "";
    if (pick.draws == 0) {  // (each debug frame: build/pick.txt, when there, in place of the variable - points picked
        FILE *f = fopen("build/pick.txt", "rb");  //  from a screenshot without starting again; adb can write build/)
        if (f) {
            file_pts[fread(file_pts, 1, sizeof file_pts - 1, f)] = 0;
            fclose(f);
            pick.on = -1, pick.npt = 0;
        }
    }
    if (pick.on < 0) {
        pick.on = 0;
        for (const char *e = file_pts[0] ? file_pts : getenv("LARECOMP_DEBUG_PICK"); e && *e && pick.npt < 4;) {
            if (sscanf(e, "%d,%d", &pick.pt[pick.npt][0], &pick.pt[pick.npt][1]) != 2) break;
            pick.npt++;
            e = strchr(e, ';');
            if (e) e++;
        }
        pick.on = pick.npt > 0;
        const char *rt = file_pts[0] ? strstr(file_pts, "rt=") : NULL;  // (pick.txt: "rt=<i>" anywhere after the points)
        rt = rt ? rt + 3 : getenv("LARECOMP_DEBUG_PICK_RT");
        pick.rt = rt ? atoi(rt) : 0;
        if (pick.rt < 0 || pick.rt > 7) pick.rt = 0;
    }
    pick.draws++;
    const int t = pick.rt;
    if (!pick.on || st.rt.ncolor <= t || !st.rt.color[t] || !st.rt.color[t]->backend || pick.n >= 4096) return;
    TexBackend *b = st.rt.color[t]->backend;
    if ((b->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT) || b->samples > 1 || b->width < 64) return;
    if (!pick.buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 4096 * 4 * 16, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                      .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
        VmaAllocationInfo info;
        VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &pick.buf, &pick.mem, &info));
        pick.ptr = info.pMappedData;
    }
    uint32_t layer = st.rt.has_cview[t] && (st.rt.cview[t].setmask & 2) ? st.rt.cview[t].min_layer : 0;
    uint32_t level = st.rt.has_cview[t] && (st.rt.cview[t].setmask & 1) ? st.rt.cview[t].base_level : 0;
    if (level >= b->levels || layer >= b->layers) return;
    vk_end_pass();
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    for (int k = 0; k < pick.npt; k++) {
        uint32_t x = (uint32_t)pick.pt[k][0] * b->width / 1600 >> level, y = (uint32_t)pick.pt[k][1] * b->height / 900 >> level;
        memset(pick.ptr + ((size_t)pick.n * 4 + k) * 16, 0, 16);
        if (x >= level_extent(b->width, level) || y >= level_extent(b->height, level)) continue;
        VkBufferImageCopy c = {.bufferOffset = ((VkDeviceSize)pick.n * 4 + k) * 16,
                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1},
                               .imageOffset = {(int32_t)x, (int32_t)y, 0}, .imageExtent = {1, 1, 1}};
        vkCmdCopyImageToBuffer(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, pick.buf, 1, &c);
    }
    PickRec *pr = &pick.rec[pick.n++];
    NvnShaderStage *vss_p = st_stage(0);
    NvnShaderStage *fss_p = st_stage(1);
    pr->vs = vss_p ? vss_p->code_addr : 0;
    pr->fs = fss_p ? fss_p->code_addr : 0;
    pr->hash = g_cur_fs_hash;
    pr->img = (void *)b->image;
    pr->w = b->width; pr->h = b->height; pr->fmt = st.rt.color[t]->format; pr->no = pick.draws;
}

void vk_pick_report(void) {
    if (!pick.n) return;
    renderer_flush();
    for (int k = 0; k < pick.npt; k++) {
        LOG("[pick] point %d (%d,%d of 1600x900): draws that changed it\n", k, pick.pt[k][0], pick.pt[k][1]);
        for (int i = 0; i < pick.n; i++) {
            const uint8_t *v = pick.ptr + ((size_t)i * 4 + k) * 16;
            int j = i - 1;  // the previous draw into the same image
            while (j >= 0 && pick.rec[j].img != pick.rec[i].img) j--;
            if (j >= 0 && !memcmp(v, pick.ptr + ((size_t)j * 4 + k) * 16, 16)) continue;
            const uint32_t *u = (const uint32_t *)v;
            LOG("[pick]   draw %u fs %llx hash %016llx vs %llx | target %ux%u f%#x [%p] | %08x %08x %08x %08x\n", pick.rec[i].no,
                (unsigned long long)pick.rec[i].fs, (unsigned long long)pick.rec[i].hash, (unsigned long long)pick.rec[i].vs,
                pick.rec[i].w, pick.rec[i].h, pick.rec[i].fmt, pick.rec[i].img, u[0], u[1], u[2], u[3]);
        }
    }
    pick.n = 0;
    pick.draws = 0;
}

static void draw(CmdRec *r, bool indexed) {
    PROF_T0();
    draw_(r, indexed);
    PROF_ADD(prof_draw);
    if (prof) cum_draw_prep += SDL_GetTicksNS() - prof_t0_;
}
static bool is_shadow_depth_rt(NvnTexture *t) {
    if (!t || !renderer_format_is_depth(t->format)) return false;
    if (vk_texture_scale_group(t) == RS_SHADOW) return true;
    if (t->width < 512 || t->height < 256) return false;
    float a = (float)t->width / (float)t->height;
    return (a < 1.74f || a > 1.81f);  // exclude 16:9 RS_SCENE depth pre-passes
}

static uint64_t prof_tp_;
static void draw_(CmdRec *r, bool indexed) {
    if (prof) prof_tp_ = SDL_GetTicksNS();
    NvnProgram *vnp = st_program(0);
    NvnProgram *fnp = st_program(1);
    NvnShaderStage *vss = vnp ? &vnp->stages[0] : NULL;
    NvnShaderStage *fss = fnp ? &fnp->stages[1] : NULL;
    if (!vnp || !fnp || !vss || !fss || !vss->code_addr || !fss->code_addr) {
        static int skip_log = 0;
        if (skip_log++ < 10 || skip_log % 1000 == 0) {
            LOG("[vk] draw skip #%d: vnp=%p (mask=%x, vs=%llx) fnp=%p (mask=%x, fs=%llx)\n",
                skip_log, (void *)vnp, vnp ? vnp->stage_mask : 0, vss ? (unsigned long long)vss->code_addr : 0,
                (void *)fnp, fnp ? fnp->stage_mask : 0, fss ? (unsigned long long)fss->code_addr : 0);
        }
        stat_skipped++;
        return;
    }
    // mhrise-recomp Executor::draw / shadow_pass: Skip depth-only shadow map draw calls when shadows are off
    if (st.rt.ncolor == 0 && st.rt.depth && (g_settings.shadow_scale <= 0.05f || getenv("LARECOMP_NO_SHADOW") || getenv("LARECOMP_NO_SHADOWS")) && is_shadow_depth_rt(st.rt.depth)) {
        stat_skipped++;
        return;
    }
    ShaderKey vkey = {0}, fkey = {0};
    vkey.glsl = fkey.glsl = 1;
    vkey.flip_y = fkey.flip_y = nvn_window_origin() == 0;
    vkey.depth_minus_one = nvn_depth_mode() == 0;
    for (int i = 0; i < st.nattrib && i < 32; i++) vkey.attr_kind[i] = (uint8_t)attr_kind(st.attrib[i] & 0xFF);
    for (int i = 0; i < st.rt.ncolor; i++) if (st.rt.color[i]) fkey.rt_kind[i] = (uint8_t)rt_kind(rt_format(i));
#ifdef __ANDROID__
    {
        static int early_z = -1;
        if (early_z < 0) early_z = !getenv("LARECOMP_NO_EARLY_Z");
        if (maxwell_gmem_miss_log)  // (copy mode: early depth tests for the shaders that log misses - ShaderKey)
            fkey.no_ds_write = !st.rt.depth || !((st.ds[0] && st.ds[1]) || (st.ds[3] && ((st.stencil_mask[0] | st.stencil_mask[1]) & 0xFF)));
        else if (early_z && st.rt.depth && st.ds[0] && !st.ds[1] &&
                 !(st.ds[3] && ((st.stencil_mask[0] | st.stencil_mask[1]) & 0xFF)))
            fkey.no_ds_write = true;
    }
    {
        static int env_no_shadow = -1, env_no_shadow_bypass = -1;
        if (env_no_shadow < 0) {
            env_no_shadow = (getenv("LARECOMP_NO_SHADOW") || getenv("LARECOMP_NO_SHADOWS")) ? 1 : 0;
            env_no_shadow_bypass = getenv("LARECOMP_NO_SHADOW_SHADER_BYPASS") != NULL ? 1 : 0;
        }
        if (!env_no_shadow_bypass && (g_settings.shadow_scale <= 0.05f || env_no_shadow))
            fkey.no_shadow = true;
    }
#endif
    Prog *pr = get_program(vnp, fnp, &vkey, &fkey);
    bool keep = false;  // (a target built once and kept: wait for the shader and pipeline - wait_built)
    {   // (the same targets as the previous draw, same frame: their answer again - reading 6 texture objects a draw
        // showed up)
        static NvnTexture *kc[8], *kd;
        static int kn = -1;
        static bool kkeep;
        static uint64_t kframe = ~0ull;
        uint64_t frame = renderer_present_count();
        if (kn != st.rt.ncolor || memcmp(kc, st.rt.color, sizeof kc) || kd != st.rt.depth || kframe != frame) {
            kn = st.rt.ncolor;
            memcpy(kc, st.rt.color, sizeof kc);
            kd = st.rt.depth;
            kframe = frame;
#ifdef __ANDROID__
            // mhrise-arch v2: when async_shaders is enabled, skip uncompiled non-persistent graphics draws for 1-2 frames
            // instead of blocking vk-render on wait_built() (only truly persistent multi-level/cubemap/3D targets wait).
            bool async_skip = (g_settings.async_shaders != 0);
#else
            bool async_skip = false;
#endif
            kkeep = !async_skip && !st.rt.depth && st.rt.ncolor && wait_no_depth();
            for (int i = 0; i < st.rt.ncolor; i++) {  // (every target: rt_one_off records each one's frame)
                bool once = rt_one_off(st.rt.color[i], frame);
                kkeep |= rt_is_persistent(st.rt.color[i]) | (!async_skip && once && !st.rt.depth);
            }
        }
        keep = kkeep;
    }
    if (pr && keep) wait_built(&pr->state);
    if (!pr || atomic_load(&pr->state) != 1) { stat_skipped++; skip_note("shader"); return; }
    if (!pr->prewarmed) {
        pr->prewarmed = true;
        vk_prewarm_prog_pipelines(pr);
    }
    {   // fragment-shader hash: interior backdrop detection (widescreen), skip lists, item twinkle (renderer.m)
        static uint64_t last_fs, last_hash;
        uint64_t fs = fss->code_addr;
        if (fs != last_fs) {
            last_fs = fs;
#ifdef __ANDROID__
            // (memoized per shader address, checked against a copy of its bytes: the byte-serial hash on every
            // fragment-shader change was ~40% of draw_)
            // (1024 slots: BOTW draws a few hundred fragment shaders a frame, and 64 kept colliding)
            static struct { uint64_t addr, hash; uint8_t code[0x200]; } fsh[1024];
            const void *code = (const void *)(uintptr_t)(fs + 0x30);
            unsigned i = (unsigned)((fs * 0x9E3779B97F4A7C15ull) >> 54);
            if (!fs || !ryza_guest_readable(fs + 0x30, 0x200)) last_hash = 0;
            else if (fsh[i].addr == fs && !memcmp(fsh[i].code, code, 0x200)) last_hash = fsh[i].hash;
            else {
                last_hash = hmix(1469598103934665603ull, code, 0x200);
                fsh[i].addr = fs, fsh[i].hash = last_hash;
                memcpy(fsh[i].code, code, 0x200);
            }
#else
            last_hash = (fs && ryza_guest_readable(fs + 0x30, 0x200)) ? hmix(1469598103934665603ull, (const void *)(uintptr_t)(fs + 0x30), 0x200) : 0;
#endif
        }
        static uint64_t skip[128];  // (bisecting a frame's shaders: many at once)
        static int nskip = -1;
        if (nskip < 0) {
            nskip = 0;
            for (const char *p = getenv("LARECOMP_SKIP_FSHASH"); p && *p && nskip < 128;) {
                skip[nskip++] = strtoull(p, (char **)&p, 16);
                while (*p == ',' || *p == '+') p++;
            }
        }
        for (int i = 0; i < nskip; i++) if (last_hash == skip[i]) { stat_skipped++; return; }
        {   // LARECOMP_SKIPVS=1 (diagnosis): build/skipvs.txt lists vertex shader code addresses ("3da039b00,3da258600";
            // empty: none) whose draws are skipped - re-read twice a second, so a draw can be found by toggling it while
            // the game runs
            static uint64_t vskip[32], vskip_frame = ~0ull;
            static int nvskip, vskip_on = -1;
            if (vskip_on < 0) vskip_on = getenv("LARECOMP_SKIPVS") != NULL;
            if (vskip_on) {
                uint64_t now = renderer_present_count();
                if (now / 15 != vskip_frame) {
                vskip_frame = now / 15;
                char buf[512] = "";
                FILE *f = fopen("build/skipvs.txt", "rb");
                if (f) { buf[fread(buf, 1, sizeof buf - 1, f)] = 0; fclose(f); }
                int n = 0;
                for (const char *p = buf; *p && n < 32;) {
                    while (*p && !isxdigit((unsigned char)*p)) p++;
                    if (!*p) break;
                    vskip[n++] = strtoull(p, (char **)&p, 16);
                }
                if (n != nvskip) LOG("[vk] skipvs: %d vertex shaders skipped\n", n);
                nvskip = n;
                }
            }
            for (int i = 0; i < nvskip; i++)
                if (vss->code_addr == vskip[i]) { stat_skipped++; return; }
        }
        {   // LARECOMP_LOG_FS_VB=<fs hash>:<stream> (diagnosis): that vertex stream's first 4 floats for the first draw of
            // that fragment shader each frame, as the draw reads them (beside LARECOMP_LOG_FS_CB: a per-instance
            // value and a constant that should change in the same frame)
            static uint64_t want = ~0ull, last_frame = ~0ull;
            static int ws;
            if (want == ~0ull) {
                const char *e = getenv("LARECOMP_LOG_FS_VB");
                unsigned long long h;
                want = e && sscanf(e, "%llx:%d", &h, &ws) == 2 ? h : 0;
            }
            if (want && last_hash == want && renderer_present_count() != last_frame && ws >= 0 && ws < 16 &&
                st.vbuf[ws].addr && st.vbuf[ws].size >= 16) {
                last_frame = renderer_present_count();
                const float *v = (const float *)(uintptr_t)st.vbuf[ws].addr;
                LOG("[fsvb] frame %llu stream %d %llx: %g %g %g %g\n", (unsigned long long)last_frame, ws,
                    (unsigned long long)st.vbuf[ws].addr, v[0], v[1], v[2], v[3]);
            }
        }
        if (g_debug_frame && getenv("LARECOMP_LOG_FSHASH")) LOG("[fshash] fs=%llx hash %016llx\n", (unsigned long long)fs, (unsigned long long)last_hash);
        {   // LARECOMP_COUNT_FS=<fs hash> (diagnosis): that fragment shader's draws a frame, logged when the count changes
            // (#168: do the ground's leaves stop being drawn, or get drawn somewhere else?)
            static uint64_t want = ~0ull, frame = ~0ull;
            static unsigned n, last_n = ~0u;
            if (want == ~0ull) want = getenv("LARECOMP_COUNT_FS") ? strtoull(getenv("LARECOMP_COUNT_FS"), NULL, 16) : 0;
            if (want) {
                uint64_t f = renderer_present_count();
                if (f != frame) {
                    if (n != last_n) LOG("[fscount] frame %llu: %u draws\n", (unsigned long long)frame, n);
                    last_n = n, n = 0, frame = f;
                }
                if (last_hash == want) n++;
            }
        }
        g_cur_fs_hash = last_hash;
        {   // Widescreen: a menu's layout pane that shows a picture of the world (the blurred world behind the pause
            // menu: a copy of the scene, a target widened to the window's shape) widens with it - drawn in the middle
            // 16:9 part, its sides were black
            extern bool widescreen_ui_centred(void);
            g_wide_backdrop = false;
            NvnTexture *rt = st.rt.ncolor ? st.rt.color[0] : NULL, *t;
            float sx, sy;
            if (widescreen_ui_centred() && rt && vk_texture_scale_group(rt) == RS_OUT && pr->fi && pr->fi->ntex &&
                (t = shader_texture_object(1, &pr->fi->tex[0])) && t->target == 1) {
                renderer_texture_scale(t, &sx, &sy);
                g_wide_backdrop = sx > sy * 1.01f;
            }
            // A menu layout's pane or text, clipped to the 16:9 screen's part (scissor_rect): the pages slide in and out
            // past its sides when the menu turns to another (Inventory, System), and on the wide screen those sides
            // showed them (2026-10-28) - not the panes as wide as the layout (the bars across the top and bottom, the
            // dimming) nor the pictures of the widened world (the blurred world, the 3D Link) where they sit centred -
            // the page layer slides off the middle with the page (its next page showed past the screen's side)
            g_off_layout = false;
            const Range *u = &st.ubuf[0][0];
            if (widescreen_ui_centred() && rt && vk_texture_scale_group(rt) == RS_OUT && u->addr && u->size >= 64) {
                // (text: one matrix, its constants shorter than a pane's - the labels, not clipped, slid past the sides)
                const float *f = (const float *)(uintptr_t)u->addr;
                bool layout = f[12] == 0 && f[13] == 0 && f[14] == -1.0f;
                bool picture = g_wide_backdrop && u->size >= 0x230 && fabsf(f[19]) < 1.0f;
                g_off_layout = layout && (f[15] > 1.0f || (f[15] == 0 && u->size >= 0x230 && !picture && !full_width_window(f)));
            }
            {   // LARECOMP_LOG_MENUCLIP=1 (diagnosis): the layout draws of the frames where a pane sits past the 16:9 sides
                static int on = -1;
                if (on < 0) on = getenv("LARECOMP_LOG_MENUCLIP") != NULL;
                const float *f = u->addr && u->size >= 0x230 ? (const float *)(uintptr_t)u->addr : NULL;
                extern bool framepace_in_menu(void);
                if (on && rt && f && f[12] == 0 && f[13] == 0 && f[14] == -1.0f && (fabsf(f[19]) > 500.0f || f[15] > 1.0f)) {
                    static uint64_t fr;
                    static int n;
                    if (fr != renderer_present_count()) fr = renderer_present_count(), n = 0;
                    if (n++ < 40)
                        LOG("[mclip] frame %llu fs %016llx rt %ux%u group %d x %.1f w15 %.2f off %d menu %d wide %d\n",
                            (unsigned long long)fr, (unsigned long long)last_hash, rt->width, rt->height,
                            (int)vk_texture_scale_group(rt), f[19], f[15], g_off_layout, framepace_in_menu(), g_wide_backdrop);
                }
            }
        }
        {   // LARECOMP_LOG_FSHASH_FROM=<frame>: each fragment shader drawn from that frame on, once (with its target)
            static long from = -2;
            if (from == -2) from = getenv("LARECOMP_LOG_FSHASH_FROM") ? atol(getenv("LARECOMP_LOG_FSHASH_FROM")) : -1;
            if (from >= 0 && (long)renderer_present_count() >= from) {
                static uint64_t seen[512];
                static int nseen;
                bool f = false;
                for (int i = 0; i < nseen; i++) f |= seen[i] == last_hash;
                if (!f && nseen < 512) {
                    seen[nseen++] = last_hash;
                    NvnTexture *t0 = st.rt.ncolor ? st.rt.color[0] : NULL;
                    LOG("[fsnew] frame %llu fs %016llx code %llx vs %llx rt %d %ux%u depth %d poly %02x%02x\n",
                        (unsigned long long)renderer_present_count(), (unsigned long long)last_hash, (unsigned long long)fs,
                        (unsigned long long)st.program->stages[0].code_addr, st.rt.ncolor, t0 ? t0->width : 0, t0 ? t0->height : 0,
                        st.rt.depth != NULL, st.poly[0], st.poly[1]);
                }
            }
        }
        {   // (LARECOMP_WATCH_TEXADDR + LARECOMP_WATCH_DRAWS=1) each draw into that memory: its vertex constants (bank 3),
            // vertices, view and scissor - where its quad lands
            extern uint64_t nvn_watch_texaddr(void);
            static int wd = -1;
            if (wd < 0) wd = getenv("LARECOMP_WATCH_DRAWS") != NULL;
            NvnTexture *w0 = st.rt.ncolor ? st.rt.color[0] : NULL;
            uint64_t wa = wd ? nvn_watch_texaddr() : 0;
            if (wa && w0 && w0->addr <= wa && wa < w0->addr + tegra_total_size(&w0->layout)) {
                static int nw;
                bool lv0 = !(st.rt.has_cview[0] && st.rt.cview[0].base_level);
                if ((lv0 || getenv("LARECOMP_WATCH_DRAWS_ALL")) && nw++ < 3000) {
                    const float *u = st.ubuf[0][0].addr ? (const float *)(uintptr_t)st.ubuf[0][0].addr : NULL;
                    const float *v = st.vbuf[0].addr ? (const float *)(uintptr_t)st.vbuf[0].addr : NULL;
                    LOG("[wdraw] frame %llu layer %u level %u fs %016llx vp %.0f %.0f %.0f %.0f sc %d %d %d %d | cb3:",
                        (unsigned long long)renderer_present_count(), st.rt.has_cview[0] ? st.rt.cview[0].min_layer : 0,
                        st.rt.has_cview[0] ? st.rt.cview[0].base_level : 0, (unsigned long long)last_hash, st.viewport[0][0],
                        st.viewport[0][1], st.viewport[0][2], st.viewport[0][3], st.scissor[0][0], st.scissor[0][1], st.scissor[0][2],
                        st.scissor[0][3]);
                    LOG(" | ds %02x%02x%02x blend %#x chmask %08x poly %02x%02x depth %s", st.ds[0], st.ds[1], st.ds[2], st.color_state[0],
                        st.channel_mask, st.poly[0], st.poly[1], st.rt.depth ? "yes" : "no");
                    for (int k = 0; u && k < 20; k++) LOG(" %.5g", u[k]);
                    LOG(" | vb:");
                    for (int k = 0; v && k < 16; k++) LOG(" %.4g", v[k]);
                    for (int k = 0; k < pr->fi->ntex && k < 4; k++) {
                        NvnTexture *tt = shader_texture_object(1, &pr->fi->tex[k]);
                        if (tt) LOG(" | ftex%d %ux%ux%u f%#x lv %u @%llx%s", k, tt->width, tt->height, tt->layout.layers, tt->format, tt->levels,
                                    (unsigned long long)tt->addr, tt == w0 ? " (the target)" : "");
                        uint64_t sh = shader_texture_handle(1, &pr->fi->tex[k]);
                        uint32_t tsc = (uint32_t)(sh >> 20) & 0xFFF;
                        if (st.spool && tsc < (uint32_t)st.spool->count) {
                            const NvnSamplerDesc *sd = &((const NvnSamplerDesc *)st.spool->entries)[tsc];
                            LOG(" smp %u wrap %u %u min %u lod %.1f..%.1f", tsc, sd->wrap[0], sd->wrap[1], sd->min_filter, sd->lod_min, sd->lod_max);
                        }
                    }
                    LOG("\n");
                }
            }
        }
        extern void widescreen_backdrop_seen(uint64_t hash);
        if (last_hash) widescreen_backdrop_seen(last_hash);
        extern void widescreen_scene_ubo(const float *u, uint64_t size);  // (the camera's view-projection)
        if (st.ubuf[0][5].addr) widescreen_scene_ubo((const float *)(uintptr_t)st.ubuf[0][5].addr, st.ubuf[0][5].size);
    }
    if (g_debug_frame) debug_draw(pr, r, indexed);
    {   // LARECOMP_LOG_RT=<w>x<h>[:<fmt hex>][+<w>x<h>[:<fmt>]...][,<max>[,<from frame>]]: draws into one color target of
        // those guest sizes (and formats), described as in a debug frame, with the frame number (the pause menu's
        // capture of the world and its blur)
        static int nsz = -1, lw[4], lh[4], lf[4], left;
        static long from;
        if (nsz < 0) {
            nsz = 0;
            const char *e = getenv("LARECOMP_LOG_RT");
            while (e && nsz < 4 && sscanf(e, "%dx%d", &lw[nsz], &lh[nsz]) == 2) {
                const char *colon = strchr(e, ':'), *end = strpbrk(e, "+,");
                lf[nsz] = colon && (!end || colon < end) ? (int)strtol(colon + 1, NULL, 16) : -1;
                nsz++;
                const char *plus = strchr(e, '+'), *comma = strchr(e, ',');
                if (!plus || (comma && comma < plus)) break;
                e = plus + 1;
            }
            const char *comma = e ? strchr(e, ',') : NULL;
            if (comma) sscanf(comma + 1, "%d,%ld", &left, &from);
            if (left <= 0) left = 40;
        }
        bool match = false;
        for (int k = 0; k < nsz && st.rt.ncolor == 1 && st.rt.color[0]; k++)
            match |= (int)st.rt.color[0]->width == lw[k] && (int)st.rt.color[0]->height == lh[k] &&
                     (lf[k] < 0 || (int)st.rt.color[0]->format == lf[k]);
        match &= (long)renderer_present_count() >= from;
        static int rt3d = -1;  // (LARECOMP_LOG_RT3D=1: draws into 3D targets too - colour LUTs rendered slice by slice)
        if (rt3d < 0) rt3d = getenv("LARECOMP_LOG_RT3D") != NULL;
        if (rt3d && st.rt.ncolor >= 1 && st.rt.color[0] && st.rt.color[0]->target == 2) match = true;
        if (match && left > 0 && !g_debug_frame) {
            left--;
            LOG("[logrt] frame %llu fs hash %016llx:\n", (unsigned long long)renderer_present_count(), (unsigned long long)g_cur_fs_hash);
            debug_draw(pr, r, indexed);
        }
    }
    {   // LARECOMP_LOG_UI=<frame>: that frame's 2D-layout draws (nn::ui2d: projection in cb3[0..3], the pane's matrix in
        // cb3[4..6], its quad in cb3[33]) - where each pane is
        static long at = -2;
        if (at == -2) at = getenv("LARECOMP_LOG_UI") ? atol(getenv("LARECOMP_LOG_UI")) : -1;
        const Range *u = &st.ubuf[0][0];
        if (at >= 0 && (long)renderer_present_count() == at && u->addr && u->size >= 80) {
            const float *f = (const float *)(uintptr_t)u->addr;
            if (getenv("LARECOMP_LOG_UI_ALL") && st.rt.ncolor && st.rt.color[0] && st.rt.color[0]->width == 1920)
                LOG("[ui-all] fs %016llx vs %llx cb3 size %#llx: %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f\n",
                    (unsigned long long)g_cur_fs_hash, (unsigned long long)st.program->stages[0].code_addr, (unsigned long long)u->size,
                    f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15], f[16], f[17],
                    f[18], f[19]);
            if (u->size >= 0x230 && f[12] == 0 && f[13] == 0 && f[14] == -1.0f && f[15] == 0)
                LOG("[ui] fs %016llx rt %ux%u pane x %.1f y %.1f z %.1f scale %.3f %.3f quad %.1f %.1f %.1f %.1f proj %.4f %.4f\n",
                    (unsigned long long)g_cur_fs_hash, st.rt.ncolor && st.rt.color[0] ? st.rt.color[0]->width : 0,
                    st.rt.ncolor && st.rt.color[0] ? st.rt.color[0]->height : 0, f[19], f[23], f[27], f[16], f[21],
                    f[33 * 4], f[33 * 4 + 1], f[33 * 4 + 2], f[33 * 4 + 3], f[0], f[5]);
        }
    }
    {   // LARECOMP_FIND_PROJ=<frame>: the constant buffers of that frame's draws holding a 16:9 perspective projection
        // (P[1][1] / P[0][0] = 16/9, five floats apart in either order): where the camera is (widescreen, frame generation)
        static long at = -2;
        if (at == -2) at = getenv("LARECOMP_FIND_PROJ") ? atol(getenv("LARECOMP_FIND_PROJ")) : -1;
        if (at >= 0 && (long)renderer_present_count() == at) {
            static int nlog;
            static uint64_t seen[64];
            static int nseen;
            for (int sg = 0; sg < 2 && nlog < 80; sg++)
                for (int b = 0; b < 18 && nlog < 80; b++) {
                    const Range *u = &st.ubuf[sg][b];
                    if (!u->addr || u->size < 64) continue;
                    const float *f = (const float *)(uintptr_t)u->addr;
                    uint64_t nf = (u->size > 0x1000 ? 0x1000 : u->size) / 4;
                    for (uint64_t k = 0; k + 15 < nf; k++) {
                        float p0 = f[k], p1 = f[k + 5];
                        if (!(p0 > 0.3f && p0 < 6.0f && p1 > p0)) continue;
                        float r = p1 / p0;
                        if (r < 1.76f || r > 1.80f) continue;
                        uint64_t key = (u->addr + k * 4) ^ ((uint64_t)sg << 62);
                        bool dup = false;
                        for (int i = 0; i < nseen; i++) dup |= seen[i] == key;
                        if (dup) continue;
                        if (nseen < 64) seen[nseen++] = key;
                        LOG("[proj] stage %d cbuf %d (+%#llx of %#llx at %llx) fs %016llx: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                            sg, b, (unsigned long long)(k * 4), (unsigned long long)u->size, (unsigned long long)u->addr,
                            (unsigned long long)g_cur_fs_hash, f[k], f[k + 1], f[k + 2], f[k + 3], f[k + 4], f[k + 5], f[k + 6],
                            f[k + 7], f[k + 8], f[k + 9], f[k + 10], f[k + 11], f[k + 12], f[k + 13], f[k + 14], f[k + 15]);
                        const uint32_t *w = (const uint32_t *)f;  // (the exact bits: LARECOMP_FIND for the matrix's source)
                        LOG("[proj]   bits %08x %08x %08x %08x and the buffer from +0: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                            w[k], w[k + 5], w[k + 10], w[k + 11], w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                        nlog++;
                    }
                }
        }
    }
    if (ct_on()) ct_draw(pr, "draw");
    alias_draw_check();
    // (the attachments this draw writes: once a draw - the targets and masks don't change before it is recorded; three
    // computations of it were ~8% of the render thread on the POCO F7 Ultra)
    const uint32_t draw_w = draw_writes(pr);
    resolve_feedback(pr, draw_w);
    scene_upscale(pr, r);
    snap_reason = "draw-depthwrite";
    if (st.rt.depth && st.ds[0] && st.ds[1]) {
        bool fb = false;
        for (int k = 0; k < nfeedback; k++) fb |= feedback_tex[k] == st.rt.depth;
        for (int k = 0; k < ninplace; k++) fb |= inplace_tex[k] == st.rt.depth;
        if (fb) snapshots_mark_fb_dirty(st.rt.depth);
        else snapshots_invalidate(st.rt.depth);
    }
    if (in_pass && (draw_w & pass_dup_null)) st.rt_dirty = true;  // (writes a slot begin_pass left unbound)
    snap_reason = "draw-colorwrite";
    for (int i = 0; i < st.rt.ncolor; i++) {
        if ((draw_w >> i) & 1) {
            bool fb = false;
            for (int k = 0; k < nfeedback; k++) fb |= feedback_tex[k] == st.rt.color[i];
            for (int k = 0; k < ninplace; k++) fb |= inplace_tex[k] == st.rt.color[i];
            if (fb) snapshots_mark_fb_dirty(st.rt.color[i]);
            else snapshots_invalidate(st.rt.color[i]);
        }
    }
    begin_pass();
    VkCommandBuffer cb = vk_cmd();

    uint32_t mode = (uint32_t)r->x[0];
    VkPrimitiveTopology topo;
    uint8_t cls;
    bool native = topology(mode, &topo, &cls);
    if (!native && mode != 6 && mode != 7 && mode != 9) { stat_skipped++; return; }
    VkBool32 pre = st.prim_restart && native && (mode == 3 || mode == 5);
    uint8_t pre_key = !g_vk.eds2 && pre;  // (no extended dynamic state 2: in the pipeline, PipeKey.prim_restart)

    uint64_t prof_tk_ = prof ? SDL_GetTicksNS() : 0;
    if (prof) prof_pre += prof_tk_ - prof_tp_;
    // ---- depth / stencil and rasterizer state: set dynamically below, or (no extended dynamic state) baked into the
    // pipeline (PipeKey.fx)
    static int nodt = -1;
    if (nodt < 0) nodt = getenv("LARECOMP_NO_DEPTH_TEST") != NULL;
    bool dt = st.ds[0] && !nodt && pass_depth;
    VkBool32 dw = dt && st.ds[1];
    VkCompareOp dop = dt ? compare_fn(st.ds[2]) : VK_COMPARE_OP_ALWAYS;
    // EQUAL against a depth pre-pass written by a different vertex shader (foliage, trees) needs both shaders to land
    // on identical depths. They do since the translator stopped using unpackHalf2x16 (NVIDIA ran the half math after
    // it in fp16, differently per shader: black slashes in foliage). LARECOMP_VK_EQUAL_TOL=1 brings back the old
    // workaround: LESS_OR_EQUAL with a few ulps of bias towards the camera, which also let walls paint over the
    // plants stuck flat on them (beach) - so it is off.
    static int tol = -1;
    if (tol < 0) tol = getenv("LARECOMP_VK_EQUAL_TOL") != NULL;
    bool equal_tol = dop == VK_COMPARE_OP_EQUAL && tol;
    if (equal_tol) dop = VK_COMPARE_OP_LESS_OR_EQUAL;
#ifdef __ANDROID__
    // mhrise-arch fast_depth (executor.cpp:7987-7997): Adreno disables hardware LRZ on VK_COMPARE_OP_EQUAL.
    // Track cutout meshes written in depth-only passes with a fragment shader; for all other meshes in colour
    // passes, rewrite EQUAL -> LESS_OR_EQUAL (or GREATER_OR_EQUAL for reverse-Z) so Adreno LRZ stays active.
    if (g_settings.fast_depth && dt && !equal_tol) {
        enum { CUTOUT_TAB = 4096 };
        static uint64_t cutout_meshes[CUTOUT_TAB];
        uint64_t ib_addr = indexed ? r->x[3] : 0ull;
        uint64_t mesh = (st.vbuf[0].addr * 0x9E3779B97F4A7C15ull) ^ ib_addr;
        if (!mesh) mesh = 1ull;
        uint32_t slot_c = (uint32_t)((mesh ^ (mesh >> 32)) & (CUTOUT_TAB - 1));
        if (pass_ncolor == 0 && dw && pr && pr->fi && (pr->fi->uses_discard || pr->fi->writes_depth)) {
            cutout_meshes[slot_c] = mesh;
        } else if (pass_ncolor > 0 && dop == VK_COMPARE_OP_EQUAL && cutout_meshes[slot_c] != mesh) {
            dop = (g_last_depth_clear < 0.5f) ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_LESS_OR_EQUAL;
            stat_fast_depth_rewrites++;
        }
    }
#endif
    bool sten = st.ds[3] && pass_stencil;
    uint32_t sface[2][7] = {{0}};  // per face: fail, pass, depth fail, compare, compare mask, write mask, reference
    if (sten) {
        uint32_t ops = st.ds[5] | st.ds[6] << 8 | st.ds[7] << 16;
        for (int f = 0; f < 2; f++) {
            uint32_t o = f ? ops >> 12 : ops;
            uint32_t v[7] = {stencil_op(o & 0xF), stencil_op((o >> 8) & 0xF), stencil_op((o >> 4) & 0xF),
                             compare_fn(f ? st.ds[4] >> 4 : st.ds[4] & 0xF), st.stencil_vmask[f] & 0xFF, st.stencil_mask[f] & 0xFF,
                             st.stencil_ref[f]};
            memcpy(sface[f], v, sizeof v);
        }
    }
    uint8_t cull = st.poly[0];
    if (vkey.flip_x) cull = 0;  // (mirror mode's composite: one full-screen quad, either winding)
    {   // LARECOMP_VK_NO_CULL=1: no face culling at all; =<fs hash>+<fs hash>...: not for those (diagnosis: missing faces)
        static int nn = -1, except;  // (=-<list>: every draw except those)
        static uint64_t hs[256];
        if (nn < 0) {
            nn = 0;
            const char *e = getenv("LARECOMP_VK_NO_CULL");
            if (e && *e == '-') except = 1, e++;
            if (e && !strcmp(e, "1")) nn = 1000;
            else for (const char *p = e; p && *p && nn < 256;) {
                hs[nn++] = strtoull(p, (char **)&p, 16);
                while (*p == '+') p++;
            }
        }
        if (nn == 1000) cull = 0;
        else if (nn) {
            bool in = false;
            for (int i = 0; i < nn; i++) in |= g_cur_fs_hash == hs[i];
            if (in != (except != 0)) cull = 0;
        }
    }
    VkCullModeFlags cm = cull == 1 ? VK_CULL_MODE_FRONT_BIT : cull == 2 ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    bool ccw = st.poly[1] == 1;
    static int flipw = -1;  // LARECOMP_VK_FLIP_WINDING: invert the front-face mapping (A/B against Metal)
    if (flipw < 0) flipw = getenv("LARECOMP_VK_FLIP_WINDING") != NULL;
    bool front_ccw = (ccw != vkey.flip_y) != (flipw != 0);
    VkFrontFace ff = front_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    VkPrimitiveTopology tp = native ? topo : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    PipeFx fx;
    memset(&fx, 0, sizeof fx);
    if (!g_vk.eds) {
        fx.on = 1, fx.cull = (uint8_t)cm, fx.ff = (uint8_t)ff, fx.topo = (uint8_t)tp;
        fx.dt = dt, fx.dw = (uint8_t)dw, fx.dop = (uint8_t)dop, fx.sten = sten;
        if (sten)
            for (int f = 0; f < 2; f++)
                for (int i = 0; i < 4; i++) fx.sop[f][i] = (uint8_t)sface[f][i];
    }
    // ---- pipeline
    static Pipe *last_pipeline;
    static int reuse = -1, verify;
    if (reuse < 0) {
        const char *e = getenv("LARECOMP_VK_PIPE_REUSE");
        reuse = !e || atoi(e) != 0;
        verify = getenv("LARECOMP_VK_PIPE_VERIFY") != NULL;
    }
    bool hit = reuse && !pipeline_dirty && last_pipeline &&
               last_pipeline->k.prog == pr && last_pipeline->k.topo_class == cls && last_pipeline->k.prim_restart == pre_key &&
               (g_vk.eds || !memcmp(&last_pipeline->k.fx, &fx, sizeof fx));
    Pipe *pp = hit ? last_pipeline : NULL;
    if (hit) atomic_fetch_add(&g_precompute_stats.cache_hits, 1);
    if (!hit || verify) {
        PipeKey k;
        memset(&k, 0, sizeof k);
        k.prog = pr;
        k.prog_hash = pr->prog_hash;
        k.prim_restart = pre_key;
        k.fx = fx;
        k.ncolor = pass_ncolor;
        memcpy(k.color, pass_color, sizeof k.color);
        k.depth = pass_depth;
        k.stencil = pass_stencil;
        k.samples = pass_samples;
        for (uint32_t am = pr->vi->attr_mask; am; ) {
            int i = __builtin_ctz(am);
            am &= am - 1;
            k.attr_mask |= 1u << i;
            uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
            uint32_t fmt = a & 0xFF, stream = (a >> 8) & 0x1F, off = a >> 13;
            if (i >= st.nattrib || fmt == 0 || stream >= 16) {  // unbound attribute: (0, 0, 0, 1) for float, (0, 0, 0, 0) for int
                int kind = (i < 32 && pr && pr->vkey.attr_kind[i]) ? pr->vkey.attr_kind[i] : 0;
                if (kind == 1) {
                    k.attr_fmt[i] = VK_FORMAT_R32G32B32A32_SINT;
                    k.attr_bind[i] = ZERO_BINDING_INT;
                } else if (kind == 2) {
                    k.attr_fmt[i] = VK_FORMAT_R32G32B32A32_UINT;
                    k.attr_bind[i] = ZERO_BINDING_INT;
                } else {
                    k.attr_fmt[i] = VK_FORMAT_R32G32B32A32_SFLOAT;
                    k.attr_bind[i] = ZERO_BINDING_FLOAT;
                }
                k.attr_off[i] = 0;
                k.used_streams |= 1u << k.attr_bind[i];
                continue;
            }
            int ak = (i < 32 && pr && pr->vkey.attr_kind[i]) ? pr->vkey.attr_kind[i] : 0;
            bool need_conv = false;
            k.attr_fmt[i] = vertex_format_supported_checked(fmt, ak, &need_conv);
            k.attr_off[i] = off;
            k.attr_bind[i] = stream;
            k.used_streams |= 1u << stream;
            if (need_conv) k.conv_streams |= (uint16_t)(1u << stream);
        }
        for (uint32_t us = k.used_streams & 0xFFFFu; us; ) {
            int s = __builtin_ctz(us);
            us &= us - 1;
            k.stride[s] = s < st.nstream ? st.stream[s][0] : 0;
            k.divisor[s] = s < st.nstream && k.stride[s] ? st.stream[s][1] : 0;
            if (k.divisor[s] > 1 && !g_vk.divisor) k.divisor[s] = 1;
            if (k.conv_streams & (1u << s)) {
                uint32_t slot = 0;
                for (int i = 0; i < 32; i++) {
                    if (!(k.attr_mask & (1u << i)) || k.attr_bind[i] != (uint32_t)s) continue;
                    int ak = (i < 32 && pr && pr->vkey.attr_kind[i]) ? pr->vkey.attr_kind[i] : 0;
                    k.attr_fmt[i] = ak == 1 ? VK_FORMAT_R32G32B32A32_SINT
                                  : ak == 2 ? VK_FORMAT_R32G32B32A32_UINT
                                            : VK_FORMAT_R32G32B32A32_SFLOAT;
                    k.attr_off[i] = slot * 16u;
                    slot++;
                }
                if (k.stride[s] != 0) k.stride[s] = slot * 16u;
            }
        }
        k.stride[ZERO_BINDING_FLOAT] = 0;
        k.divisor[ZERO_BINDING_FLOAT] = 0;
        k.stride[ZERO_BINDING_INT] = 0;
        k.divisor[ZERO_BINDING_INT] = 0;
        static int logged_pipes = 0;
        bool has_high_attr = (pr->vi->attr_mask & 0xFFFF0000u) != 0;
        if (logged_pipes < 15 || (has_high_attr && logged_pipes < 30)) {
            logged_pipes++;
            LOG("[diag-pipe] Pipe #%d pr=%p vs_attr_mask=0x%08x st_nattrib=%d\n",
                logged_pipes, pr, pr->vi->attr_mask, st.nattrib);
            for (int i = 0; i < 32; i++) {
                if (!(pr->vi->attr_mask & (1u << i))) continue;
                uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
                uint32_t fmt = a & 0xFF, off = a >> 13;
                LOG("  [attr %2d] bind=%2d off=%4u fmt=0x%02x vk_fmt=%3u kind=%d stride=%3u div=%u\n",
                    i, k.attr_bind[i], k.attr_off[i], fmt, k.attr_fmt[i],
                    pr->vkey.attr_kind[i], k.stride[k.attr_bind[i]], k.divisor[k.attr_bind[i]]);
                if (k.attr_bind[i] < 16 && st.vbuf[k.attr_bind[i]].addr) {
                    uint64_t vaddr = st.vbuf[k.attr_bind[i]].addr;
                    uint64_t vsz = st.vbuf[k.attr_bind[i]].size;
                    if ((!vsz || (uint64_t)off + 16 <= vsz) && ryza_guest_readable(vaddr + off, 16)) {
                        const uint8_t *ptr = (const uint8_t *)(uintptr_t)(vaddr + off);
                        LOG("    vbuf[%2d]: addr=0x%llx sz=%llu | data[0..15]: %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x\n",
                            k.attr_bind[i], (unsigned long long)vaddr, (unsigned long long)vsz,
                            ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7],
                            ptr[8], ptr[9], ptr[10], ptr[11], ptr[12], ptr[13], ptr[14], ptr[15]);
                    } else {
                        LOG("    vbuf[%2d]: addr=0x%llx sz=%llu off=%u (out of range for 16B sample)\n",
                            k.attr_bind[i], (unsigned long long)vaddr, (unsigned long long)vsz, off);
                    }
                }
            }
        }
        for (uint32_t i = 0; i < k.ncolor && i < 8; i++) {
            if (!st.rt.color[i] || k.color[i] == VK_FORMAT_UNDEFINED) continue;
            // Targets the fragment shader doesn't output keep their contents on Metal, but are undefined in Vulkan
            // (NVIDIA writes black): mask them. Foliage depth pre-passes left black silhouettes (user 2026-10-08).
            k.write_mask[i] = ((pr->fs_out_mask >> (i * 4)) & 0xF) ? (st.channel_mask >> (i * 4)) & 0xF : 0;
            if (((st.color_state[0] >> i) & 1) && !rt_kind(rt_format(i))) {
                k.blend_on |= (uint8_t)(1u << i);
                memcpy(k.blend[i], st.blend[i], 8);
            }
        }
        k.a2c = st.ms[0xC] != 0;
        k.topo_class = cls;
        k.poly_fill = st.poly[2] != 1;
        k.depth_clamp = st.depth_clamp;
#ifdef __ANDROID__
        // (consecutive draws mostly share their pipeline: a compare instead of the serial hash of the ~700-byte key)
        static PipeKey last_k;
        static uint64_t last_ph;
        uint64_t ph;
        if (last_ph && !memcmp(&k, &last_k, sizeof k)) ph = last_ph;
        else {
            // Hash starting at prog_hash (skipping host pointer Prog *prog) so ph is 100% deterministic across ASLR
            ph = hash_words(0xcbf29ce484222325ull,
                            (const uint8_t *)&k + offsetof(PipeKey, prog_hash),
                            sizeof(k) - offsetof(PipeKey, prog_hash));
            if (!ph) ph = 1;
            last_k = k, last_ph = ph;
        }
#else
        uint64_t ph = hash_words(0xcbf29ce484222325ull,
                                 (const uint8_t *)&k + offsetof(PipeKey, prog_hash),
                                 sizeof(k) - offsetof(PipeKey, prog_hash));
        if (!ph) ph = 1;
#endif
        uint32_t pslot = (uint32_t)(ph ^ (ph >> 29)) & (PIPE_TAB - 1);
        while (pipe_tab[pslot].key && pipe_tab[pslot].key != ph) pslot = (pslot + 1) & (PIPE_TAB - 1);
        pp = pipe_tab[pslot].pipe;
        if (!pp) {
            pp = calloc(1, sizeof *pp);
            pp->k = k;
            pp->hash = ph;
            (void)precompute_has_pipeline_cached(ph);
            pipe_tab[pslot].key = ph;
            pipe_tab[pslot].pipe = pp;
            atomic_fetch_add(&stat_compiles_pending, 1);
            run_job(build_pipeline, pp);
        } else if (!hit) {
            atomic_fetch_add(&g_precompute_stats.cache_hits, 1);
        }
        // Verification rebuilds the original key to detect missing invalidations during later device tests.
        if (hit && memcmp(&k, &last_pipeline->k, sizeof k)) {
            LOG("[vk] pipeline reuse: stale key detected\n");
            abort();
        }
        last_pipeline = pp;
        pipeline_dirty = false;
    }
    if (keep) wait_built(&pp->state);
#ifdef __ANDROID__
    else if (atomic_load(&pp->state) == 0 && g_settings.async_shaders && precompute_is_known_pipe_state(pp->hash)) {
        static uint64_t s_warm_frame = ~0ull, s_warm_wait_ns;
        static int64_t s_warm_budget_ns = -1;
        if (s_warm_budget_ns < 0) {
            const char *eb = getenv("LARECOMP_WARMUP_SYNC_MS");
            int ms = eb ? atoi(eb) : 4;
            if (ms < 0) ms = 0;
            if (ms > 32) ms = 32;
            s_warm_budget_ns = (int64_t)ms * 1000000ll;
        }
        uint64_t cur_f = renderer_present_count();
        if (cur_f != s_warm_frame) { s_warm_frame = cur_f; s_warm_wait_ns = 0; }
        if ((int64_t)s_warm_wait_ns < s_warm_budget_ns) {
            uint64_t wt0 = plat_now_ns();
            wait_built(&pp->state);
            s_warm_wait_ns += plat_now_ns() - wt0;
            stat_warm_sync_hits++;
        }
    }
#endif
    if (atomic_load(&pp->state) != 1) {
        if (g_debug_frame) LOG("[draw]   skipped: pipeline %s\n", atomic_load(&pp->state) ? "failed" : "still building");
        stat_skipped++;
        skip_note("pipeline");
        return;
    }
    ss_enabled();
    if (ss_need(SS_PIPE, ss.pipe == pp->pipe)) { ss.pipe = pp->pipe; stat_pipe_binds++; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->pipe); }
    uint64_t prof_td_ = prof ? SDL_GetTicksNS() : 0;
    if (prof) prof_key += prof_td_ - prof_tk_;

    // ---- depth / stencil (dynamic; without extended dynamic state the calls but the masks' do nothing - device.c - and
    // the pipeline has them, PipeKey.fx)
    if (ss_need(SS_DT, ss.dt == (VkBool32)dt)) { ss.dt = dt; vkCmdSetDepthTestEnable(cb, dt); }
    if (ss_need(SS_DW, ss.dw == dw)) { ss.dw = dw; vkCmdSetDepthWriteEnable(cb, dw); }
    if (ss_need(SS_DOP, ss.dop == dop)) { ss.dop = dop; vkCmdSetDepthCompareOp(cb, dop); }  // (EQUAL's tolerance: above)
    if (ss_need(SS_STEN, ss.sten == (VkBool32)sten)) { ss.sten = sten; vkCmdSetStencilTestEnable(cb, sten); }
    if (sten) {
        for (int f = 0; f < 2; f++) {
            VkStencilFaceFlags face = f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            const uint32_t *v = sface[f];
            if (!ss_need(f ? SS_SFACE1 : SS_SFACE0, !memcmp(v, ss.sface[f], sizeof sface[f]))) continue;
            memcpy(ss.sface[f], v, sizeof sface[f]);
            vkCmdSetStencilOp(cb, face, (VkStencilOp)v[0], (VkStencilOp)v[1], (VkStencilOp)v[2], (VkCompareOp)v[3]);
            vkCmdSetStencilCompareMask(cb, face, v[4]);
            vkCmdSetStencilWriteMask(cb, face, v[5]);
            vkCmdSetStencilReference(cb, face, v[6]);
        }
    }
    if (ss_need(SS_BC, !memcmp(ss.bc, st.blend_color, sizeof ss.bc))) { memcpy(ss.bc, st.blend_color, sizeof ss.bc); vkCmdSetBlendConstants(cb, st.blend_color); }

    // ---- rasterizer (as above: computed before the pipeline)
    if (ss_need(SS_CULL, ss.cull == cm)) { ss.cull = cm; vkCmdSetCullMode(cb, cm); }
    if (ss_need(SS_FF, ss.ff == ff)) { ss.ff = ff; vkCmdSetFrontFace(cb, ff); }
    if (ss_need(SS_TOPO, ss.topo == tp)) { ss.topo = tp; vkCmdSetPrimitiveTopology(cb, tp); }
    if (g_vk.eds2 && ss_need(SS_PRE, ss.pre == pre)) { ss.pre = pre; vkCmdSetPrimitiveRestartEnable(cb, pre); }
    {
        float f[3] = {0, 0, 0};
        static int off = -1;
        if (off < 0) off = getenv("LARECOMP_NO_DEPTH_BIAS") != NULL;
        bool on = (st.poly[3] & 4) && !off;
        if (on) memcpy(f, st.poly_offset, sizeof f);
        {   // (diagnosis) LARECOMP_D16_BIAS_SCALE=<k>: the constant bias times k on D16 targets (the shadow maps) - a
            // driver taking D16's unit as 24-bit depth's would leave them 256 times less bias (acne along the terrain)
            static float k16 = -1;
            if (k16 < 0) k16 = getenv("LARECOMP_D16_BIAS_SCALE") ? (float)atof(getenv("LARECOMP_D16_BIAS_SCALE")) : 0;
            if (k16 > 0 && on && st.rt.depth && st.rt.depth->backend &&
                ((TexBackend *)st.rt.depth->backend)->format == VK_FORMAT_D16_UNORM) f[1] *= k16;
        }
        if (equal_tol) { f[1] -= 8; on = true; }  // (see the EQUAL comment above: a few depth ulps nearer)
        if (g_vk.eds2 && ss_need(SS_DBE, ss.dbe == (VkBool32)on)) { ss.dbe = on; vkCmdSetDepthBiasEnable(cb, on); }
        if (ss_need(SS_DB, !memcmp(ss.db, f, sizeof f))) { memcpy(ss.db, f, sizeof f); vkCmdSetDepthBias(cb, f[1], f[2], f[0]); }
    }

    // ---- textures first (their scales feed the widescreen decision and the rscale table), then the viewport
    float *vp = st.viewport[0];
    float zn = st.depth_range[0][0], zf = st.depth_range[0][1];
    vp_sx = pass_sx; vp_sy = pass_sy; vp_ox = 0; vp_oy = 0;
    float tint[8] = {0};  // per-draw tint (ShaderInfo.uses_tint; strength 0: untouched): no game feature sets one yet
    // fragment textures are bound before deciding the viewport (tex_sc / tex_wh), rscale depends on the decision:
    // build the vertex set now and the fragment set after the decision (stage_set fills tex_sc for stage 1).
    if (prof) prof_dyn += SDL_GetTicksNS() - prof_td_;
    PROF_T0();
#ifdef __ANDROID__
    if (gcopy_mode && (pr->vi->uses_gmem_map || pr->fi->uses_gmem_map))  // (the table both stages' sets use)
        gcopy_prepare((pr->vi->uses_gmem_map ? 1u : 0u) | (pr->fi->uses_gmem_map ? 2u : 0u),
                      pr->vi->uses_gmem_store || pr->fi->uses_gmem_store);
    else if (gwin_mode && (pr->vi->uses_gmem_map || pr->fi->uses_gmem_map)) {
        static int snap = -1;  // (LARECOMP_NO_GSNAP=1: through the window as before)
        if (snap < 0) snap = getenv("LARECOMP_NO_GSNAP") == NULL;
        if (!(snap && pr->vi->uses_gmem_map && !pr->fi->uses_gmem_map && !pr->vi->uses_gmem_store && gsnap_prepare()))
            gwin_prepare((pr->vi->uses_gmem_map ? 1u : 0u) | (pr->fi->uses_gmem_map ? 2u : 0u));
    }
#endif
    uint32_t dyn[64], ndv = 0, ndf = 0;  // (the sets' dynamic uniform buffer offsets: vertex, then fragment)
    cbw_patch_clear();  // (cbwin_bind fills them while the sets are written)
    VkDescriptorSet vset = stage_set(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pr, pr->set_layout[0], 0, 0, pr->vi, NULL, NULL, 0, 0, 0, NULL, dyn, &ndv);
    PROF_ADD(prof_sets);
    VkDescriptorImageInfo fii[64];
    uint64_t prof_tx_ = prof ? SDL_GetTicksNS() : 0;
    for (int i = 0; i < pr->fi->ntex && i < 64; i++) {
        float sc[2]; uint32_t wh[2];
        texture_info(1, pr->fi, i, &fii[i], sc, wh);
        tex_sc[1][i][0] = sc[0]; tex_sc[1][i][1] = sc[1]; tex_wh[1][i][0] = wh[0]; tex_wh[1][i][1] = wh[1];
    }
    up_fix.sx = 0;
    {   // a scaled scene's half-size buffers brought back by nearest depth: the texel grid and step scaled (up_fix)
        static int off = -1;
        if (off < 0) off = getenv("LARECOMP_NO_UPSAMPLE_FIX") != NULL;
        bool scaled = !off && st.rt.ncolor && st.rt.color[0] && (pass_sx > 1.001f || pass_sy > 1.001f);
        if (scaled && !pr->fs_gather) {  // (the first gathered texture's slot, from the translated source: 2 + slot)
            const char *p = pr->fi->msl ? strstr(pr->fi->msl, "textureGather(t") : NULL;
            int slot = p ? atoi(p + 15) : -1;
            pr->fs_gather = slot >= 0 && slot < pr->fi->ntex && slot < 64 ? (uint8_t)(2 + slot) : 1;
        }
        int gs = scaled ? pr->fs_gather - 2 : -1;
        NvnTexture *gt = gs >= 0 && fabsf(tex_sc[1][gs][0] - pass_sx) < 0.01f * pass_sx &&
                         fabsf(tex_sc[1][gs][1] - pass_sy) < 0.01f * pass_sy ? shader_texture_object(1, &pr->fi->tex[gs]) : NULL;
        TexBackend *gb = gt ? gt->backend : NULL;
        if (gb && gt->width && gt->height) {
            up_fix.gw = st.rt.color[0]->width, up_fix.gh = st.rt.color[0]->height;
            up_fix.sx = (float)gb->width / (float)gt->width, up_fix.sy = (float)gb->height / (float)gt->height;
            up_fix.tw = gt->width, up_fix.th = gt->height, up_fix.aw = gb->width, up_fix.ah = gb->height;
            ndv = 0;  // (the vertex set again, with its constants patched)
            cbw_patch_clear();
            vset = stage_set(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pr, pr->set_layout[0], 0, 0, pr->vi, NULL, NULL, 0, 0, 0, NULL, dyn, &ndv);
        }
    }
    if (prof) prof_tex += SDL_GetTicksNS() - prof_tx_;
    if (fabsf(pass_sx - pass_sy) > 0.01f * pass_sy && st.rt.ncolor && renderer_texture_presented(st.rt.color[0])) {
        // Draws into the swapchain image (see renderer.m): composites fill the window, UI goes in a centred 16:9 box.
        bool reads_scene = false;
        for (int i = 0; i < pr->fi->ntex && i < 64; i++)
            if ((tex_sc[1][i][0] != 1 || tex_sc[1][i][1] != 1) && tex_wh[1][i][0] == st.rt.color[0]->width &&
                tex_wh[1][i][1] == st.rt.color[0]->height)
                reads_scene = true;
        bool fullscreen_quad = r->x[2] <= 6 && st.viewport[0][0] == 0 && st.viewport[0][1] == 0 &&
                               st.viewport[0][2] >= st.rt.color[0]->width && st.viewport[0][3] >= st.rt.color[0]->height;
        bool fullscreen_fill = pr->fi->ntex == 0 && fullscreen_quad;
        if (fullscreen_quad && !reads_scene && pr->fi->ntex == 1 && (tex_sc[1][0][0] != 1 || tex_sc[1][0][1] != 1)) reads_scene = true;
        static uint64_t wide_frame = ~0ull;
        if (reads_scene) wide_frame = renderer_present_count();
        bool fade_fill = false;
        if (fullscreen_fill && st.ubuf[1][0].addr && st.ubuf[1][0].size >= 12) {
            const float *c = (const float *)(uintptr_t)st.ubuf[1][0].addr;
            bool black = c[0] < 0.01f && c[1] < 0.01f && c[2] < 0.01f, white = c[0] > 0.99f && c[1] > 0.99f && c[2] > 0.99f;
            fade_fill = black || white;
        }
        bool composite = reads_scene || fade_fill || (fullscreen_fill && wide_frame == renderer_present_count());
        if (!composite) wide_frame = ~0ull;
        if (!composite) {
            int pw, ph;
            pass_size(&pw, &ph);
            float u = fminf(pass_sx, pass_sy);
            vp_sx = vp_sy = u;
            vp_ox = (pw - st.rt.color[0]->width * u) * 0.5f;
            vp_oy = (ph - st.rt.color[0]->height * u) * 0.5f;
        }
    }
    {   // camera-attached effects sized for 16:9 are widened with the view (runtime/hle/widescreen.c)
        extern float widescreen_effect_stretch(uint64_t fs_hash);
        float k = widescreen_effect_stretch(g_cur_fs_hash);
        float vx = vp[0] * vp_sx + vp_ox, vw = vp[2] * vp_sx;
        if (k > 1.0f) { vx -= vw * (k - 1) / 2; vw *= k; }
        set_viewport(vx, vp[1] * vp_sy + vp_oy, vw, vp[3] * vp_sy, zn, zf);
        if (g_debug_frame) {
            VkRect2D sr = scissor_rect();
            LOG("[draw]   vp %.2f %.2f %.2f %.2f (stretch %.3f, fs hash %016llx) scissor %d %d %u %u | guest sc %d %d %d %d | pass %ux%u s %.4f %.4f\n",
                vx, vp[1] * vp_sy + vp_oy, vw, vp[3] * vp_sy, k, (unsigned long long)g_cur_fs_hash, sr.offset.x, sr.offset.y,
                sr.extent.width, sr.extent.height, st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3], pass_w, pass_h,
                vp_sx, vp_sy);
        }
    }
    apply_scissor();
    float rs0[4] = {vp_sx, vp_sy, vp_ox, vp_oy};
    uint64_t prof_t1_ = prof ? SDL_GetTicksNS() : 0;
    VkDescriptorSet fset = stage_set(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pr, pr->set_layout[1], 1, 1, pr->fi, rs0, tint, 0, 0, 0, fii, dyn + ndv, &ndf);
    up_fix.sx = 0;
    if (prof) prof_sets += SDL_GetTicksNS() - prof_t1_;
    // (the same sets and offsets as the previous draw - the set cache, stage_set: not bound again)
    if (pr->push_set0) {
        if (ss_need(SS_SETS, ss.layout == pr->layout && ss.sets[0] == VK_NULL_HANDLE && ss.sets[1] == fset &&
                               ss.ndyn == ndf && !memcmp(ss.dyn, dyn + ndv, ndf * sizeof dyn[0]))) {
            ss.layout = pr->layout; ss.sets[0] = VK_NULL_HANDLE; ss.sets[1] = fset;
            ss.ndyn = ndf;
            if (ndf) memcpy(ss.dyn, dyn + ndv, ndf * sizeof dyn[0]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pr->layout, 1, 1, &fset, ndf, dyn + ndv);
            stat_set_binds++;
        }
    } else {
        VkDescriptorSet sets[2] = {vset, fset};
        uint32_t nd = ndv + ndf;
        if (ss_need(SS_SETS, ss.layout == pr->layout && ss.sets[0] == vset && ss.sets[1] == fset && ss.ndyn == nd &&
                           !memcmp(ss.dyn, dyn, nd * sizeof dyn[0]))) {
            ss.layout = pr->layout, ss.sets[0] = vset, ss.sets[1] = fset;
            ss.ndyn = nd;
            memcpy(ss.dyn, dyn, nd * sizeof dyn[0]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pr->layout, 0, 2, sets, nd, dyn);
            stat_set_binds++;
        }
    }
    if (pr->vi->uses_gmem_store) vc_mark_sbufs(0), note_gmem_store(0);
    if (pr->fi->uses_gmem_store) vc_mark_sbufs(1), note_gmem_store(1);

    uint64_t prof_t2_ = prof ? SDL_GetTicksNS() : 0;
    // ---- indices (copied; the largest index bounds the vertex data copied below)
    uint32_t first = 0, count = (uint32_t)r->x[2], inst, base_inst, max_index = 0;
    int32_t base_vertex = 0;
    VkSpan ib = {0};
    VkIndexType itype_vk = VK_INDEX_TYPE_UINT32;
    uint32_t icount = 0;
    bool use_index = indexed || !native;
    const void *scan_src = NULL;  // deferred index scan (direct index buffer)
    uint32_t scan_isz = 0, scan_restart = 0;
    if (!indexed) {
        first = (uint32_t)r->x[1]; base_inst = (uint32_t)r->x[3]; inst = (uint32_t)r->x[4] ? (uint32_t)r->x[4] : 1;
        max_index = first + count;
        if (!native) {
            uint32_t *e = expand_indices(mode, count, NULL, 0, first, &icount);
            ib = vk_transient_copy_padded4(e, (uint64_t)icount * 4);
            free(e);
        }
    } else {
        uint32_t itype = (uint32_t)r->x[1];
        uint64_t iaddr = r->x[3];
        uint32_t isz_check = itype == 0 ? 1 : (itype == 1 ? 2 : 4);
        if (!ryza_guest_readable(iaddr, (uint64_t)count * isz_check)) {
            stat_skipped++;
            return;
        }
        base_vertex = (int32_t)r->x[4];
        base_inst = (uint32_t)r->x[5];
        inst = (uint32_t)r->x[6] ? (uint32_t)r->x[6] : 1;
        const void *src = (const void *)(uintptr_t)iaddr;
        uint32_t restart = st.prim_restart ? st.restart_index : 0xFFFFFFFFu;
        if (native && itype != 0) {
            uint32_t isz = itype == 1 ? 2 : 4;
            itype_vk = itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
            icount = count;
            if (iaddr % isz == 0 && guest_direct(iaddr, (uint64_t)count * isz, &ib.buf, &ib.off)) {
                scan_src = src; scan_isz = isz; scan_restart = restart;  // max_index only if a stream gets copied
            } else {
                ib = vk_transient_copy_padded4(src, (uint64_t)count * isz);
#ifdef __ANDROID__
                // (no primitive restart - most draws: a plain maximum, which the compiler vectorizes; the scalar
                // loop with the restart test was ~9% of the render thread in the copy mode, every indexed draw)
                if (!st.prim_restart) {
                    uint32_t m = 0;
                    if (isz == 2) { const uint16_t *s = src; for (uint32_t i = 0; i < count; i++) m = s[i] > m ? s[i] : m; }
                    else { const uint32_t *s = src; for (uint32_t i = 0; i < count; i++) m = s[i] > m ? s[i] : m; }
                    if (m > max_index) max_index = m;
                } else
#endif
                if (isz == 2) { const uint16_t *s = src; for (uint32_t i = 0; i < count; i++) if (s[i] > max_index && s[i] != (uint16_t)restart) max_index = s[i]; }
                else { const uint32_t *s = src; for (uint32_t i = 0; i < count; i++) if (s[i] > max_index && s[i] != restart) max_index = s[i]; }
            }
        } else if (native) {  // 8-bit indices: widen to 16
            ib = vk_transient((uint64_t)count * 2 + 4, 4);
            uint16_t *w = ib.ptr;
            const uint8_t *s = src;
            for (uint32_t i = 0; i < count; i++) { w[i] = s[i] == 0xFF && st.prim_restart ? 0xFFFF : s[i]; if (s[i] > max_index && w[i] != 0xFFFF) max_index = s[i]; }
            itype_vk = VK_INDEX_TYPE_UINT16;
            icount = count;
        } else {
            uint32_t *e = expand_indices(mode, count, src, (int)itype, 0, &icount);
            for (uint32_t i = 0; i < icount; i++) if (e[i] > max_index) max_index = e[i];
            ib = vk_transient_copy_padded4(e, (uint64_t)icount * 4);
            free(e);
        }
        if (!scan_src) {
            max_index += 1;
            if (base_vertex > 0) max_index += (uint32_t)base_vertex;
        }
    }
    if (use_index && ss_need(SS_IB, ss.ib == ib.buf && ss.io == ib.off && ss.it == itype_vk)) {
        ss.ib = ib.buf; ss.io = ib.off; ss.it = itype_vk;
        vkCmdBindIndexBuffer(cb, ib.buf, ib.off, itype_vk);
    }

    // ---- vertex streams: the range this draw can read, copied once per submission
    VkBuffer vb_pend_buf[NUM_STREAMS];
    VkDeviceSize vb_pend_off[NUM_STREAMS];
    uint32_t vb_dirty_mask = 0;
    for (uint32_t uvb = pp->k.used_streams; uvb; ) {
        int s = __builtin_ctz(uvb);
        uvb &= uvb - 1;
        VkSpan sp;
        if (s == ZERO_BINDING_FLOAT) {
            static const float zero_f[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            sp = vk_transient_copy(zero_f, 16, 16);
        } else if (s == ZERO_BINDING_INT) {
            static const uint32_t zero_i[4] = {0, 0, 0, 0};
            sp = vk_transient_copy(zero_i, 16, 16);
        } else if (s < 16 && (pp->k.conv_streams & (1u << s))) {
            Range v = st.vbuf[s];
            uint32_t raw_stride = s < st.nstream ? st.stream[s][0] : 0;
            uint32_t conv_stride = pp->k.stride[s];
            if (use_index && scan_src) {
                if (scan_isz == 2) { const uint16_t *q = scan_src; for (uint32_t i = 0; i < icount; i++) if (q[i] > max_index && q[i] != (uint16_t)scan_restart) max_index = q[i]; }
                else { const uint32_t *q = scan_src; for (uint32_t i = 0; i < icount; i++) if (q[i] > max_index && q[i] != scan_restart) max_index = q[i]; }
                max_index += 1;
                if (base_vertex > 0) max_index += (uint32_t)base_vertex;
                scan_src = NULL;
            }
            uint64_t nverts = 1;
            uint64_t v_start = 0;
            if (raw_stride == 0) {
                nverts = 1;
            } else if (pp->k.divisor[s]) {
                nverts = ((uint64_t)base_inst + inst + pp->k.divisor[s] - 1) / pp->k.divisor[s];
                v_start = (uint64_t)(base_inst / pp->k.divisor[s]);
            } else if (!use_index) {
                nverts = (uint64_t)first + count;
                v_start = (uint64_t)first;
            } else {
                nverts = max_index ? max_index : 1;
            }
            if (nverts == 0) nverts = 1;
            if (nverts > (1u << 22)) nverts = (1u << 22);
            if (v_start > nverts) v_start = nverts;
            uint32_t nat_s = 0;
            for (uint32_t cam = pp->k.attr_mask; cam; ) { int i = __builtin_ctz(cam); cam &= cam - 1; if (pp->k.attr_bind[i] == (uint32_t)s) nat_s++; }
            uint64_t total_bytes = conv_stride ? nverts * conv_stride : (uint64_t)nat_s * 16u;
            if (!total_bytes) total_bytes = 16;
            uint64_t vct0 = plat_now_ns();
            sp = vk_transient(total_bytes, 16);
            memset(sp.ptr, 0, (size_t)total_bytes);
            for (uint32_t cam = pp->k.attr_mask; cam; ) {
                int i = __builtin_ctz(cam);
                cam &= cam - 1;
                if (pp->k.attr_bind[i] != (uint32_t)s) continue;
                uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
                uint32_t afmt = a & 0xFF, raw_off = a >> 13;
                uint32_t dst_off = pp->k.attr_off[i];
                uint32_t elem_sz = ryza_fmt_byte_size(afmt);
                int dst_kind = (i < 32 && pr && pr->vkey.attr_kind[i]) ? pr->vkey.attr_kind[i] : 0;
                for (uint64_t vi = v_start; vi < nverts; vi++) {
                    uint8_t *dst = (uint8_t *)sp.ptr + (conv_stride ? vi * conv_stride : 0) + dst_off;
                    uint64_t rel = (uint64_t)raw_off + vi * raw_stride;
                    if (v.addr && (!v.size || (rel <= v.size && elem_sz <= v.size - rel)) &&
                        ryza_guest_readable(v.addr + rel, elem_sz)) {
                        ryza_decode_attr_typed(afmt, dst_kind, (const void *)(uintptr_t)(v.addr + rel), dst);
                    } else if (dst_kind == 0) {
                        static const float def_f[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                        memcpy(dst, def_f, 16);
                    }
                }
            }
            atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - vct0, memory_order_relaxed);
        } else {
            Range v = st.vbuf[s];
            VkBuffer dbuf;
            VkDeviceSize doff;
            // A draw that reads past the stream's bound size (BOTW's lens streaks: a 4-vertex strip over 16-byte
            // streams, one vertex's worth, the corners from the vertex index) reads zeros there on the Switch; bound
            // directly, the heap past the stream (the next buffers' data) bent the quad into a hard-edged band.
            uint64_t reach = 0;
            if (pp->k.stride[s] && !use_index)
                reach = pp->k.divisor[s] ? ((uint64_t)base_inst + inst + pp->k.divisor[s] - 1) / pp->k.divisor[s] * pp->k.stride[s]
                                     : ((uint64_t)first + count) * pp->k.stride[s];
            if (v.addr && v.size && reach > v.size && reach <= (1u << 20) && ryza_guest_readable(v.addr, v.size)) {
                uint64_t vpt0 = plat_now_ns();
                sp = vk_transient(reach, 16);
                memcpy(sp.ptr, (const void *)(uintptr_t)v.addr, v.size);
                memset((uint8_t *)sp.ptr + v.size, 0, reach - v.size);
                atomic_fetch_add_explicit(&s_gcopy_ns_acc, plat_now_ns() - vpt0, memory_order_relaxed);
                VkDeviceSize zoff = sp.off;
                if (!(ss_on && (ss.vb_known >> s & 1) && ss.vb[s] == sp.buf && ss.vo[s] == zoff)) {
                    ss.vb[s] = sp.buf; ss.vo[s] = zoff; ss.vb_known |= 1u << s;
                    vb_pend_buf[s] = sp.buf; vb_pend_off[s] = zoff; vb_dirty_mask |= 1u << s;
                }
                continue;
            }
            if (v.addr && v.size && guest_direct(v.addr, v.size, &dbuf, &doff)) {
                if (ss_on && (ss.vb_known >> s & 1) && ss.vb[s] == dbuf && ss.vo[s] == doff) continue;
                ss.vb[s] = dbuf; ss.vo[s] = doff; ss.vb_known |= 1u << s;
                vb_pend_buf[s] = dbuf; vb_pend_off[s] = doff; vb_dirty_mask |= 1u << s;
                continue;
            }
            uint64_t stride = pp->k.stride[s], need = 0;
            if (!stride) {
                need = 256;
            } else if (pp->k.divisor[s]) {
                need = ((uint64_t)base_inst + inst + pp->k.divisor[s] - 1) / pp->k.divisor[s] * stride + 256;
            } else if (v.size && v.size <= 65536) {
                // Do not clear scan_src here: a subsequent stream in the same draw with v.size > 65536
                // still requires the deferred index scan to compute max_index.
                need = v.size;
            } else {
                if (scan_src) {  // copying a large/unsized vertex stream after all: the index scan bounds the copy
                    if (scan_isz == 2) { const uint16_t *q = scan_src; for (uint32_t i = 0; i < icount; i++) if (q[i] > max_index && q[i] != (uint16_t)scan_restart) max_index = q[i]; }
                    else { const uint32_t *q = scan_src; for (uint32_t i = 0; i < icount; i++) if (q[i] > max_index && q[i] != scan_restart) max_index = q[i]; }
                    max_index += 1;
                    if (base_vertex > 0) max_index += (uint32_t)base_vertex;
                    scan_src = NULL;
                }
                need = (uint64_t)max_index * stride + 256;
            }
            if (v.size && need > v.size) need = v.size;
            uint64_t copy_sz = need ? need : 16;
            if (v.addr && v.addr >= GUEST_LO && v.addr < GUEST_HI && copy_sz > GUEST_HI - v.addr)
                copy_sz = GUEST_HI - v.addr;
            if (!v.addr || !ryza_guest_readable(v.addr, copy_sz)) { static const uint8_t zero[256]; sp = vk_transient_copy(zero, 256, 16); }
            else sp = guest_copy(v.addr, copy_sz);
        }
        VkDeviceSize off = sp.off;
        if (ss_on && (ss.vb_known >> s & 1) && ss.vb[s] == sp.buf && ss.vo[s] == off) continue;
        ss.vb[s] = sp.buf; ss.vo[s] = off; ss.vb_known |= 1u << s;
        vb_pend_buf[s] = sp.buf; vb_pend_off[s] = off; vb_dirty_mask |= 1u << s;
    }
    while (vb_dirty_mask) {
        int first_b = __builtin_ctz(vb_dirty_mask);
        int cnt_b = 0;
        while (first_b + cnt_b < NUM_STREAMS && (vb_dirty_mask & (1u << (first_b + cnt_b)))) {
            vb_dirty_mask &= ~(1u << (first_b + cnt_b));
            cnt_b++;
        }
        vkCmdBindVertexBuffers(cb, (uint32_t)first_b, (uint32_t)cnt_b, &vb_pend_buf[first_b], &vb_pend_off[first_b]);
    }

    if (prof) prof_vtx += SDL_GetTicksNS() - prof_t2_;
    // ---- draw
    if (!use_index) vkCmdDraw(cb, count, inst, first, base_inst);
    else {
        vkCmdDrawIndexed(cb, icount, inst, 0, base_vertex, base_inst);
        if (g_ryza_forensic_enabled && indexed && pr && pr->vi && (pr->vi->attr_mask & 0xFFFFFFFFu)) {
            ryza_forensic_inspect_draw(pr, &pp->k, r, true, count, icount, (uint32_t)r->x[1], r->x[3], base_vertex);
        }
    }
    if (g_debug_frame) pick_after_draw();
    pass_written |= draw_w;
    stat_draws++;
    cum_draws++;
    if (g_gpuprof_frame && gp_n) {
        if (!gp_draws[gp_n - 1]) {  // first draw of the row: its fragment shader hash
            size_t l = strlen(gp_label[gp_n - 1]);
            snprintf(gp_label[gp_n - 1] + l, sizeof gp_label[0] - l, ", first fs %016llx", (unsigned long long)g_cur_fs_hash);
        }
        gp_draws[gp_n - 1]++;
#ifdef __ANDROID__
        static int per_draw = -1;
        if (per_draw < 0) per_draw = getenv("LARECOMP_GPUPROF_DRAWS") != NULL;
        if (per_draw)
            gp_mark(cb, "draw vs %llx fs %llx n %u inst %u%s", (unsigned long long)pr->code[0], (unsigned long long)pr->code[1],
                    use_index ? icount : count, inst, use_index ? " idx" : "");
#endif
    }
}

static bool ryza_mat4_finite_nonzero(const float m[16]) {
    float sum = 0.0f;
    for (int i = 0; i < 16; i++) {
        if (!isfinite(m[i])) return false;
        sum += fabsf(m[i]);
    }
    return sum > 1e-4f;
}

static void ryza_mat4_mul_vec(const float m[16], const float v[4], bool row_major, float out[4]) {
    for (int i = 0; i < 4; i++) {
        if (row_major) {
            out[i] = m[i * 4 + 0] * v[0] + m[i * 4 + 1] * v[1] + m[i * 4 + 2] * v[2] + m[i * 4 + 3] * v[3];
        } else {
            out[i] = m[0 * 4 + i] * v[0] + m[1 * 4 + i] * v[1] + m[2 * 4 + i] * v[2] + m[3 * 4 + i] * v[3];
        }
    }
}

static uint32_t ryza_read_index(const void *isrc, uint32_t isz, uint32_t idx) {
    if (isz == 1) return ((const uint8_t *)isrc)[idx];
    if (isz == 2) return ((const uint16_t *)isrc)[idx];
    return ((const uint32_t *)isrc)[idx];
}

static void ryza_forensic_inspect_draw(Prog *pr, const PipeKey *pk, CmdRec *r, bool use_index, uint32_t count, uint32_t icount, uint32_t itype, uint64_t iaddr, int32_t base_vertex) {
    (void)r;
    if (!g_ryza_forensic_enabled || !use_index || count == 0 || icount < 30 || !pr || !pr->vi) return;
    if (g_ryza_capture_freeze) return;
    g_ryza_3d_draw_count++;

    bool has_bone_idx = false;
    bool has_bone_wgt = false; (void)has_bone_wgt;
    bool is_character = false;
    int pos_attr_hint = -1;
    int norm_attr_hint = -1;
    int fallback_norm_attr = -1;
    int bone_idx_attr = -1;
    int bone_wgt_attr = -1;
    uint32_t natt = st.nattrib < 32 ? (uint32_t)st.nattrib : 32u;
    for (uint32_t i = 0; i < natt; i++) {
        if (!(pr->vi->attr_mask & (1u << i))) continue;
        uint32_t a = st.attrib[i];
        uint32_t fmt = a & 0xFF;
        uint32_t sn = (a >> 8) & 0x1F;
        uint32_t off = a >> 13;
        uint32_t stride = sn < (uint32_t)st.nstream ? st.stream[sn][0] : 0;

        // Genuine bone index formats: UINT8/SINT8/UINT16/SINT16/UINT32/SINT32 or UI2F/I2F
        if (fmt == 0x27 || fmt == 0x28 || fmt == 0x2C || fmt == 0x0F || fmt == 0x10 ||
            fmt == 0x14 || fmt == 0x15 || fmt == 0x03 || fmt == 0x04 || fmt == 0x08 ||
            fmt == 0x09 || fmt == 0x63 || fmt == 0x64 || fmt == 0x65 || fmt == 0x66 ||
            fmt == 0x57 || fmt == 0x58 || fmt == 0x59 || fmt == 0x5A || fmt == 0x51 ||
            fmt == 0x52 || fmt == 0x53 || fmt == 0x54 || (fmt == 0x2D && off > 0)) {
            has_bone_idx = true;
            if (bone_idx_attr < 0) bone_idx_attr = (int)i;
        }
        // Genuine bone weight candidates (only valid when paired with bone indices)
        if (fmt == 0x25 || fmt == 0x2A || fmt == 0x0D || fmt == 0x12) {
            has_bone_wgt = true;
            if (bone_wgt_attr < 0) bone_wgt_attr = (int)i;
        }
        if (stride >= 48 || (fmt == 0x22 && off >= 24)) is_character = true;

        if (pos_attr_hint < 0 && off == 0 &&
            (fmt == 0x22 || fmt == 0x2E || fmt == 0x2D || fmt == 0x29 || fmt == 0x2B || fmt == 0x1D || fmt == 0x1F)) {
            pos_attr_hint = (int)i;
        } else if (norm_attr_hint < 0 && (int)i != pos_attr_hint &&
                   (fmt == 0x69 || fmt == 0x22 || fmt == 0x1F || fmt == 0x1D || fmt == 0x29 || fmt == 0x2B || fmt == 0x26 || fmt == 0x1A)) {
            norm_attr_hint = (int)i;
        } else if (fallback_norm_attr < 0 && (int)i != pos_attr_hint && fmt == 0x25) {
            fallback_norm_attr = (int)i;
        }
    }
    if (norm_attr_hint < 0 && fallback_norm_attr >= 0) norm_attr_hint = fallback_norm_attr;

    bool has_bones = has_bone_idx;
    if (!has_bones) {
        bone_idx_attr = -1;
        bone_wgt_attr = -1;
    } else if (bone_wgt_attr < 0) {
        // Look for float4/half4 bone weights on skinned meshes
        for (uint32_t i = 0; i < natt; i++) {
            if (!(pr->vi->attr_mask & (1u << i)) || (int)i == pos_attr_hint || (int)i == norm_attr_hint || (int)i == bone_idx_attr) continue;
            uint32_t fmt = st.attrib[i] & 0xFF;
            if (fmt == 0x2E || fmt == 0x29 || fmt == 0x2B || fmt == 0x22) {
                bone_wgt_attr = (int)i;
                break;
            }
        }
    }
    if (has_bones) is_character = true;
    if (is_character) g_ryza_character_draw_count++;

    // Fast deformation pre-check on vertex 0 before taking any lock or copying 8KB GLSL.
    // Note: KTGL static world-space environment meshes use centimeter/millimeter units (e.g. |pos| ~ 55,000 = 55m),
    // whereas character/skinned meshes are in local model space (|pos| < 5,000).
    float pos_limit = is_character ? 10000.0f : 500000.0f;
    bool is_deformed = false;
    if (pos_attr_hint >= 0) {
        uint32_t a = st.attrib[pos_attr_hint];
        uint32_t fmt = a & 0xFF;
        uint32_t sn = (a >> 8) & 0x1F;
        uint32_t off = a >> 13;
        uint32_t elem_sz = ryza_fmt_byte_size(fmt);
        if (sn < 16 && st.vbuf[sn].addr && (uint64_t)off + elem_sz <= st.vbuf[sn].size &&
            ryza_guest_readable(st.vbuf[sn].addr + off, elem_sz)) {
            float p0[4];
            if (ryza_decode_pos(fmt, (const void *)(uintptr_t)(st.vbuf[sn].addr + off), p0)) {
                if (!isfinite(p0[0]) || !isfinite(p0[1]) || !isfinite(p0[2]) ||
                    fabsf(p0[0]) > pos_limit || fabsf(p0[1]) > pos_limit || fabsf(p0[2]) > pos_limit) {
                    is_deformed = true;
                }
            }
        }
    }

    // Throttle heavy slot capture: separate per-frame quotas for character vs static draws
    // so early-frame static meshes (Stride=16) never starve character draws later in the frame.
    uint64_t cur_frame = renderer_present_count();
    static struct { uint64_t vs, fs, frame; uint32_t mask; } cap_seen[64];
    static uint64_t cap_cur_frame = ~0ull;
    static uint32_t cap_char_in_frame = 0;
    static uint32_t cap_env_in_frame = 0;
    if (g_ryza_captured_draw_count == 0) memset(cap_seen, 0, sizeof(cap_seen));
    if (cap_cur_frame != cur_frame) {
        cap_cur_frame = cur_frame;
        cap_char_in_frame = 0;
        cap_env_in_frame = 0;
    }
    if (!is_deformed) {
        if (is_character) {
            if (cap_char_in_frame >= 4) return;
        } else {
            if (cap_env_in_frame >= 2) return;
        }
        uint64_t vs_c = (uint64_t)pr->code[0], fs_c = (uint64_t)pr->code[1];
        uint32_t am = pr->vi->attr_mask;
        for (int c = 0; c < 64; c++) {
            if (cap_seen[c].vs == vs_c && cap_seen[c].fs == fs_c && cap_seen[c].mask == am &&
                cur_frame - cap_seen[c].frame < 300) {
                return;
            }
        }
        int dst_c = -1;
        for (int c = 0; c < 64; c++) {
            if (cap_seen[c].vs == vs_c && cap_seen[c].fs == fs_c && cap_seen[c].mask == am) { dst_c = c; break; }
            if (dst_c < 0 && (!cap_seen[c].vs || cur_frame - cap_seen[c].frame >= 300)) dst_c = c;
        }
        if (dst_c < 0) dst_c = (int)(g_ryza_3d_draw_count & 63u);
        cap_seen[dst_c].vs = vs_c;
        cap_seen[dst_c].fs = fs_c;
        cap_seen[dst_c].mask = am;
        cap_seen[dst_c].frame = cur_frame;
        if (is_character) cap_char_in_frame++;
        else cap_env_in_frame++;
    }

    ryza_capture_lock();
    RyzaDrawForensic *d = ryza_allocate_capture_slot(icount, pr->vi->attr_mask, has_bones, is_character, is_deformed);
    if (!d) {
        ryza_capture_unlock();
        return;
    }

    d->frame = cur_frame;
    d->draw_idx = (uint32_t)stat_draws;
    d->vs_code = (uint64_t)pr->code[0];
    d->fs_code = (uint64_t)pr->code[1];
    d->fs_hash = (uint64_t)g_cur_fs_hash;
    d->attr_mask = pr->vi->attr_mask;
    d->nattrib = st.nattrib;
    d->nstream = st.nstream;
    d->itype = itype;
    d->icount = icount;
    d->iaddr = iaddr;
    d->base_vertex = base_vertex;
    if (pr->vi->msl) {
        strncpy(d->vs_glsl, pr->vi->msl, sizeof(d->vs_glsl) - 1);
        d->vs_glsl[sizeof(d->vs_glsl) - 1] = '\0';
    }

    int pos_attr = -1;
    int norm_attr = norm_attr_hint;
    for (uint32_t i = 0; i < natt; i++) {
        if (!(pr->vi->attr_mask & (1u << i))) continue;
        uint32_t a = st.attrib[i];
        uint32_t sn = (a >> 8) & 0x1F;
        uint32_t fmt = a & 0xFF;
        d->attrs[i].stream = (uint8_t)sn;
        d->attrs[i].nvn_fmt = (uint8_t)fmt;
        d->attrs[i].vk_fmt = pk ? (uint8_t)pk->attr_fmt[i] : (uint8_t)vertex_format(fmt);
        d->attrs[i].kind = (uint8_t)attr_kind(fmt);
        d->attrs[i].was_converted = (pk && sn < 16 && ((pk->conv_streams >> sn) & 1u)) ? 1 : 0;
        d->attrs[i].off = a >> 13;
        d->attrs[i].stride = sn < (uint32_t)st.nstream ? st.stream[sn][0] : 0;
        if (sn < 16) {
            d->attrs[i].buf_addr = st.vbuf[sn].addr;
            d->attrs[i].buf_size = st.vbuf[sn].size;
            uint32_t elem_sz = ryza_fmt_byte_size(fmt);
            if (st.vbuf[sn].addr && st.vbuf[sn].size >= (uint64_t)d->attrs[i].off + elem_sz) {
                uint64_t avail = st.vbuf[sn].size - d->attrs[i].off;
                size_t cp = avail >= 16 ? 16 : (size_t)avail;
                uint64_t src_addr = st.vbuf[sn].addr + d->attrs[i].off;
                if (ryza_guest_readable(src_addr, cp)) {
                    memcpy(d->attrs[i].raw_data, (const void *)(uintptr_t)src_addr, cp);
                    ryza_decode_attr_typed(fmt, 0, (const void *)(uintptr_t)src_addr, d->attrs[i].float_data);
                }
            }
        }
        if (pos_attr < 0 && d->attrs[i].off == 0 &&
            (fmt == 0x22 || fmt == 0x2E || fmt == 0x21 || fmt == 0x2D || fmt == 0x29 || fmt == 0x2B || fmt == 0x1D || fmt == 0x1F)) {
            pos_attr = (int)i;
        }
    }
    if (pos_attr < 0) pos_attr = pos_attr_hint >= 0 ? pos_attr_hint : ((pr->vi->attr_mask & 2u) ? 1 : 0);

    d->cull_mode = (uint32_t)st.poly[0];
    d->front_face = (uint32_t)st.poly[1];
    d->depth_test = (uint32_t)st.ds[0];
    d->depth_write = (uint32_t)st.ds[1];
    d->depth_compare_op = (uint32_t)st.ds[2];

    // Accurate Maxwell constant bank recording (c1 = compiler consts, c3+u = st.ubuf[0][u]).
    // Never alias cbuf1_addr onto cbuf3_addr.
    NvnShaderStage *vss = st_stage(0);
    if (st.ubuf[0][0].addr && st.ubuf[0][0].size >= 64 &&
        ryza_guest_readable(st.ubuf[0][0].addr, sizeof(d->cbuf1_sample))) {
        d->cbuf1_bank = 3;
        d->cbuf1_addr = st.ubuf[0][0].addr;
        d->cbuf1_size = (uint32_t)st.ubuf[0][0].size;
        memcpy(d->cbuf1_sample, (const void *)(uintptr_t)d->cbuf1_addr, sizeof(d->cbuf1_sample));
    } else if (vss && vss->code_addr && vss->const_offset && vss->const_size >= 64 &&
               ryza_guest_readable(vss->code_addr + vss->const_offset, sizeof(d->cbuf1_sample))) {
        d->cbuf1_bank = 1;
        d->cbuf1_addr = vss->code_addr + vss->const_offset;
        d->cbuf1_size = vss->const_size;
        memcpy(d->cbuf1_sample, (const void *)(uintptr_t)d->cbuf1_addr, sizeof(d->cbuf1_sample));
    }

    int bone_ubuf = -1;
    for (int u = 1; u < 6; u++) {
        if (st.ubuf[0][u].addr && st.ubuf[0][u].addr != d->cbuf1_addr && st.ubuf[0][u].size >= 128 &&
            ryza_guest_readable(st.ubuf[0][u].addr, sizeof(d->cbuf3_sample))) {
            if (bone_ubuf < 0 || st.ubuf[0][u].size > st.ubuf[0][bone_ubuf].size) {
                bone_ubuf = u;
            }
        }
    }
    if (bone_ubuf >= 0) {
        d->cbuf3_bank = (uint8_t)(3 + bone_ubuf);
        d->cbuf3_addr = st.ubuf[0][bone_ubuf].addr;
        d->cbuf3_size = (uint32_t)st.ubuf[0][bone_ubuf].size;
        memcpy(d->cbuf3_sample, (const void *)(uintptr_t)d->cbuf3_addr, sizeof(d->cbuf3_sample));
    }

    bool has_mvp = d->cbuf1_addr && d->cbuf1_size >= 64 && ryza_mat4_finite_nonzero(d->cbuf1_sample);

    uint32_t isz = (itype == 0) ? 1u : (itype == 1) ? 2u : 4u;
    uint32_t scan_count = count > 256 ? 256 : count;
    if (iaddr && scan_count > 0 && ryza_guest_readable(iaddr, (uint64_t)scan_count * isz)) {
        const void *isrc = (const void *)(uintptr_t)iaddr;
        uint32_t restart_val = (isz == 1) ? 0xFFu : (isz == 2) ? 0xFFFFu : 0xFFFFFFFFu;
        uint32_t min_idx = 0xFFFFFFFFu, max_idx = 0;
        for (uint32_t i = 0; i < scan_count && i < 16; i++) {
            d->raw_indices[i] = ryza_read_index(isrc, isz, i);
        }
        for (uint32_t i = 0; i < scan_count; i++) {
            uint32_t val = ryza_read_index(isrc, isz, i);
            if (st.prim_restart && val == restart_val) continue;
            if (val < min_idx) min_idx = val;
            if (val > max_idx) max_idx = val;
        }
        if (min_idx > max_idx) min_idx = max_idx = 0;
        d->min_idx = min_idx;
        d->max_idx = max_idx;

        uint32_t first0 = (st.prim_restart && d->raw_indices[0] == restart_val) ? min_idx : d->raw_indices[0];
        uint32_t first1 = (1 < scan_count && !(st.prim_restart && d->raw_indices[1] == restart_val)) ? d->raw_indices[1] : first0;
        uint32_t first2 = (2 < scan_count && !(st.prim_restart && d->raw_indices[2] == restart_val)) ? d->raw_indices[2] : first0;

        uint32_t sample_indices[6] = {
            min_idx, min_idx + (max_idx - min_idx) / 2u, max_idx, first0, first1, first2
        };
        d->num_samples = 6;
        for (uint32_t s = 0; s < 6; s++) {
            int64_t real_vidx = (int64_t)sample_indices[s] + (int64_t)base_vertex;
            uint32_t vidx = real_vidx > 0 ? (uint32_t)real_vidx : 0u;
            RyzaVertexSample *vs = &d->samples[s];
            vs->vertex_idx = vidx;
            vs->pos[3] = 1.0f;
            for (uint32_t a = 0; a < natt; a++) {
                if (!(pr->vi->attr_mask & (1u << a))) continue;
                uint32_t sn = (st.attrib[a] >> 8) & 0x1F;
                uint32_t off = st.attrib[a] >> 13;
                uint32_t stride = sn < (uint32_t)st.nstream ? st.stream[sn][0] : 0;
                uint32_t afmt = st.attrib[a] & 0xFF;
                uint32_t elem_sz = ryza_fmt_byte_size(afmt);
                if (sn < 16 && st.vbuf[sn].addr && st.vbuf[sn].size > 0 && stride > 0) {
                    uint64_t rel = (uint64_t)off + (uint64_t)vidx * stride;
                    if (rel <= st.vbuf[sn].size && elem_sz <= st.vbuf[sn].size - rel) {
                        uint64_t attr_addr = st.vbuf[sn].addr + rel;
                        uint64_t avail = st.vbuf[sn].size - rel;
                        if (ryza_guest_readable(attr_addr, elem_sz)) {
                            const void *ap = (const void *)(uintptr_t)attr_addr;
                            float decoded[4];
                            ryza_decode_attr_typed(afmt, 0, ap, decoded);
                            if (a < 8) memcpy(vs->attr_raw[a], decoded, sizeof(decoded));
                            if ((int)a == pos_attr) {
                                memcpy(vs->pos, decoded, sizeof(vs->pos));
                            } else if ((int)a == norm_attr) {
                                if (afmt == 0x25) {
                                    // Unpack R8G8B8A8_UNORM packed normal [0..1] -> [-1..1]
                                    vs->norm[0] = decoded[0] * 2.0f - 1.0f;
                                    vs->norm[1] = decoded[1] * 2.0f - 1.0f;
                                    vs->norm[2] = decoded[2] * 2.0f - 1.0f;
                                    vs->norm[3] = decoded[3];
                                } else {
                                    memcpy(vs->norm, decoded, sizeof(vs->norm));
                                }
                            }

                            if ((int)a == bone_idx_attr) {
                                if ((afmt == 0x27 || afmt == 0x28 || afmt == 0x63 || afmt == 0x64) && avail >= 4) {
                                    const uint8_t *b = (const uint8_t *)ap;
                                    vs->bone_indices[0] = b[0]; vs->bone_indices[1] = b[1];
                                    vs->bone_indices[2] = b[2]; vs->bone_indices[3] = b[3];
                                } else if ((afmt == 0x2C || afmt == 0x2D || afmt == 0x65 || afmt == 0x66) && avail >= 8) {
                                    const uint16_t *b = (const uint16_t *)ap;
                                    vs->bone_indices[0] = b[0]; vs->bone_indices[1] = b[1];
                                    vs->bone_indices[2] = b[2]; vs->bone_indices[3] = b[3];
                                } else {
                                    vs->bone_indices[0] = (uint32_t)(decoded[0] >= 0.0f ? decoded[0] + 0.5f : 0.0f);
                                    vs->bone_indices[1] = (uint32_t)(decoded[1] >= 0.0f ? decoded[1] + 0.5f : 0.0f);
                                    vs->bone_indices[2] = (uint32_t)(decoded[2] >= 0.0f ? decoded[2] + 0.5f : 0.0f);
                                    vs->bone_indices[3] = (uint32_t)(decoded[3] >= 0.0f ? decoded[3] + 0.5f : 0.0f);
                                }
                            } else if ((int)a == bone_wgt_attr) {
                                memcpy(vs->bone_weights, decoded, sizeof(vs->bone_weights));
                            }
                        }
                    }
                }
            }
            float eval_pos[4] = { vs->pos[0], vs->pos[1], vs->pos[2], 1.0f };
            if (has_mvp) {
                float col_res[4], row_res[4];
                ryza_mat4_mul_vec(d->cbuf1_sample, eval_pos, false, col_res);
                ryza_mat4_mul_vec(d->cbuf1_sample, eval_pos, true, row_res);
                bool use_row = (!isfinite(col_res[3]) || col_res[3] <= 0.0001f) && isfinite(row_res[3]) && row_res[3] > 0.0001f;
                const float *chosen = use_row ? row_res : col_res;
                memcpy(vs->clip_pos, chosen, sizeof(vs->clip_pos));
            } else {
                vs->clip_pos[0] = eval_pos[0];
                vs->clip_pos[1] = eval_pos[1];
                vs->clip_pos[2] = eval_pos[2];
                vs->clip_pos[3] = 1.0f;
            }
            bool pos_finite = isfinite(vs->pos[0]) && isfinite(vs->pos[1]) && isfinite(vs->pos[2]);
            bool clip_finite = isfinite(vs->clip_pos[0]) && isfinite(vs->clip_pos[1]) && isfinite(vs->clip_pos[2]) && isfinite(vs->clip_pos[3]);
            vs->w_valid = pos_finite && clip_finite && (vs->clip_pos[3] > 0.0001f);
            float ndc_x = vs->w_valid ? fabsf(vs->clip_pos[0] / vs->clip_pos[3]) : 0.0f;
            float ndc_y = vs->w_valid ? fabsf(vs->clip_pos[1] / vs->clip_pos[3]) : 0.0f;
            bool clip_sane = !has_mvp || (vs->w_valid && ndc_x <= 25.0f && ndc_y <= 25.0f);
            bool extreme_pos = !pos_finite ||
                               fabsf(vs->pos[0]) > pos_limit || fabsf(vs->pos[1]) > pos_limit || fabsf(vs->pos[2]) > pos_limit ||
                               (!is_character && !clip_sane && (fabsf(vs->pos[0]) > 50000.0f || fabsf(vs->pos[1]) > 50000.0f || fabsf(vs->pos[2]) > 50000.0f));
            vs->is_corrupted = extreme_pos;
            if (vs->is_corrupted) d->is_deformed = true;
        }
    }

    uint32_t dump_draw_idx = d->draw_idx;
    bool trigger_dump = d->is_deformed;
    ryza_capture_unlock();

    static bool s_auto_dumped = false;
    if (trigger_dump && !s_auto_dumped) {
        s_auto_dumped = true;
        fprintf(stderr, "[RYZA-FORENSIC] AUTO-DUMP QUEUED: Genuine vertex anomaly on Draw %u!\n", dump_draw_idx);
        ryza_request_auto_dump(dump_draw_idx);
    }
}

static void debug_draw(Prog *pr, CmdRec *r, bool indexed) {
    LOG("[draw] %s inst %llu mode %llu count %llu prog vs=%llx fs=%llx | vs cb %#x fs cb %#x | rt %d", indexed ? "e" : "a",
        (unsigned long long)(indexed ? r->x[6] : r->x[4]), (unsigned long long)r->x[0], (unsigned long long)r->x[2],
        (unsigned long long)st.program->stages[0].code_addr, (unsigned long long)st.program->stages[1].code_addr,
        pr->vi->cbuf_mask, pr->fi->cbuf_mask, st.rt.ncolor);
    for (int i = 0; i < st.rt.ncolor; i++)
        if (st.rt.color[i]) LOG(" %ux%u/f%#x@%llx(%p)", st.rt.color[i]->width, st.rt.color[i]->height, st.rt.color[i]->format,
                                (unsigned long long)st.rt.color[i]->addr, (void *)st.rt.color[i]);
    if (st.rt.depth) LOG(" d%#x %p", st.rt.depth->format, (void *)st.rt.depth);
    LOG(" | vp %.0f %.0f %.0f %.0f | attrs %#x blend %#x ds %02x%02x%02x poly %02x%02x chmask %08x\n", st.viewport[0][0], st.viewport[0][1],
        st.viewport[0][2], st.viewport[0][3], pr->vi->attr_mask, st.color_state[0], st.ds[0], st.ds[1], st.ds[2], st.poly[0], st.poly[1],
        st.channel_mask);
    if (st.color_state[0] & 1)  // (target 0's blend: srcC dstC srcA dstA eqC eqA, as BlendState stores them)
        LOG("[draw]   blend0 %u %u %u %u eq %u %u color %.3f %.3f %.3f %.3f\n", st.blend[0][1], st.blend[0][2],
            st.blend[0][3], st.blend[0][4], st.blend[0][5], st.blend[0][6], st.blend_color[0], st.blend_color[1],
            st.blend_color[2], st.blend_color[3]);
    if (getenv("LARECOMP_DEBUG_TEXSTATE"))  // vertex attributes: guest format, stream, offset, stride
        for (int i = 0; i < 32; i++)
            if (pr->vi->attr_mask & (1u << i)) {
                uint32_t a = i < st.nattrib ? st.attrib[i] : 0;
                uint32_t sn = (a >> 8) & 0x1F;
                LOG("[draw]   attr%d: fmt %#x stream %u off %u stride %u divisor %u buffer %llx size %llu\n", i, a & 0xFF, sn, a >> 13,
                    sn < (uint32_t)st.nstream ? st.stream[sn][0] : 0, sn < (uint32_t)st.nstream ? st.stream[sn][1] : 0,
                    sn < 16 ? (unsigned long long)st.vbuf[sn].addr : 0ull, sn < 16 ? (unsigned long long)st.vbuf[sn].size : 0ull);
            }
    if (getenv("LARECOMP_DEBUG_DATA")) {  // vertex streams 0-1 and fragment cbufs: the first floats (=2: vertex cbufs whole)
        int full = atoi(getenv("LARECOMP_DEBUG_DATA")) >= 2;
        LOG("[draw]   depth range %.9g %.9g offset enables %#x factor %.9g units %.9g clamp %.9g\n",
            st.depth_range[0][0], st.depth_range[0][1], st.poly[3], st.poly_offset[0], st.poly_offset[1], st.poly_offset[2]);
        for (int c = 0; c < 18; c++) {
            if (!((pr->vi->cbuf_mask >> c) & 1)) continue;
            Range r = c >= 3 ? st.ubuf[0][c - 3] : (Range){0, 0};
            NvnShaderStage *vss_d = st_stage(0);
            if (c == 1 && vss_d) r = (Range){vss_d->code_addr + vss_d->const_offset,
                                  vss_d->const_size};
            if (!r.addr) continue;
            const float *u = (const float *)(uintptr_t)r.addr;
            LOG("[draw]   vcb%d %llx size %u:", c, (unsigned long long)r.addr, (unsigned)r.size);
            for (int k = 0; k < (full ? 16384 : 160) && k * 4 < (int)r.size; k++) LOG(" %.9g", u[k]);
            LOG("\n");
        }
        for (int i = 0; full && i < 32 && i < st.nattrib; i++) {  // integer attributes (bone indices): their range
            uint32_t a = st.attrib[i], f = a & 0xFF, sn = (a >> 8) & 0x1F, n = f == 0x27 ? 4 : f == 0x0F ? 2 : f == 0x03 ? 1 : 0;
            if (!(pr->vi->attr_mask & (1u << i)) || sn >= 16 || sn >= (uint32_t)st.nstream || !st.vbuf[sn].addr) continue;
            uint64_t stride = st.stream[sn][0], nv = stride ? st.vbuf[sn].size / stride : 0;
            const uint8_t *p = (const uint8_t *)(uintptr_t)st.vbuf[sn].addr + (a >> 13);
            if (f == 0x25 || f == 0x0D) {  // (weights: vertices whose weights add up to nothing)
                uint32_t w = f == 0x25 ? 4 : 2;
                uint64_t z = 0, off3 = 0, off4 = 0;
                for (uint64_t v = 0; v < nv; v++) {
                    unsigned s = 0, s3 = 0;
                    for (uint32_t k = 0; k < w; k++) s += p[v * stride + k], s3 += k < 3 ? p[v * stride + k] : 0;
                    z += s == 0;
                    off4 += s < 252 || s > 258;
                    if (w != 4 || (s3 >= 252 && s3 <= 258)) continue;
                    if (off3++ < 4) {  // (the vertex's whole record: its indices beside)
                        LOG("[draw]   attr%d vertex %llu:", i, (unsigned long long)v);
                        for (uint64_t k = 0; k < stride && k < 16; k++) LOG(" %u", ((const uint8_t *)(uintptr_t)st.vbuf[sn].addr)[v * stride + k]);
                        LOG("\n");
                    }
                }
                LOG("[draw]   attr%d unorm: %llu vertices, %llu with all-zero weights, %llu whose first 3 don't add to 1, %llu all 4\n",
                    i, (unsigned long long)nv, (unsigned long long)z, (unsigned long long)off3, (unsigned long long)off4);
                continue;
            }
            if (!n) continue;
            unsigned mx = 0, hist[256] = {0};
            for (uint64_t v = 0; v < nv; v++)
                for (uint32_t k = 0; k < n; k++) { unsigned b = p[v * stride + k]; hist[b]++; if (b > mx) mx = b; }
            LOG("[draw]   attr%d ints: %llu vertices, max %u, values used:", i, (unsigned long long)nv, mx);
            for (unsigned b = 0; b < 256; b++) if (hist[b]) LOG(" %u", b);
            LOG("\n");
        }
        for (int s = 0; s < 8; s++) {  // (2 to 7: per-instance streams - a particle's own values)
            if (!st.vbuf[s].addr) continue;
            const float *v = (const float *)(uintptr_t)st.vbuf[s].addr;
            LOG("[draw]   vbuf%d %llx size %llu:", s, (unsigned long long)st.vbuf[s].addr, (unsigned long long)st.vbuf[s].size);
            for (int k = 0; k < 16 && (s < 2 || (uint64_t)k * 4 < st.vbuf[s].size); k++) LOG(" %.4g", v[k]);
            LOG("\n");
        }
        for (int k = 0; k < 4; k++)  // the vertex stage's storage buffers (LDG / STG through driver cb0 0x110..)
            if (st.sbuf[0][k].addr) {
                const uint32_t *u = (const uint32_t *)(uintptr_t)st.sbuf[0][k].addr;
                LOG("[draw]   vsbuf%d %llx size %llu:", k, (unsigned long long)st.sbuf[0][k].addr, (unsigned long long)st.sbuf[0][k].size);
                for (int j = 0; j < 32 && j * 4 < (int)st.sbuf[0][k].size; j++) LOG(" %08x", u[j]);
                LOG("\n");
            }
        for (int c = 0; c < 18; c++) {
            if (!((pr->fi->cbuf_mask >> c) & 1)) continue;
            Range r = c >= 3 ? st.ubuf[1][c - 3] : (Range){0, 0};  // (hardware bank c: ubuf[c - 3]; 1: the shader's own)
            NvnShaderStage *fss_d = st_stage(1);
            if (c == 1 && fss_d) r = (Range){fss_d->code_addr + fss_d->const_offset,
                                  fss_d->const_size};
            if (!r.addr) continue;
            const float *u = (const float *)(uintptr_t)r.addr;
            LOG("[draw]   fcb%d %llx size %u:", c, (unsigned long long)r.addr, (unsigned)r.size);
            for (int k = 0; k < 96 && k * 4 < (int)r.size; k++) LOG(" %.6g", u[k]);
            LOG("\n");
        }
    }
    for (int i = 0; i < pr->vi->ntex && i < 64 && getenv("LARECOMP_DEBUG_TEXSTATE"); i++) {  // vertex textures
        NvnTexture *t = shader_texture_object(0, &pr->vi->tex[i]);
        const TexBackend *b = t ? (const TexBackend *)t->backend : NULL;
        if (!t) { LOG("[draw]   vtex%d: none\n", i); continue; }
        uint64_t n = t->layout.fmt && t->addr ? tegra_total_size(&t->layout) : 0, nz = 0;
        for (uint64_t k = 0; k < n; k += 64) nz += ((const uint8_t *)(uintptr_t)t->addr)[k] != 0;
        LOG("[draw]   vtex%d: %p %ux%ux%u f%#x target %u flags %#x addr %llx: image %d gpu_owned %d uploaded %d dynamic %d, guest nonzero %llu/%llu\n",
            i, (void *)t, t->width, t->height, t->depth, t->format, t->target, t->flags, (unsigned long long)t->addr, b != NULL,
            b ? b->gpu_owned : 0, b ? b->uploaded : 0, b ? b->dynamic : 0, (unsigned long long)nz, (unsigned long long)(n + 63) / 64);
    }
    for (int i = 0; i < pr->fi->ntex && i < 64; i++) {  // fragment textures: guest size / format, allocation, scale
        NvnTexture *t = shader_texture_object(1, &pr->fi->tex[i]);
        const TexBackend *b = t ? (const TexBackend *)t->backend : NULL;
        if (!t) {
            const ShaderTexture *stx = &pr->fi->tex[i];
            int slot = ((int)stx->handle_offset - 0x20) / 8;
            uint64_t h = shader_texture_handle(1, stx);
            LOG("[draw]   tex%d: none (handle offset %#x slot %d bindless %d c%u[%#x] (ubuf %llx size %llu) handle %llx, pool %d entries, type %d)\n",
                i, stx->handle_offset, slot, stx->bindless, stx->bindless_cbuf, stx->bindless_offset,
                stx->bindless_cbuf >= 3 && stx->bindless_cbuf < 21 ? (unsigned long long)st.ubuf[1][stx->bindless_cbuf - 3].addr : 0ull,
                stx->bindless_cbuf >= 3 && stx->bindless_cbuf < 21 ? (unsigned long long)st.ubuf[1][stx->bindless_cbuf - 3].size : 0ull, (unsigned long long)h,
                st.tpool ? st.tpool->count : -1, stx->type);
            continue;
        }
        LOG("[draw]   tex%d: %p %ux%u f%#x @%llx lv %u -> %ux%u scale %.4f %.4f%s%s\n", i, (void *)t, t->width, t->height, t->format,
            (unsigned long long)t->addr, b ? b->levels : 0, b ? b->width : 0, b ? b->height : 0, b ? b->sx : 0, b ? b->sy : 0,
            b && b->scalable ? " scalable" : "", b && b->presented ? " presented" : "");
        {   // LARECOMP_DUMP_SAMPLED=<w>x<h>:<hex nvn format>: that sampled texture's every layer, level 0, raw (once a
            // debug frame, after the current pass: build/sampled_<w>x<h>_L<layer>.raw)
            // (<w>x<h>:<format>@<hex address>: only the one at that address)
            static int dw = -1, dh, df;
            static unsigned long long da;
            if (dw < 0) { dw = 0; const char *e = getenv("LARECOMP_DUMP_SAMPLED"); if (e) sscanf(e, "%dx%d:%x@%llx", &dw, &dh, &df, &da); }
            extern TexBackend *g_dump_sampled;
            static uint64_t dumped_frame = ~0ull;
            if (dw && b && (int)t->width == dw && (int)t->height == dh && (int)t->format == df && (!da || t->addr == da) &&
                dumped_frame != renderer_present_count()) {
                dumped_frame = renderer_present_count();
                g_dump_sampled = b;
            }
        }
        if (getenv("LARECOMP_DEBUG_TEXSTATE") && !b) {
            uint64_t n = t->layout.fmt && t->addr ? tegra_total_size(&t->layout) : 0, nz = 0;
            for (uint64_t k = 0; k < n; k += 64) nz += ((const uint8_t *)(uintptr_t)t->addr)[k] != 0;
            LOG("[draw]     no image yet: stride %llu flags %#x addr %llx levels %u layout bh %u, guest bytes nonzero %llu/%llu\n",
                (unsigned long long)t->stride, t->flags, (unsigned long long)t->addr, t->levels, t->layout.block_height_log2, (unsigned long long)nz, (unsigned long long)(n + 63) / 64);
        }
        if (getenv("LARECOMP_DEBUG_TEXSTATE") && b && t->addr) {  // where its texels come from: the CPU's memory or GPU work
            uint64_t n = t->layout.fmt ? tegra_total_size(&t->layout) : 0, nz = 0;
            for (uint64_t k = 0; k < n; k += 64) nz += ((const uint8_t *)(uintptr_t)t->addr)[k] != 0;
            LOG("[draw]     flags %#x addr %llx size %llu: gpu_owned %d uploaded %d dynamic %d, guest bytes nonzero %llu/%llu\n",
                t->flags, (unsigned long long)t->addr, (unsigned long long)n, b->gpu_owned, b->uploaded, b->dynamic,
                (unsigned long long)nz, (unsigned long long)(n + 63) / 64);
            const NvnTexEntry *te = shader_texture_entry(1, &pr->fi->tex[i]);
            LOG("[draw]     target %u depth %u layers %u swizzle %u %u %u %u | view %d setmask %#x swizzle %u %u %u %u levels %u+%u "
                "layers %u+%u format %#x target %u ds %u | shader type %d\n",
                t->target, t->depth, b->layers, t->swizzle[0], t->swizzle[1], t->swizzle[2], t->swizzle[3], te ? te->has_view : -1,
                te && te->has_view ? te->view.setmask : 0, te ? te->view.swizzle[0] : 0, te ? te->view.swizzle[1] : 0,
                te ? te->view.swizzle[2] : 0, te ? te->view.swizzle[3] : 0, te ? te->view.base_level : 0, te ? te->view.num_levels : 0,
                te ? te->view.min_layer : 0, te ? te->view.num_layers : 0, te ? te->view.format : 0, te ? te->view.target : 0,
                te ? te->view.ds_mode : 0, pr->fi->tex[i].type);
            uint64_t sh = shader_texture_handle(1, &pr->fi->tex[i]);
            uint32_t tsc = (uint32_t)(sh >> 20) & 0xFFF;
            if (st.spool && tsc < (uint32_t)st.spool->count) {
                const NvnSamplerDesc *sd = &((const NvnSamplerDesc *)st.spool->entries)[tsc];
                LOG("[draw]     sampler %u (handle %llx): min %u mag %u wrap %u %u lod %.3f..%.3f bias %.3f aniso %.1f compare %u/%u border %g %g %g %g\n", tsc,
                    (unsigned long long)sh, sd->min_filter,
                    sd->mag_filter, sd->wrap[0], sd->wrap[1], sd->lod_min, sd->lod_max, sd->lod_bias, sd->max_aniso, sd->compare_mode, sd->compare_func,
                    sd->border[0], sd->border[1], sd->border[2], sd->border[3]);
            }
        }
    }
}

// ================================================================== texture copies
typedef struct { uint64_t tex; NvnTextureView view; uint8_t has_view; int32_t region[6]; } TexRefRec;

static void copy_region_dims(NvnTexture *t, const TexRefRec *ref, const FormatInfo **fi, int32_t rg[6], int *level,
                             uint64_t *row, uint64_t *img) {
    *fi = nvn_format_info(t->format);
    memcpy(rg, ref->region, sizeof ref->region);
    if (!rg[3]) rg[3] = (int32_t)t->width;
    if (!rg[4]) rg[4] = (int32_t)t->height;
    if (!rg[5]) rg[5] = 1;
    *level = ref->has_view && (ref->view.setmask & 1) ? ref->view.base_level : 0;
    uint32_t wb = ((uint32_t)rg[3] + (*fi)->bw - 1) / (*fi)->bw, hb = ((uint32_t)rg[4] + (*fi)->bh - 1) / (*fi)->bh;
    *row = st.copy_row_stride ? st.copy_row_stride : (uint64_t)wb * (*fi)->bpb;
    *img = st.copy_image_stride ? st.copy_image_stride : *row * hb;
}

static void copy_buffer_to_texture(uint64_t src, const TexRefRec *dst) {
    snap_reason = "buf2tex"; snapshots_invalidate(NULL);
    NvnTexture *t = (NvnTexture *)(uintptr_t)dst->tex;
    {   extern uint64_t nvn_watch_texaddr(void);
        uint64_t wa = nvn_watch_texaddr();
        if (wa && t && t->addr <= wa && wa < t->addr + tegra_total_size(&t->layout))
            LOG("[watch] frame %llu: buffer %llx -> texture %ux%ux%u f%#x region %d %d %d %d %d %d\n", (unsigned long long)renderer_present_count(),
                (unsigned long long)src, t->width, t->height, t->depth, t->format, dst->region[0], dst->region[1], dst->region[2],
                dst->region[3], dst->region[4], dst->region[5]);
    }
    if (!t || !src) return;
    alias_before_write(t, 0, "upload");
    vk_end_pass();
    const FormatInfo *fi;
    int32_t rg[6];
    int level;
    uint64_t row, img;
    copy_region_dims(t, dst, &fi, rg, &level, &row, &img);
    if (!fi || !fi->bpb) return;
    TexBackend *b = vk_tex(t, false);  // prior CPU contents uploaded first
    renderer_mark_gpu_owned(t);
    if (b->aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) return;
    if (b->astc_bw) {  // (blocks would need the CPU decode: not seen in the game yet)
        static int nlog;
        if (nlog++ < 5) LOG("[vk] buffer -> ASTC texture copy skipped (%ux%u)\n", t->width, t->height);
        return;
    }
    bool array = b->layers > 1 && b->depth == 1;
    uint32_t hb = ((uint32_t)rg[4] + fi->bh - 1) / fi->bh, wb = ((uint32_t)rg[3] + fi->bw - 1) / fi->bw;
    uint32_t nz = (uint32_t)rg[5];
#ifdef __ANDROID__
    if (b->bc_vf) {
        if (!wb || !hb || !nz || (uint32_t)level >= b->levels || rg[2] < 0) return;
        static int nlog;
        if (nlog++ < 4)
            LOG("[vk] buffer -> BC texture decoded on CPU (nvn %#x -> vk %d, %ux%u lv%d)\n",
                t->format, (int)b->format, t->width, t->height, level);
        uint64_t tight_row = (uint64_t)wb * fi->bpb;
        uint64_t slice_bytes = tight_row * hb;
        static uint8_t *bc_copy_scratch;
        static size_t bc_copy_scratch_cap;
        if (row != tight_row && slice_bytes > bc_copy_scratch_cap) {
            uint8_t *next = realloc(bc_copy_scratch, (size_t)slice_bytes);
            if (!next) return;
            bc_copy_scratch = next;
            bc_copy_scratch_cap = (size_t)slice_bytes;
        }
        for (uint32_t z = 0; z < nz; z++) {
            const uint8_t *slice_src = (const uint8_t *)(uintptr_t)(src + (uint64_t)z * img);
            const uint8_t *blocks = slice_src;
            if (row != tight_row) {
                for (uint32_t y = 0; y < hb; y++)
                    memcpy(bc_copy_scratch + (uint64_t)y * tight_row, slice_src + (uint64_t)y * row, tight_row);
                blocks = bc_copy_scratch;
            }
            uint32_t dst_layer = array ? (uint32_t)rg[2] + z : 0;
            int32_t dst_z = array ? 0 : rg[2] + (int32_t)z;
            if (dst_layer >= b->layers) continue;
            vk_bc_upload_region(b, blocks, wb, hb, fi->bpb, (uint32_t)level, dst_layer,
                                rg[0], rg[1], dst_z, (uint32_t)rg[3], (uint32_t)rg[4], false, NULL);
        }
        return;
    }
#endif
    uint32_t out_bpb = fi->bpb == 3 ? 4 : fi->bpb;
    uint64_t out_row = (uint64_t)wb * out_bpb;
    VkSpan s = vk_transient(out_row * hb * nz, 16);
    for (uint32_t z = 0; z < nz; z++)
        for (uint32_t y = 0; y < hb; y++) {
            const uint8_t *sr = (const uint8_t *)(uintptr_t)(src + (uint64_t)z * img + (uint64_t)y * row);
            uint8_t *dr = (uint8_t *)s.ptr + ((uint64_t)z * hb + y) * out_row;
            if (out_bpb == fi->bpb) memcpy(dr, sr, out_row);
            else for (uint32_t x = 0; x < wb; x++) { memcpy(dr + x * 4, sr + x * 3, 3); dr[x * 4 + 3] = 255; }
        }
    // Fetch cb after vk_transient() so an overflow submission never leaves a stale command buffer.
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkBufferImageCopy c = {.bufferOffset = s.off, .bufferRowLength = wb * fi->bw, .bufferImageHeight = hb * fi->bh,
                           .imageSubresource = {b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : b->aspect,
                                                (uint32_t)level, array ? (uint32_t)rg[2] : 0, array ? nz : 1},
                           .imageOffset = {rg[0], rg[1], array ? 0 : rg[2]},
                           .imageExtent = {(uint32_t)rg[3], (uint32_t)rg[4], array ? 1 : nz}};
    vkCmdCopyBufferToImage(cb, s.buf, b->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
}

static void copy_texture_to_buffer(const TexRefRec *src, uint64_t dst) {
    NvnTexture *t = (NvnTexture *)(uintptr_t)src->tex;
    {   static int nlog;  // LARECOMP_LOG_READBACK=1: the game's texture readbacks (the save thumbnail is one)
        if (getenv("LARECOMP_LOG_READBACK") && nlog++ < 20) LOG("[vk] texture -> buffer %p %ux%u f%#x flags %#x -> %llx\n", (void *)t, t ? t->width : 0, t ? t->height : 0,
                             t ? t->format : 0, t ? t->flags : 0, (unsigned long long)dst);
    }
    if (!t || !dst || dst < HEAP_BASE) return;
    t = alias_read(t);
    vk_end_pass();
#ifdef __ANDROID__
    vk_bc_shadows_resolve(NULL, NULL, NULL, 0);
#endif
    const FormatInfo *fi;
    int32_t rg[6];
    int level;
    uint64_t row, img;
    copy_region_dims(t, src, &fi, rg, &level, &row, &img);
    if (!fi || !fi->bpb || fi->bpb == 3 || row % fi->bpb) return;
    TexBackend *b = vk_tex(t, false);
    float tsx, tsy;
    renderer_texture_scale(t, &tsx, &tsy);
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkImage srcimg = b->image;
    VmaAllocation small_mem = NULL;
    if ((tsx != 1 || tsy != 1) && level == 0 && !renderer_format_is_depth(t->format)) {
        // the CPU expects guest-sized texels: filter the scaled allocation down first
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = b->format,
                                .extent = {t->width, t->height, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VK_CHECK(vmaCreateImage(g_vk.vma, &ci, &ai, &srcimg, &small_mem, NULL));
        vk_image_init_layout(cb, srcimg, VK_IMAGE_ASPECT_COLOR_BIT);
        VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {(int32_t)b->width, (int32_t)b->height, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {(int32_t)t->width, (int32_t)t->height, 1}}};
        vkCmdBlitImage(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, srcimg, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
        vk_full_barrier(cb);
    }
    bool array = b->layers > 1 && b->depth == 1;
    uint32_t nz = (uint32_t)rg[5];
    uint64_t total = img * nz;
#ifdef __ANDROID__
    static int sync_rb = -1;
    if (sync_rb < 0) sync_rb = getenv("LARECOMP_SYNC_READBACK") != NULL ? 1 : 0;
    if (!sync_rb && !small_mem && g_settings.sync_lag >= 1 && total > 0 && total <= 65536) {
        VkBufferImageCopy c = {.bufferOffset = 0, .bufferRowLength = (uint32_t)(row / fi->bpb) * fi->bw,
                               .bufferImageHeight = (uint32_t)(img / row) * fi->bh,
                               .imageSubresource = {b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : b->aspect,
                                                    (uint32_t)level, array ? (uint32_t)rg[2] : 0, array ? nz : 1},
                               .imageOffset = {rg[0], rg[1], array ? 0 : rg[2]},
                               .imageExtent = {(uint32_t)rg[3], (uint32_t)rg[4], array ? 1 : nz}};
        if (wb_queue_raw_copy(cb, srcimg, &c, dst, total, t)) return;
    }
    static int nsync_rb;
    if (nsync_rb++ < 5) {
        LOG("[vk] sync tex->buf readback %ux%u f%#x %llu bytes (scaled=%d)\n",
            t->width, t->height, t->format, (unsigned long long)total, small_mem != NULL);
    }
#endif
    VkSpan out = vk_readback(total);
    VkBufferImageCopy c = {.bufferOffset = out.off, .bufferRowLength = (uint32_t)(row / fi->bpb) * fi->bw,
                           .bufferImageHeight = (uint32_t)(img / row) * fi->bh,
                           .imageSubresource = {b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : b->aspect,
                                                (uint32_t)level, array ? (uint32_t)rg[2] : 0, array ? nz : 1},
                           .imageOffset = {rg[0], rg[1], array ? 0 : rg[2]},
                           .imageExtent = {(uint32_t)rg[3], (uint32_t)rg[4], array ? 1 : nz}};
    vkCmdCopyImageToBuffer(cb, srcimg, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
    wait_why = "texture -> buffer readback";
    renderer_flush();  // the CPU may read the result right after the fence
    vk_readback_ready(total);
    memcpy((void *)(uintptr_t)dst, out.ptr, total);
    {   static int nlog;
        if (getenv("LARECOMP_LOG_READBACK") && nlog++ < 20) {
            uint64_t nz = 0;
            for (uint64_t k = 0; k < total; k += 4) nz += ((const uint32_t *)out.ptr)[k / 4] != 0;
            LOG("[vk]   read back %llu bytes (%llu words nonzero), gpu_owned %d, aliased %d, level %d region %d %d %d %d %d %d\n",
                (unsigned long long)total, (unsigned long long)nz, b->gpu_owned, t != (NvnTexture *)(uintptr_t)src->tex, level,
                rg[0], rg[1], rg[2], rg[3], rg[4], rg[5]);
        }
    }
    if (small_mem) vmaDestroyImage(g_vk.vma, srcimg, small_mem);
}

static void copy_texture(const TexRefRec *src, const TexRefRec *dst, uint64_t flags) {
    {   extern uint64_t nvn_watch_texaddr(void);
        NvnTexture *ws = (NvnTexture *)(uintptr_t)src->tex, *wd = (NvnTexture *)(uintptr_t)dst->tex;
        uint64_t wa = nvn_watch_texaddr();
        bool in_s = ws && ws->addr <= wa && wa < ws->addr + tegra_total_size(&ws->layout);
        bool in_d = wd && wd->addr <= wa && wa < wd->addr + tegra_total_size(&wd->layout);
        if (wa && (in_s || in_d))
            LOG("[watch] frame %llu: copy %ux%u f%#x @%llx -> %ux%u f%#x @%llx\n", (unsigned long long)renderer_present_count(),
                ws ? ws->width : 0, ws ? ws->height : 0, ws ? ws->format : 0, ws ? (unsigned long long)ws->addr : 0ull,
                wd ? wd->width : 0, wd ? wd->height : 0, wd ? wd->format : 0, wd ? (unsigned long long)wd->addr : 0ull);
    }
    snap_reason = "tex2tex"; snapshots_invalidate(NULL);
    NvnTexture *st_ = (NvnTexture *)(uintptr_t)src->tex, *dt = (NvnTexture *)(uintptr_t)dst->tex;
    if (!st_ || !dt) return;
    vk_end_pass();
#ifdef __ANDROID__
    vk_bc_shadows_resolve(NULL, NULL, NULL, 0);
#endif
    if (dl_on == 2) renderer_flush();  // (LARECOMP_VK_DEVLOST_TRACE=2: each copy its own submission, waited on)
    gp_mark(vk_cmd(), "copy texture %ux%u -> %ux%u", st_->width, st_->height, dt->width, dt->height);
    dl_note("copy texture %ux%u f%#x -> %ux%u f%#x (%p -> %p)", st_->width, st_->height, st_->format, dt->width, dt->height,
            dt->format, (void *)st_, (void *)dt);
    TexBackend *s = vk_tex(st_, false), *d = vk_tex(dt, true);
    renderer_mark_gpu_owned(dt);
    if (renderer_texture_presented(dt) && st_->width == dt->width && st_->height == dt->height) renderer_texture_mark_presented(st_);
    renderer_texture_first_write(dt);
    renderer_texture_level_fresh(dt);
    const int32_t *sr = src->region, *dr = dst->region;
    float ssx, ssy, dsx, dsy;
    renderer_texture_scale(st_, &ssx, &ssy);
    renderer_texture_scale(dt, &dsx, &dsy);
    int sx0 = (int)lroundf(sr[0] * ssx), sy0 = (int)lroundf(sr[1] * ssy);
    int dx0 = (int)lroundf(dr[0] * dsx), dy0 = (int)lroundf(dr[1] * dsy);
    int sw = sr[3] ? (int)lroundf(sr[3] * ssx) : (int)s->width, sh = sr[4] ? (int)lroundf(sr[4] * ssy) : (int)s->height;
    int dw = dr[3] ? (int)lroundf(dr[3] * dsx) : (int)d->width, dh = dr[4] ? (int)lroundf(dr[4] * dsy) : (int)d->height;
    uint32_t slv = src->has_view && (src->view.setmask & 1) ? src->view.base_level : 0;
    uint32_t dlv = dst->has_view && (dst->view.setmask & 1) ? dst->view.base_level : 0;
    uint32_t sly = src->has_view && (src->view.setmask & 2) ? src->view.min_layer : 0;
    uint32_t dly = dst->has_view && (dst->view.setmask & 2) ? dst->view.min_layer : 0;
    if (slv >= s->levels || dlv >= d->levels || sly >= s->layers || dly >= d->layers) return;
    {   // whole-image regions are the level's extent, and every region stays inside its level: scaled allocations
        // (internal resolution below 1x) round guest regions past the edge, and out-of-bounds copies / blits are
        // undefined in Vulkan (garbage that changed every frame on NVIDIA: flicker in the depth pyramid's users)
        int slw = (int)level_extent(s->width, slv), slh = (int)level_extent(s->height, slv);
        int dlw = (int)level_extent(d->width, dlv), dlh = (int)level_extent(d->height, dlv);
        if (!sr[3]) sw = slw - sx0;
        if (!sr[4]) sh = slh - sy0;
        if (!dr[3]) dw = dlw - dx0;
        if (!dr[4]) dh = dlh - dy0;
        if (sx0 + sw > slw) sw = slw - sx0;
        if (sy0 + sh > slh) sh = slh - sy0;
        if (dx0 + dw > dlw) dw = dlw - dx0;
        if (dy0 + dh > dlh) dh = dlh - dy0;
        if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
    }
    if (g_debug_frame || ct_on())
        LOG("[copytex] %p %ux%u f%#x lv%u (%d,%d %dx%d) [%ux%u] -> %p %ux%u f%#x lv%u (%d,%d %dx%d) [%ux%u] phys (%d,%d %dx%d) -> (%d,%d %dx%d) flags %llx\n",
            (void *)st_, st_->width, st_->height, st_->format, slv, sr[0], sr[1], sr[3], sr[4], s->width, s->height, (void *)dt, dt->width,
            dt->height, dt->format, dlv, dr[0], dr[1], dr[3], dr[4], d->width, d->height, sx0, sy0, sw, sh, dx0, dy0, dw, dh,
            (unsigned long long)flags);
    if (copy_opt() && sx0 == 0 && sy0 == 0 && dx0 == 0 && dy0 == 0 && sw == (int)s->width && sh == (int)s->height && dw == (int)d->width &&
        dh == (int)d->height && slv == 0 && dlv == 0 && sly == 0 && dly == 0 && alias_make(st_, dt, s, d)) {
        if (ct_on()) LOG("[ct] alias made %p -> %p\n", (void *)st_, (void *)dt);
        return;
    }
    alias_before_write(dt, 0, "copy dst");
    if (naliases) s = alias_read(st_)->backend;
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    VkImageAspectFlags sa = s->aspect, da = d->aspect;
    if (s->samples > 1 && d->samples == 1 && sw == dw && sh == dh && s->format == d->format && !(sa & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        VkImageResolve rv = {.srcSubresource = {sa, slv, sly, 1}, .srcOffset = {sx0, sy0, 0}, .dstSubresource = {da, dlv, dly, 1},
                             .dstOffset = {dx0, dy0, 0}, .extent = {(uint32_t)sw, (uint32_t)sh, 1}};
        vkCmdResolveImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &rv);
        return;
    }
    if (s->samples != d->samples) return;
    if (sw == dw && sh == dh && s->format == d->format) {
        VkImageCopy c = {.srcSubresource = {sa, slv, sly, 1}, .srcOffset = {sx0, sy0, 0}, .dstSubresource = {da, dlv, dly, 1},
                         .dstOffset = {dx0, dy0, 0}, .extent = {(uint32_t)sw, (uint32_t)sh, 1}};
        vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        return;
    }
    // scaled / converting copy: the game builds its depth pyramid this way (nearest), colour copies filter if asked
    bool depth = (sa | da) & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    if (depth && s->format != d->format) return;
    VkImageBlit bl = {.srcSubresource = {depth ? (sa & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : sa) : sa, slv, sly, 1},
                      .srcOffsets = {{sx0, sy0, 0}, {sx0 + sw, sy0 + sh, 1}},
                      .dstSubresource = {depth ? (da & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : da) : da, dlv, dly, 1},
                      .dstOffsets = {{dx0, dy0, 0}, {dx0 + dw, dy0 + dh, 1}}};
    bool linear = (flags & 1) && !depth && !rt_kind(st_->format);
    dl_note("  blit %p lv%u/%u %ux%u (%d,%d %dx%d) -> %p lv%u/%u %ux%u (%d,%d %dx%d) %s", (void *)s->image, slv, s->levels, s->width,
            s->height, sx0, sy0, sw, sh, (void *)d->image, dlv, d->levels, d->width, d->height, dx0, dy0, dw, dh, linear ? "linear" : "nearest");
    vkCmdBlitImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
}

// ================================================================== present helpers (device.c)
static VkPipelineLayout present_layout;
static VkDescriptorSetLayout present_set_layout;

static VkPipeline present_pipeline_a(VkFormat fmt, bool alpha) {  // alpha: the texture's own (debug pass dumps)
    static struct { VkFormat f; bool a; VkPipeline p; } cache[6];
    for (int i = 0; i < 6; i++) if (cache[i].p && cache[i].f == fmt && cache[i].a == alpha) return cache[i].p;
    if (!present_layout) {
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b};
        VK_CHECK(vkCreateDescriptorSetLayout(g_vk.dev, &li, NULL, &present_set_layout));
        VkPushConstantRange r = {VK_SHADER_STAGE_VERTEX_BIT, 0, 32};
        VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                         .pSetLayouts = &present_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
        VK_CHECK(vkCreatePipelineLayout(g_vk.dev, &ci, NULL, &present_layout));
    }
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vk_builtin_shader("present.vert"), .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_builtin_shader(alpha ? "present_a.frag" : "present.frag"), .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
                                              .pAttachments = &cba};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1,
                                        .pColorAttachmentFormats = &fmt};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri, .stageCount = 2,
                                       .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs,
                                       .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                       .pColorBlendState = &cb, .pDynamicState = &dy, .layout = present_layout};
    {   // (no dynamic rendering: against a compatible render pass, rpcompat.c)
        VkRenderPass crp = vk_rp_compat(1, &fmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, ms.rasterizationSamples);
        if (crp) pi.pNext = ri.pNext, pi.renderPass = crp;
    }
    VkPipeline p;
    VK_CHECK(vkCreateGraphicsPipelines(g_vk.dev, g_vk.pcache, 1, &pi, NULL, &p));
    for (int i = 0; i < 6; i++) if (!cache[i].p) { cache[i].f = fmt; cache[i].a = alpha; cache[i].p = p; break; }
    return p;
}
static VkPipeline present_pipeline(VkFormat fmt) { return present_pipeline_a(fmt, false); }

// Scanout shows the bytes the game wrote: sRGB images are read through a UNORM view (no decode), like metal.m.
uint32_t vk_dump_depth_layer = ~0u;
static VkImageView raw_view(TexBackend *b) {
    if (vk_dump_depth_layer != ~0u && (b->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        static const VkComponentMapping id0 = {0};
        return vk_image_view(b, VK_IMAGE_VIEW_TYPE_2D, b->format, 0, 1, vk_dump_depth_layer, 1, id0, VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    VkFormat f = b->format == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM
               : b->format == VK_FORMAT_B8G8R8A8_SRGB ? VK_FORMAT_B8G8R8A8_UNORM : b->format;
    static const VkComponentMapping id = {0};
    return vk_image_view(b, VK_IMAGE_VIEW_TYPE_2D, f, 0, 1, 0, 1, id, VK_IMAGE_ASPECT_COLOR_BIT);
}

// ---- post passes (Video tab "Anti-aliasing" / "Upscaler"): SMAA 1x at the game image's size, then AMD FSR 1 (EASU
// upscale to the image's size in the window, RCAS sharpen) when it is smaller than its place in the window, as
// metal.m does with MetalFX. Each pass: a fullscreen triangle into an RGBA8 image (gamma-encoded, like the input);
// up to three inputs (bindings 0-2), sampled linear / clamp.
static VkPipelineLayout post_layout;
static VkDescriptorSetLayout post_set_layout;

static VkPipeline post_pipeline(const char *fs, VkFormat fmt) {
    static struct { const char *fs; VkFormat f; VkPipeline p; } cache[16];
    for (int i = 0; i < 16; i++) if (cache[i].p && cache[i].fs == fs && cache[i].f == fmt) return cache[i].p;
    if (!post_layout) {
        VkDescriptorSetLayoutBinding b[3];
        for (uint32_t i = 0; i < 3; i++)
            b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = b};
        VK_CHECK(vkCreateDescriptorSetLayout(g_vk.dev, &li, NULL, &post_set_layout));
        VkPushConstantRange r = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                         .pSetLayouts = &post_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
        VK_CHECK(vkCreatePipelineLayout(g_vk.dev, &ci, NULL, &post_layout));
    }
    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vk_builtin_shader("post.vert"), .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_builtin_shader(fs), .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xF};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
                                              .pAttachments = &cba};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1,
                                        .pColorAttachmentFormats = &fmt};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri, .stageCount = 2,
                                       .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs,
                                       .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                       .pColorBlendState = &cb, .pDynamicState = &dy, .layout = post_layout};
    {   // (no dynamic rendering: against a compatible render pass, rpcompat.c)
        VkRenderPass crp = vk_rp_compat(1, &fmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, ms.rasterizationSamples);
        if (crp) pi.pNext = ri.pNext, pi.renderPass = crp;
    }
    VkPipeline p;
    VK_CHECK(vkCreateGraphicsPipelines(g_vk.dev, g_vk.pcache, 1, &pi, NULL, &p));
    for (int i = 0; i < 16; i++) if (!cache[i].p) { cache[i].fs = fs; cache[i].f = fmt; cache[i].p = p; break; }
    return p;
}

// Post image `i` at w x h in format f (kept until the size or format changes). 0, 1: SMAA edges / weights, 2: SMAA
// output, 3, 4: FSR EASU / RCAS (or SGSR) of the presented image; 5, 6: the same of the 3D scene (scene_upscale).
enum { POST_IMAGES = 7 };
static TexBackend *post_image(int i, uint32_t w, uint32_t h, VkFormat f) {
    static TexBackend img[POST_IMAGES];
    TexBackend *d = &img[i];
    if (d->image && (d->width != w || d->height != h || d->format != f)) {
        vk_views_forget(d);
        vk_defer_image(d->image, d->mem);
        d->image = VK_NULL_HANDLE;
        d->mem = VK_NULL_HANDLE;
    }
    if (!d->image) {
        // (the scene's EASU output, A2B10G10R10: compressed (UBWC) on Turnip, RCAS's texelFetch of it read 16x4 blocks
        // of zeros - black dashes in the grass, about one a frame on the Adreno 830; uncompressed with a mutable
        // format, as SGSR's single pass and an RGBA8 intermediate showed none either)
        bool plain = i == 5 && f == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .flags = plain ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0,
                                .format = f, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VK_CHECK(vmaCreateImage(g_vk.vma, &ci, &ai, &d->image, &d->mem, NULL));
        d->format = f; d->width = w; d->height = h; d->depth = 1; d->layers = 1; d->levels = 1;
        d->samples = 1; d->aspect = VK_IMAGE_ASPECT_COLOR_BIT; d->base_type = VK_IMAGE_VIEW_TYPE_2D;
        vk_image_init_layout(vk_cmd(), d->image, d->aspect);
    }
    return d;
}

static VkImageView post_view(TexBackend *d) {
    static const VkComponentMapping id = {0};
    return vk_image_view(d, VK_IMAGE_VIEW_TYPE_2D, d->format, 0, 1, 0, 1, id, VK_IMAGE_ASPECT_COLOR_BIT);
}

// SMAA's lookup textures (runtime/nvn/smaa_data.c): 0 = area (160 x 560 R8G8), 1 = search (64 x 16 R8), uploaded once.
static VkImageView smaa_lut(int i) {
    static TexBackend t[2];
    TexBackend *d = &t[i];
    if (!d->image) {
        extern const unsigned char *smaa_area_tex(void);
        extern const unsigned char *smaa_search_tex(void);
        uint32_t w = i ? 64 : 160, h = i ? 16 : 560, bpp = i ? 1 : 2;
        VkFormat f = i ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8G8_UNORM;
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                                .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VK_CHECK(vmaCreateImage(g_vk.vma, &ci, &ai, &d->image, &d->mem, NULL));
        d->format = f; d->width = w; d->height = h; d->depth = 1; d->layers = 1; d->levels = 1;
        d->samples = 1; d->aspect = VK_IMAGE_ASPECT_COLOR_BIT; d->base_type = VK_IMAGE_VIEW_TYPE_2D;
        VkCommandBuffer cb = vk_cmd();
        vk_image_init_layout(cb, d->image, d->aspect);
        VkSpan s = vk_transient_copy(i ? smaa_search_tex() : smaa_area_tex(), (uint64_t)w * h * bpp, 16);
        VkBufferImageCopy c = {.bufferOffset = s.off, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
        vkCmdCopyBufferToImage(cb, s.buf, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    }
    return post_view(d);
}

// One post pass (outside the window image's rendering): srcs (bindings 0..n-1) -> dst, fragment shader `fs`.
// clear: start from zero (SMAA's edge pass only writes edge pixels; its weights / output read them).
static void post_pass(VkCommandBuffer cb, const char *fs, const VkImageView *srcs, int n, TexBackend *dst, const float pc[8],
                      bool clear) {
    VkPipeline pipe = post_pipeline(fs, dst->format);  // (before the rendering begins: created inside it, the NVIDIA driver crashed)
    vk_full_barrier(cb);
    VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = post_view(dst),
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                                    .loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {dst->width, dst->height}},
                          .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &ca};
    vk_begin_rendering(cb, &ri, &dst->format, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    VkDescriptorSet ds = vk_alloc_set(post_set_layout);
    VkDescriptorImageInfo ii[3];
    VkWriteDescriptorSet w[3];
    for (int i = 0; i < n; i++) {
        ii[i] = (VkDescriptorImageInfo){vk_default_sampler(true), srcs[i], VK_IMAGE_LAYOUT_GENERAL};
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = (uint32_t)i,
                                      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                      .pImageInfo = &ii[i]};
    }
    vkUpdateDescriptorSets(g_vk.dev, (uint32_t)n, w, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, post_layout, 0, 1, &ds, 0, NULL);
    VkViewport vp = {0, 0, (float)dst->width, (float)dst->height, 0, 1};
    VkRect2D sc = {{0, 0}, {dst->width, dst->height}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdPushConstants(cb, post_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
    ss_forget();  // (helper shader bound its own pipeline, viewport, scissor, and sets)
    vkCmdDraw(cb, 3, 1, 0, 0);
    vk_end_rendering(cb);
}

// The view the present samples: the game image, or its anti-aliased / upscaled version. ow x oh: the whole image's
// size in the window (its crop is drawn into the viewport).
static VkImageView post_process(VkCommandBuffer cb, TexBackend *b, double ow_d, double oh_d) {
    VkImageView v = raw_view(b);
    bool smaa = g_settings.antialias == AA_SMAA, fxaa = g_settings.antialias == AA_FXAA;
    uint32_t ow = (uint32_t)lround(ow_d), oh = (uint32_t)lround(oh_d);
    if (ow > 16384) ow = 16384;
    if (oh > 16384) oh = 16384;
    bool fsr = (g_settings.upscaler == UPSCALE_FSR1 || g_settings.upscaler == UPSCALE_SGSR1) &&
               (ow > b->width + 1 || oh > b->height + 1);  // (an upscale only)
    // The final image (scene already upscaled, and the HUD) below the window - Output resolution 1080p / Auto on a
    // 1440-line screen: the present's own bilinear sampling, whichever upscaler is chosen. FSR 1's two passes ran here
    // again over the whole window (~3 ms of the Adreno 830's frame at 3200x1440), and SGSR 1's one took 1.9 ms against
    // bilinear's 0.14, with no difference to see in the HUD or the scene at a scale of 1.33 (POCO F7 Ultra, 2026-10-26):
    // the scene had its own upscale already. LARECOMP_PRESENT_UPSCALE=sgsr: SGSR 1, =setting: the chosen one (A/B).
    static int pmode = -1;
    if (pmode < 0) {
        const char *e = getenv("LARECOMP_PRESENT_UPSCALE");
        pmode = !e ? UPSCALE_BILINEAR : !strcmp(e, "sgsr") ? UPSCALE_SGSR1 : !strcmp(e, "setting") ? 99 : UPSCALE_BILINEAR;
    }
    int up = pmode == 99 ? g_settings.upscaler : (pmode == UPSCALE_BILINEAR && !scene_up.t ? g_settings.upscaler : pmode);
    if (up == UPSCALE_BILINEAR) fsr = false;
    if (!smaa && !fxaa && !fsr) return v;
    gp_mark(cb, "present: %s%s %ux%u -> %ux%u", smaa ? "smaa " : fxaa ? "fxaa " : "", !fsr ? "" : up == UPSCALE_SGSR1 ? "sgsr1" : "easu+rcas",
            b->width, b->height, ow, oh);
    extern void vk_frame_suspend(void);
    extern void vk_frame_resume(void);
    vk_frame_suspend();
    if (smaa) {  // SMAA 1x: luma edges -> blending weights -> neighbourhood blending
        float w = (float)b->width, h = (float)b->height;
        float m[8] = {1.0f / w, 1.0f / h, w, h};
        TexBackend *edges = post_image(0, b->width, b->height, VK_FORMAT_R8G8B8A8_UNORM), *weights = post_image(1, b->width, b->height, VK_FORMAT_R8G8B8A8_UNORM);
        TexBackend *out = post_image(2, b->width, b->height, VK_FORMAT_R8G8B8A8_UNORM);
        VkImageView in[3] = {v};
        post_pass(cb, "smaa_edge.frag", in, 1, edges, m, true);
        VkImageView wi[3] = {post_view(edges), smaa_lut(0), smaa_lut(1)};
        post_pass(cb, "smaa_weight.frag", wi, 3, weights, m, true);
        VkImageView bi[3] = {v, post_view(weights)};
        post_pass(cb, "smaa_blend.frag", bi, 2, out, m, false);
        v = post_view(out);
    } else if (fxaa) {  // FXAA (shaders.c fxaa.frag): one pass
        float w = (float)b->width, h = (float)b->height;
        float m[8] = {1.0f / w, 1.0f / h, w, h};
        TexBackend *out = post_image(2, b->width, b->height, VK_FORMAT_R8G8B8A8_UNORM);
        VkImageView in[3] = {v};
        post_pass(cb, "fxaa.frag", in, 1, out, m, false);
        v = post_view(out);
    }
    if (fsr && up == UPSCALE_SGSR1) {
        float iw = (float)b->width, ih = (float)b->height;
        TexBackend *o = post_image(3, ow, oh, VK_FORMAT_R8G8B8A8_UNORM);
        float ps[8] = {1.0f / iw, 1.0f / ih, iw, ih, (float)ow, (float)oh};
        VkImageView si[3] = {v};
        post_pass(cb, "sgsr1.frag", si, 1, o, ps, false);
        v = post_view(o);
    } else if (fsr) {
        float iw = (float)b->width, ih = (float)b->height;
        TexBackend *e = post_image(3, ow, oh, VK_FORMAT_R8G8B8A8_UNORM), *r = post_image(4, ow, oh, VK_FORMAT_R8G8B8A8_UNORM);
        float pe[8] = {iw / ow, ih / oh, 0.5f * iw / ow - 0.5f, 0.5f * ih / oh - 0.5f, iw, ih};
        VkImageView ei[3] = {v};
        post_pass(cb, "easu.frag", ei, 1, e, pe, false);
        float pr[8] = {exp2f(-0.2f), 0, 0, 0, (float)ow, (float)oh};  // (sharpness 0.2 stops: AMD's default)
        VkImageView ri_[3] = {post_view(e)};
        post_pass(cb, "rcas.frag", ri_, 1, r, pr, false);
        v = post_view(r);
    }
    vk_full_barrier(cb);
    vk_frame_resume();
    {
        static uint32_t piw, pih, pow_, poh;
        static int psm = -1, pfs = -1;
        if (b->width != piw || b->height != pih || ow != pow_ || oh != poh || g_settings.antialias != psm || fsr != pfs)
            LOG("[post] %ux%u%s%s -> %ux%u\n", b->width, b->height, smaa ? " smaa" : fxaa ? " fxaa" : "",
                !fsr ? "" : up == UPSCALE_SGSR1 ? " sgsr1" : " fsr1", ow, oh);
        piw = b->width; pih = b->height; pow_ = ow; poh = oh; psm = g_settings.antialias; pfs = fsr;
    }
    return v;
}

// ---- the upscaler at the scene -> final image composite (Video > Upscaler: AMD FSR 1, Snapdragon GSR 1; SavageWind-
// Recomp's). The 3D scene's targets are at the internal resolution (textures.c RS_SCENE), the final image at the
// screen's (RS_OUT), and the game's composite draw would scale the scene up bilinearly. Before that draw, EASU + RCAS
// (or SGSR 1) bring the scene to its size in the final image, in the scene's own format (10-bit: no banding); the draw
// then samples that at 1:1 (texture_info). LARECOMP_SCENE_UPSCALE=0: the game's own bilinear composite (A/B).
static void scene_upscale(Prog *pr, CmdRec *r) {
    scene_up.t = NULL;
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_SCENE_UPSCALE") ? atoi(getenv("LARECOMP_SCENE_UPSCALE")) : 1;
    int mode = g_settings.upscaler;
    extern int vk_ab(const char *what);
    if (AB("sgsr") == 1) mode = UPSCALE_SGSR1;
    if (!on || (mode != UPSCALE_FSR1 && mode != UPSCALE_SGSR1)) return;
    NvnTexture *rt = st.rt.ncolor ? st.rt.color[0] : NULL;
    if (!rt || r->x[2] > 6 || !pr->fi->ntex || vk_texture_scale_group(rt) != RS_OUT) return;
    const float *vp = st.viewport[0];
    if (vp[2] < rt->width * 0.5f || vp[3] < rt->height * 0.5f) return;  // (a composite fills most of the image)
    float osx, osy;
    renderer_texture_scale(rt, &osx, &osy);
    uint32_t ow = (uint32_t)lroundf(vp[2] * osx), oh = (uint32_t)lroundf(vp[3] * osy);
    if (ow > 16384) ow = 16384;
    if (oh > 16384) oh = 16384;
    for (int i = 0; i < pr->fi->ntex && i < 64; i++) {
        NvnTexture *t = shader_texture_object(1, &pr->fi->tex[i]);
        // the scene: a full-size scene target (not one of its reduced steps: bloom, blur)
        if (!t || t->target != 1 || vk_texture_scale_group(t) != RS_SCENE || t->width * 2 < vp[2] || t->height * 2 < vp[3]) continue;
        TexBackend *b = vk_tex(t, false);
        if (!b->image || b->layers != 1 || b->samples != 1 || b->depth != 1 || (b->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT)) continue;
        if (ow <= b->width + 1 && oh <= b->height + 1) return;  // (at its size in the final image already)
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(g_vk.phys, b->format, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) continue;
        vk_end_pass();
        VkCommandBuffer cb = vk_cmd();
        float iw = (float)b->width, ih = (float)b->height;
        static const VkComponentMapping id = {0};
        VkImageView in[3] = {vk_image_view(b, VK_IMAGE_VIEW_TYPE_2D, b->format, 0, 1, 0, 1, id, VK_IMAGE_ASPECT_COLOR_BIT)};
        TexBackend *o = post_image(6, ow, oh, b->format);
        gp_mark(cb, "scene upscale %ux%u -> %ux%u: %s", b->width, b->height, ow, oh, mode == UPSCALE_SGSR1 ? "sgsr1" : "easu");
        if (mode == UPSCALE_SGSR1) {
            float ps[8] = {1.0f / iw, 1.0f / ih, iw, ih, (float)ow, (float)oh};
            post_pass(cb, "sgsr1.frag", in, 1, o, ps, false);
        } else {
            TexBackend *e = post_image(5, ow, oh, b->format);
            float pe[8] = {iw / ow, ih / oh, 0.5f * iw / ow - 0.5f, 0.5f * ih / oh - 0.5f, iw, ih};
            post_pass(cb, "easu.frag", in, 1, e, pe, false);
            gp_mark(cb, "scene upscale: rcas");
            float pr_[8] = {exp2f(-0.2f), 0, 0, 0, (float)ow, (float)oh};  // (sharpness 0.2 stops: AMD's default)
            VkImageView ri[3] = {post_view(e)};
            post_pass(cb, "rcas.frag", ri, 1, o, pr_, false);
        }
        vk_full_barrier(cb);
        scene_up.t = t;
        scene_up.img = o;
        scene_up.view = post_view(o);
        scene_up.sx = (float)ow / (float)t->width;
        scene_up.sy = (float)oh / (float)t->height;
        static uint32_t lw, lh, low, loh;
        static int lmode = -1;
        if (b->width != lw || b->height != lh || ow != low || oh != loh || mode != lmode)
            LOG("[post] scene %ux%u -> %s %ux%u (format %d)\n", b->width, b->height, mode == UPSCALE_SGSR1 ? "sgsr1" : "fsr1",
                ow, oh, b->format);
        lw = b->width; lh = b->height; low = ow; loh = oh; lmode = mode;
        return;
    }
}

// Inside the window image's rendering (device.c vk_frame_begin): the game image into (vx, vy, vw, vh).
void vk_present_draw(VkCommandBuffer cb, TexBackend *b, float vx, float vy, float vw, float vh, const float pv[8]) {
    static int p_log = 0;
    if (p_log++ < 10 || p_log % 300 == 0) {
        LOG("[vk-present] draw: b=%p img=%p asp=%x size=%.0fx%.0f viewport=(%.0f,%.0f,%.0f,%.0f)\n",
            (void *)b, b ? (void *)b->image : 0, b ? b->aspect : 0, b ? (float)b->width : 0, b ? (float)b->height : 0,
            vx, vy, vw, vh);
    }
    if (!b || !b->image || (b->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT)) return;
    VkImageView src = post_process(cb, b, pv[6] > 0 ? vw / pv[6] : vw, pv[7] > 0 ? vh / pv[7] : vh);
    VkPipeline p = present_pipeline(g_vk.sc_format);
    VkDescriptorSet ds = vk_alloc_set(present_set_layout);
    VkDescriptorImageInfo ii = {vk_default_sampler(true), src, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
                              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
    vkUpdateDescriptorSets(g_vk.dev, 1, &w, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, present_layout, 0, 1, &ds, 0, NULL);
    VkViewport vp = {vx, vy, vw, vh, 0, 1};
    vkCmdSetViewport(cb, 0, 1, &vp);
    VkRect2D sc = {{(int32_t)vx, (int32_t)vy}, {(uint32_t)vw, (uint32_t)vh}};
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdPushConstants(cb, present_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 32, pv);
    ss_forget();  // (helper shader bound its own pipeline, viewport, scissor, and sets)
    vkCmdDraw(cb, 3, 1, 0, 0);
    VkViewport full = {0, 0, (float)g_vk.sc_extent.width, (float)g_vk.sc_extent.height, 0, 1};
    vkCmdSetViewport(cb, 0, 1, &full);
    VkRect2D full_sc = {{0, 0}, g_vk.sc_extent};
    vkCmdSetScissor(cb, 0, 1, &full_sc);
    vk_mark_cb_dirty(cb);
}

// mhrise-arch: direct present draw from an already-ready VkImageView (used by 2x optical-flow framegen)
void vk_present_draw_view(VkCommandBuffer cb, VkImageView src, float vx, float vy, float vw, float vh, const float pv[8]) {
    if (!src) return;
    VkPipeline p = present_pipeline(g_vk.sc_format);
    VkDescriptorSet ds = vk_alloc_set(present_set_layout);
    VkDescriptorImageInfo ii = {vk_default_sampler(true), src, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
                              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
    vkUpdateDescriptorSets(g_vk.dev, 1, &w, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, present_layout, 0, 1, &ds, 0, NULL);
    VkViewport vp = {vx, vy, vw, vh, 0, 1};
    vkCmdSetViewport(cb, 0, 1, &vp);
    VkRect2D sc = {{(int32_t)vx, (int32_t)vy}, {(uint32_t)vw, (uint32_t)vh}};
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdPushConstants(cb, present_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 32, pv);
    ss_forget();
    vkCmdDraw(cb, 3, 1, 0, 0);
    VkViewport full = {0, 0, (float)g_vk.sc_extent.width, (float)g_vk.sc_extent.height, 0, 1};
    vkCmdSetViewport(cb, 0, 1, &full);
    VkRect2D full_sc = {{0, 0}, g_vk.sc_extent};
    vkCmdSetScissor(cb, 0, 1, &full_sc);
    vk_mark_cb_dirty(cb);
}

// Screenshot of a game texture (presented crop applied to build/frame_* shots), via the present shader into RGBA8.
// (debug frame, LARECOMP_DEBUG_RAW_PASSES=1) a color target's texels as they are, level 0 / layer 0: <path>.raw, its
// Vulkan format and size in the log - the PNGs clip HDR values at 1
static void save_texture_raw(TexBackend *b, const char *path) {
    uint32_t bpp = 0;
    switch (b->format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: bpp = 8; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT: bpp = 16; break;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: bpp = 4; break;
    case VK_FORMAT_R16_SFLOAT: bpp = 2; break;
    default: return;
    }
    if (!(b->aspect & VK_IMAGE_ASPECT_COLOR_BIT) || b->samples > 1) return;
    vk_end_pass();
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    uint64_t size = (uint64_t)b->width * b->height * bpp;
    VkSpan out = vk_readback(size);
    VkBufferImageCopy c = {.bufferOffset = out.off, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent = {b->width, b->height, 1}};
    vkCmdCopyImageToBuffer(cb, b->image, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
    renderer_flush();
    vk_readback_ready(size);
    char rp[300];
    snprintf(rp, sizeof rp, "%s.raw", path);
    FILE *f = fopen(rp, "wb");
    if (f) { fwrite(out.ptr, 1, size, f); fclose(f); }
    LOG("[vk] raw %s: %ux%u vkformat %d\n", rp, b->width, b->height, (int)b->format);
}

void renderer_save_texture_tex(TexBackend *b, const char *path) {
    extern uint32_t vk_dump_depth_layer;
    if (!b || !b->image || ((b->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT) && vk_dump_depth_layer == ~0u)) return;
    extern const float *vk_shot_crop(void);
    float crop[4] = {0, 0, 1, 1};
    if (strstr(path, "frame_")) memcpy(crop, vk_shot_crop(), sizeof crop);
    uint32_t w = (uint32_t)(b->width * crop[2]), h = (uint32_t)(b->height * crop[3]);
    if (!w || !h) return;
    vk_end_pass();
    VkImage img;
    VmaAllocation mem;
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VK_CHECK(vmaCreateImage(g_vk.vma, &ci, &ai, &img, &mem, NULL));
    VkCommandBuffer cb = vk_cmd();
    vk_full_barrier(cb);
    vk_image_init_layout(cb, img, VK_IMAGE_ASPECT_COLOR_BIT);
    VkImageViewCreateInfo vci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                 .format = VK_FORMAT_R8G8B8A8_UNORM, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkImageView tv;
    VK_CHECK(vkCreateImageView(g_vk.dev, &vci, NULL, &tv));
    VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = tv, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {w, h}}, .layerCount = 1,
                          .colorAttachmentCount = 1, .pColorAttachments = &ca};
    const VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
    vk_begin_rendering(cb, &ri, &rgba8, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    VkPipeline p = present_pipeline_a(VK_FORMAT_R8G8B8A8_UNORM, strstr(path, "pass_") != NULL);
    VkDescriptorSet ds = vk_alloc_set(present_set_layout);
    VkDescriptorImageInfo ii = {vk_default_sampler(true), raw_view(b), VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
                               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
    vkUpdateDescriptorSets(g_vk.dev, 1, &wr, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, present_layout, 0, 1, &ds, 0, NULL);
    VkViewport vp = {0, 0, (float)w, (float)h, 0, 1};
    VkRect2D sc = {{0, 0}, {w, h}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    float pv[8] = {renderer_origin_lower_left() && !strstr(path, "window") ? 1.0f : 0.0f, 0, 0, 0, crop[0], crop[1], crop[2], crop[3]};
    vkCmdPushConstants(cb, present_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 32, pv);
    ss_forget();  // (helper shader bound its own pipeline, viewport, scissor, and sets)
    vkCmdDraw(cb, 3, 1, 0, 0);
    vk_end_rendering(cb);
    vk_full_barrier(cb);
    VkSpan out = vk_readback((uint64_t)w * h * 4);
    VkBufferImageCopy c = {.bufferOffset = out.off, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, out.buf, 1, &c);
    renderer_flush();
    vk_readback_ready((uint64_t)w * h * 4);
    vk_save_png(path, out.ptr, w, h);
    vk_rp_forget_view(tv);
    vkDestroyImageView(g_vk.dev, tv, NULL);
    vmaDestroyImage(g_vk.vma, img, mem);
}

// ================================================================== executor (renderer.m exec_list)
// LARECOMP_VK_SPLIT_US=<us> (Android, async; 3000 on Turnip): a pass translating that long without a submission is
// ended and submitted after a draw, so the GPU starts on it while the rest is translated (the next draw reopens it,
// loading its targets). BOTW's G-buffer is one pass of ~3250 draws, ~10 ms of translation the GPU waited for.
// LARECOMP_AB=<frames>:<switch> (a measurement): the switch alternates every <frames> presented frames - on (1) in
// the odd stretches - so both sides run in the same heat (back-to-back runs on a warm phone differed by more than the
// change); LARECOMP_LOG_PACE tags each frame "ab 0/1". Switches: split (no long-pass split), ubo (constant buffers
// read in place), sgsr (Snapdragon GSR 1 for the scene instead of the setting's upscaler), nobarrier (no barrier at
// the start of a pass: unsafe, what they cost), copy (feedback copies instead of in-place reads), chunk (submissions
// every 0.5 ms of translation instead of LARECOMP_VK_CHUNK_US). -1: not under test.
int vk_ab(const char *what) {
    int n = ab_n;
    static char w[32];
    if (n < 0) {
        const char *e = getenv("LARECOMP_AB"), *c = e ? strchr(e, ':') : NULL;
        n = e ? atoi(e) : 0;
        snprintf(w, sizeof w, "%s", c ? c + 1 : "");
        ab_n = n > 0 ? n : 0;
    }
    if (n <= 0 || (what && strcmp(what, w))) return -1;
    return (int)((renderer_present_count() / (uint64_t)n) & 1);
}

static void split_long_pass(void) {
#ifdef __ANDROID__
    static long split = -1;
    if (split < 0) {  // (3 ms by default; not on Qualcomm's driver, as LARECOMP_VK_CHUNK_US)
        extern bool vk_driver_is_qualcomm(void);
        extern bool vk_driver_is_turnip(void);
        const char *e = getenv("LARECOMP_VK_SPLIT_US");
        bool is_adreno = vk_driver_is_qualcomm() || vk_driver_is_turnip();
        split = e ? atol(e) : is_adreno ? 0 : 3000;
    }
    extern bool vk_async_on(void);
    static unsigned n;  // (the clock every 32 draws: a clock read per draw showed up in the profile)
    if (split > 0 && in_pass && !(++n & 31) && AB("split") != 1 && vk_async_on() && last_submit_ns &&
        SDL_GetTicksNS() - last_submit_ns > (uint64_t)split * 1000)
        renderer_submit();
#endif
}

enum { DBG_STACK_MAX = 32 };
static char dbg_stack[DBG_STACK_MAX][64];
static uint8_t dbg_cull_stack[DBG_STACK_MAX];
static int dbg_depth = 0;
static int dbg_cull_active = 0;
static inline bool vk_skip_postfx_enabled(void) {
#ifdef __ANDROID__
    return g_settings.skip_postfx != 0;
#else
    return false;
#endif
}
void vk_debug_groups_reset(void) {
    dbg_depth = 0;
    dbg_cull_active = 0;
    memset(dbg_cull_stack, 0, sizeof dbg_cull_stack);
}
static bool ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
            if (b >= 'A' && b <= 'Z') b = (char)(b + 32);
            if (a != b) break;
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}
static bool is_culled_postfx_group(const char *name) {
    if (!name || !*name) return false;
    return !strcmp(name, "RLR") || !strcmp(name, "MRLR") ||
           !strcmp(name, "GaussianBlurX") || !strcmp(name, "GaussianBlurY") || ci_contains(name, "GaussianBlur") ||
           ci_contains(name, "DepthOfField") || ci_contains(name, "DoF") || ci_contains(name, "Bokeh") ||
           ci_contains(name, "SSAO") || ci_contains(name, "HBAO") ||
           ci_contains(name, "Bloom") || ci_contains(name, "Glare") ||
           ci_contains(name, "GodRay") || ci_contains(name, "LightShaft") || ci_contains(name, "LensFlare") ||
           ci_contains(name, "MotionBlur") || ci_contains(name, "Volumetric") ||
           ci_contains(name, "RenderTerrainShadowMap");
}

static void exec_list(uint64_t handle, int depth) {
    uint64_t p = handle;
    for (int guard = 0; guard < 10000000; guard++) {
        CmdRec *r = (CmdRec *)(uintptr_t)p;
        void *x = r->extra;
        g_cur_rec = r;
        if (nlclear && r->op != CMD_CLEAR_COLOR && r->op != CMD_CLEAR_DEPTH_STENCIL) nlclear = 0;  // (begin_pass's, used up)
        if (r->op < CMD_COUNT) op_counts[r->op]++;
        if (dchain && r->op != CMD_DISPATCH && !dchain_keeps(r->op)) {  // (the dispatches' run ends)
            dchain = false;
            if (dchain_after) vk_full_barrier(vk_cmd());
            dchain_after = false;
        }
        switch (r->op) {
        case CMD_END: return;
        case CMD_JUMP: p = r->x[0]; continue;
        case CMD_CALL: {
            const uint64_t *h = x;
            for (uint64_t i = 0; i < r->x[0] && depth < 8; i++) exec_list(h[i], depth + 1);
            break;
        }
        case CMD_BIND_PROGRAM: {
            NvnProgram *np = (NvnProgram *)(uintptr_t)r->x[0];
            uint32_t stages = (uint32_t)r->x[1];
            if (np && !stages) stages = np->stage_mask;
            if (!stages) stages = 0x3F;
            for (int s = 0; s < 6; s++) {
                if (stages & (1u << s)) {
                    if (!np || (np->stage_mask & (1u << s))) {
                        st.programs[s] = np;
                    }
                }
            }
            if (np) st.program = np;
            break;
        }
        case CMD_BIND_BLEND: { uint8_t *b = x; pipeline_dirty |= memcmp(st.blend[b[0] & 7], b, 8) != 0; memcpy(st.blend[b[0] & 7], b, 8); break; }
        case CMD_BIND_CHANNEL_MASK: pipeline_dirty |= memcmp(&st.channel_mask, x, 4) != 0; memcpy(&st.channel_mask, x, 4); break;
        case CMD_BIND_COLOR: pipeline_dirty |= memcmp(st.color_state, x, 4) != 0; memcpy(st.color_state, x, 4); break;
        case CMD_BIND_DEPTH_STENCIL: memcpy(st.ds, x, 8); break;
        case CMD_BIND_MULTISAMPLE: pipeline_dirty |= st.ms[0xC] != ((uint8_t *)x)[0xC]; memcpy(st.ms, x, 0x18); break;
        case CMD_BIND_POLYGON: pipeline_dirty |= st.poly[2] != ((uint8_t *)x)[2]; memcpy(st.poly, x, 4); break;
        case CMD_BIND_VERTEX_ATTRIB: {
            int n = (int)r->x[0] > 32 ? 32 : (int)r->x[0];
            pipeline_dirty |= n != st.nattrib || memcmp(st.attrib, x, n * 4) != 0;
            st.nattrib = n;
            memcpy(st.attrib, x, n * 4);
            if (n < 32) memset(st.attrib + n, 0, (32 - n) * 4);
            break;
        }
        case CMD_BIND_VERTEX_STREAM: {
            int n = (int)r->x[0] > 16 ? 16 : (int)r->x[0];
            pipeline_dirty |= n != st.nstream || memcmp(st.stream, x, n * 8) != 0;
            st.nstream = n;
            memcpy(st.stream, x, n * 8);
            break;
        }
        case CMD_BIND_VERTEX_BUFFERS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(&st.vbuf[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_BIND_UNIFORM_BUFFERS:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 18 && r->x[0] < 6; i++)
                memcpy(&st.ubuf[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_BIND_STORAGE_BUFFERS:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 16 && r->x[0] < 6; i++)
                memcpy(&st.sbuf[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 16, 16);
            sbuf_gen++;
            break;
        case CMD_BIND_TEXTURES:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 32 && r->x[0] < 6; i++)
                memcpy(&st.tex[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 8, 8);
            break;
        case CMD_BIND_TEXTURES_DEFERRED:  // (stage, first, count, handles): the handles as they are now
            if (r->x[3] >= GUEST_LO && r->x[3] + r->x[2] * 8 <= GUEST_HI)
                for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 32 && r->x[0] < 6; i++)
                    memcpy(&st.tex[r->x[0]][r->x[1] + i], (const uint8_t *)(uintptr_t)r->x[3] + i * 8, 8);
            break;
        case CMD_BIND_IMAGES:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 8 && r->x[0] < 6; i++)
                memcpy(&st.img[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 8, 8);
            break;
        case CMD_SET_TEXTURE_POOL: st.tpool = (NvnDescPool *)(uintptr_t)r->x[0]; break;
        case CMD_SET_SAMPLER_POOL: st.spool = (NvnDescPool *)(uintptr_t)r->x[0]; break;
        case CMD_SET_RENDER_TARGETS: {
            const struct { uint64_t tex[8]; NvnTextureView views[8]; uint8_t has_view[8]; uint64_t depth;
                           NvnTextureView dview; uint8_t has_dview; } *rt = x;
            RtState prev = st.rt;  // the same targets again: keep the pass (a restart = full barrier + reload)
            memset(&st.rt, 0, sizeof st.rt);
            st.rt.ncolor = (int)r->x[0] > 8 ? 8 : (int)r->x[0];
            for (int i = 0; i < st.rt.ncolor; i++) {
                st.rt.color[i] = (NvnTexture *)(uintptr_t)rt->tex[i];
                st.rt.has_cview[i] = rt->has_view[i];
                if (st.rt.has_cview[i]) st.rt.cview[i] = rt->views[i];
                else memset(&st.rt.cview[i], 0, sizeof st.rt.cview[i]);
            }
            st.rt.depth = (NvnTexture *)(uintptr_t)rt->depth;
            st.rt.has_dview = rt->has_dview;
            if (st.rt.has_dview) st.rt.dview = rt->dview;
            else memset(&st.rt.dview, 0, sizeof st.rt.dview);
            static int always = -1;
            if (always < 0) always = getenv("LARECOMP_VK_PASS_RESTART") != NULL;
            bool changed = prev.ncolor != st.rt.ncolor || prev.depth != st.rt.depth || prev.has_dview != st.rt.has_dview;
            if (!changed && st.rt.has_dview) changed = memcmp(&prev.dview, &st.rt.dview, sizeof prev.dview) != 0;
            if (!changed) {
                for (int i = 0; i < st.rt.ncolor; i++) {
                    if (prev.color[i] != st.rt.color[i] || prev.has_cview[i] != st.rt.has_cview[i]) { changed = true; break; }
                    if (st.rt.has_cview[i] && memcmp(&prev.cview[i], &st.rt.cview[i], sizeof prev.cview[i]) != 0) { changed = true; break; }
                }
            }
            if (always || changed) {
                st.rt_dirty = true;
                snapshots_flush_fb_dirty("rt-change");
            }
            break;
        }
        case CMD_SET_VIEWPORTS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.viewport[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_SET_SCISSORS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.scissor[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_SET_DEPTH_RANGES:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.depth_range[r->x[0] + i], (uint8_t *)x + i * 8, 8);
            break;
        case CMD_SET_BLEND_COLOR: memcpy(st.blend_color, x, 16); break;
        case CMD_SET_STENCIL: {
            int face = (int)r->x[0];
            for (int f = 0; f < 2; f++) {
                if (!(face & (1 << f))) continue;
                if (r->x[6] == 0) st.stencil_ref[f] = (uint32_t)r->x[1];
                else if (r->x[6] == 1) st.stencil_mask[f] = (uint32_t)r->x[1];
                else st.stencil_vmask[f] = (uint32_t)r->x[1];
            }
            break;
        }
        case CMD_SET_POLYGON_OFFSET: memcpy(st.poly_offset, r->f, sizeof st.poly_offset); break;
        case CMD_SET_PRIMITIVE_RESTART: st.prim_restart = r->x[0] != 0; st.restart_index = (uint32_t)r->x[1]; break;
        case CMD_SET_DEPTH_CLAMP: pipeline_dirty |= st.depth_clamp != (r->x[0] != 0); st.depth_clamp = r->x[0] != 0; break;
        case CMD_SET_COPY_STRIDES: st.copy_row_stride = r->x[0]; st.copy_image_stride = r->x[1]; break;
        case CMD_CLEAR_COLOR: {
            snap_reason = "clear-color"; snapshots_invalidate(NULL);
            int index = (int)r->x[0];
            static long clears_from = -1;  // (LARECOMP_LOG_CLEARS=<from frame>)
            if (clears_from < 0) clears_from = getenv("LARECOMP_LOG_CLEARS") ? atol(getenv("LARECOMP_LOG_CLEARS")) : 0x7fffffffL;
            if ((long)renderer_present_count() >= clears_from && index < st.rt.ncolor && st.rt.color[index]) {
                const float *c = x;
                LOG("[cclear] frame %llu idx %d %ux%u f%#x @%llx mask %#x color %.3f %.3f %.3f %.3f\n",
                    (unsigned long long)renderer_present_count(), index, st.rt.color[index]->width, st.rt.color[index]->height,
                    st.rt.color[index]->format, (unsigned long long)st.rt.color[index]->addr, (uint32_t)r->x[2], c[0], c[1], c[2], c[3]);
            }
            if (ct_on() && index < st.rt.ncolor && st.rt.color[index])
                LOG("[ct] clear-color %p mask %#x sc %d %d %d %d\n", (void *)st.rt.color[index], (uint32_t)r->x[2], st.scissor[0][0], st.scissor[0][1],
                    st.scissor[0][2], st.scissor[0][3]);
            if (index < st.rt.ncolor && st.rt.color[index]) alias_before_write(st.rt.color[index], 0, "clear");
            if (index < st.rt.ncolor && st.rt.color[index]) clear(index, (int)r->x[5], x, (uint32_t)r->x[2], false, 0, false, 0, 0);
            break;
        }
        case CMD_CLEAR_TEXTURE: {
            // ClearTexture(cmd, texture, view, region, color, mask): a render-target clear of the texture alone (renderer.m)
            const struct { uint64_t tex; NvnTextureView view; uint8_t has_view; int32_t region[6]; float color[4]; } *ct = x;
            NvnTexture *t = (NvnTexture *)(uintptr_t)ct->tex;
            if (!t) break;
            snap_reason = "clear-texture"; snapshots_invalidate(NULL);
            alias_before_write(t, 0, "clear");
            RtState saved = st.rt;
            int32_t sc[4];
            memcpy(sc, st.scissor[0], sizeof sc);
            vk_end_pass();
            memset(&st.rt, 0, sizeof st.rt);
            st.rt.ncolor = 1;
            st.rt.color[0] = t;
            if (ct->has_view) { st.rt.cview[0] = ct->view; st.rt.has_cview[0] = 1; }
            st.rt_dirty = true;
            const int32_t *rg = ct->region;
            if (rg[3] > 0 && rg[4] > 0) { st.scissor[0][0] = rg[0]; st.scissor[0][1] = rg[1]; st.scissor[0][2] = rg[3]; st.scissor[0][3] = rg[4]; }
            else { st.scissor[0][0] = st.scissor[0][1] = 0; st.scissor[0][2] = st.scissor[0][3] = 16384; }
            clear(0, (int)r->x[6], ct->color, (uint32_t)r->x[4] ? (uint32_t)r->x[4] : 0xF, false, 0, false, 0, 0);
            vk_end_pass();
            st.rt = saved;
            memcpy(st.scissor[0], sc, sizeof sc);
            st.rt_dirty = true;
            break;
        }
        case CMD_CLEAR_DEPTH_STENCIL:
            snap_reason = "clear-depth"; snapshots_invalidate(NULL);
            if (ct_on() && st.rt.depth)
                LOG("[ct] clear-depth %p d%d s%d sc %d %d %d %d\n", (void *)st.rt.depth, r->x[0] != 0, r->x[2] != 0, st.scissor[0][0],
                    st.scissor[0][1], st.scissor[0][2], st.scissor[0][3]);
            if (st.rt.depth && naliases) {  // (copy aliases: which aspects of the depth target this clear replaces whole)
                NvnTexture *d = st.rt.depth;
                bool whole = st.scissor[0][0] <= 0 && st.scissor[0][1] <= 0 && (int64_t)st.scissor[0][0] + st.scissor[0][2] >= (int64_t)d->width &&
                             (int64_t)st.scissor[0][1] + st.scissor[0][3] >= (int64_t)d->height &&
                             !(st.rt.has_dview && (((st.rt.dview.setmask & 1) && st.rt.dview.base_level) ||
                                                   ((st.rt.dview.setmask & 2) && st.rt.dview.min_layer)));
                for (int i = 0; i < st.rt.ncolor; i++)  // (the clear covers the smallest attachment only)
                    if (st.rt.color[i] && (st.rt.color[i]->width < d->width || st.rt.color[i]->height < d->height)) whole = false;
                VkImageAspectFlags full = 0;
                if (whole && r->x[0] != 0) full |= VK_IMAGE_ASPECT_DEPTH_BIT;
                if (whole && renderer_format_has_stencil(d->format) && (r->x[2] & 0xFF) == 0xFF) full |= VK_IMAGE_ASPECT_STENCIL_BIT;
                if (!renderer_format_has_stencil(d->format)) full |= VK_IMAGE_ASPECT_STENCIL_BIT;
                if (ct_on())
                    LOG("[ct] alias clear %p full %#x (whole %d, x0 %llu x1 %#llx x2 %#llx, dview %d/%#x, ncolor %d)\n", (void *)d, full, whole,
                        (unsigned long long)r->x[0], (unsigned long long)r->x[1], (unsigned long long)r->x[2], st.rt.has_dview,
                        st.rt.dview.setmask, st.rt.ncolor);
                alias_before_write(d, full, "clear");
            }
            if (st.rt.depth) {
                if (r->x[0] != 0) g_last_depth_clear = r->f[0];
                bool has_stencil = renderer_format_has_stencil(st.rt.depth->format);
                clear(-1, 0, NULL, 0, r->x[0] != 0, r->f[0], has_stencil && r->x[2] != 0, (uint32_t)r->x[1], (uint32_t)r->x[2]);
            }
            break;
        case CMD_PUSH_DEBUG_GROUP: {
            const char *gname = (const char *)x;
            uint8_t culled = is_culled_postfx_group(gname) ? 1 : 0;
            if (dbg_depth < DBG_STACK_MAX) {
                snprintf(dbg_stack[dbg_depth], sizeof(dbg_stack[dbg_depth]), "%s", gname ? gname : "");
                dbg_cull_stack[dbg_depth] = culled;
            }
            dbg_depth++;
            dbg_cull_active += culled;
            break;
        }
        case CMD_POP_DEBUG_GROUP:
            if (dbg_depth > 0) {
                dbg_depth--;
                if (dbg_depth < DBG_STACK_MAX && dbg_cull_stack[dbg_depth]) {
                    if (dbg_cull_active > 0) dbg_cull_active--;
                    dbg_cull_stack[dbg_depth] = 0;
                }
            }
            break;
        case CMD_DISPATCH:
            if (vk_skip_postfx_enabled() && dbg_cull_active > 0) { stat_postfx_culled++; stat_skipped++; break; }
            dispatch_compute((uint32_t)r->x[0], (uint32_t)r->x[1], (uint32_t)r->x[2]); break;
        case CMD_DRAW_ARRAYS:
            if (vk_skip_postfx_enabled() && dbg_cull_active > 0) { stat_postfx_culled++; stat_skipped++; break; }
            draw(r, false); split_long_pass(); break;
        case CMD_DRAW_ELEMENTS:
            if (vk_skip_postfx_enabled() && dbg_cull_active > 0) { stat_postfx_culled++; stat_skipped++; break; }
            draw(r, true); split_long_pass(); break;
        case CMD_UPDATE_UNIFORM_BUFFER: {
            uint64_t dst = r->x[0] + r->x[2], sz = r->x[3];
            if (ct_on()) LOG("[ct] ubo-update %llx + %llx size %llx%s\n", (unsigned long long)r->x[0], (unsigned long long)r->x[2],
                             (unsigned long long)sz, sz && memcmp((const void *)(uintptr_t)dst, x, sz) ? "" : " (same)");
            if (sz && memcmp((const void *)(uintptr_t)dst, x, sz)) {
                memcpy((void *)(uintptr_t)dst, x, sz);
                guest_copy_invalidate(dst, dst + sz);
            }
            break;
        }
        case CMD_BARRIER: {
            uint32_t bbits = (uint32_t)r->x[0];
            Sub *bs = &subs[cur_sub];
#ifdef __ANDROID__
            bool bar_on = g_settings.barrier_bits != 0;
            bool is_mali = vk_driver_is_mali();
#else
            bool bar_on = false;
            bool is_mali = false;
#endif
            RyzaBarrierAction act = ryza_classify_nvn_barrier(
                bbits, bar_on, is_mali, (bs->dirty_mask & CB_DIRTY_OTHER) != 0);
            if (act == RYZA_BARRIER_SKIP) {
                if (bbits != 0) stat_barriers_no_order++;
                break;
            }
            if (act == RYZA_BARRIER_FRAG_ONLY) {
                snapshots_flush_fb_dirty("barrier_frag");
                if (in_pass) {
                    pending_frag_barrier = true;
                } else if (bs->main_begun && !bs->barrier_clean) {
                    vk_frag_barrier(bs->main);
                }
                break;
            }
            snapshots_flush_fb_dirty("barrier");
            break;
        }
        case CMD_FENCE_SYNC: {
            list_had_fence = true;
            guest_copy_flush();
            static int fence_flush = -1;
            if (fence_flush < 0) fence_flush = getenv("LARECOMP_FENCE_FLUSH") ? 1 : 0;
            if (fence_flush) renderer_flush();
            extern void nvn_sync_set_seq(uint64_t guest, uint64_t seq);
            if (r->x[1]) nvn_sync_set_seq(r->x[1], renderer_fence_seq());
            break;
        }
        case CMD_REPORT_COUNTER: {
            // The game times its GPU work with these (two per frame) and drops to 30 fps when that looks slow: the
            // host clock now, replaced by the GPU's time at this point once the submission is done (cq_resolve).
            uint64_t *out = (uint64_t *)(uintptr_t)r->x[1];
            uint32_t type = (uint32_t)r->x[0];
            static uint32_t seen;
            if (type < 32 && !(seen & (1u << type))) { seen |= 1u << type; LOG("[nvn] ReportCounter type %u\n", type); }
            int mode = vk_counter_mode();
            // The game's own dynamic resolution (its 3D scene 1600x900 down to 1280x720 in 5% steps) goes by the GPU
            // time these show, and nothing else (its 20 fps step uses its CPU stopwatch: SavageWindRecomp's notes).
            // Its size changes reallocate the scaled targets every few frames (the dark leaves came at those steps):
            // the game is shown no GPU time - every counter of a presented frame the same - and stays at 1600x900;
            // Video > Internal resolution > Dynamic is ours (output_scale.c). The GPU timestamps of our submissions
            // stay (ADPF, the pacer). LARECOMP_GAME_DYNRES=1: the game's own, as before (POCO F7 Ultra, the Great
            // Plateau, 100 s: 105 of 991 frames at 1280x720 and 8 changes with it, none without, the same fps).
            static int game_dynres = -1;
            if (game_dynres < 0) game_dynres = getenv("LARECOMP_GAME_DYNRES") && atoi(getenv("LARECOMP_GAME_DYNRES")) != 0;
            bool frozen = mode == 1 || !game_dynres;
            static uint64_t frame_seen = ~0ull, frame_ts;
            extern uint64_t vk_frame_counter(void);
            if (frozen && vk_frame_counter() != frame_seen) { frame_seen = vk_frame_counter(); frame_ts = ns_to_gpu_ticks(plat_now_ns()); }
            if (!out) break;
            if ((uint64_t)(uintptr_t)out < GUEST_LO || (uint64_t)(uintptr_t)out >= GUEST_HI) {  // (not guest memory)
                static int bad;
                if (bad++ < 5) LOG("[nvn] ReportCounter record %p: destination %p is not guest memory, skipped\n", (void *)r, (void *)out);
                break;
            }
            // Type 1 is SAMPLES_PASSED, the game's occlusion test: a count of 0 told it everything it tested was
            // hidden, and what it thinks hidden it stops animating (birds, smoke and mist far off, frozen in the sky
            // until Link moved). It grows by a lot at every report, so any two give a difference: always visible.
            // (LARECOMP_SAMPLES_PASSED=0: zero, as before)
            static int samples = -1;
            static uint64_t samples_n;
            if (samples < 0) samples = !getenv("LARECOMP_SAMPLES_PASSED") || atoi(getenv("LARECOMP_SAMPLES_PASSED")) != 0;
            out[0] = type == 1 && samples ? (samples_n += 1u << 20) : 0;
            out[1] = frozen ? frame_ts : mode == 3 ? SDL_GetTicksNS() : ns_to_gpu_ticks(plat_now_ns());  // (3 legacy: ns, the old bug)
            static uint64_t *prev_out;  // (frame pacing: the pair's start)
            if (!frozen && (mode == 0 || mode == 2)) out[1] = pace_end_counter(prev_out, out, out[1]);
            prev_out = out;
            {   // (test) LARECOMP_TEST_COUNTER_DELAY_MS=<ms>: stall the host after a frame's first counter - a slow CPU
                // (LARECOMP_TEST_SLOW_AT=<frame>:<count>: only those presented frames, 40 ms unless the delay is set:
                // the game's dynamic resolution drops at a known frame)
                static double delay = -1;
                static uint64_t delayed_frame = ~0ull, slow_at, slow_n;
                if (delay < 0) {
                    delay = getenv("LARECOMP_TEST_COUNTER_DELAY_MS") ? atof(getenv("LARECOMP_TEST_COUNTER_DELAY_MS")) : 0;
                    const char *e = getenv("LARECOMP_TEST_SLOW_AT");
                    if (e && sscanf(e, "%llu:%llu", (unsigned long long *)&slow_at, (unsigned long long *)&slow_n) == 2 && delay <= 0) delay = 40;
                }
                bool in_window = !slow_n || (renderer_present_count() >= slow_at && renderer_present_count() < slow_at + slow_n);
                if (delay > 0 && in_window && vk_frame_counter() != delayed_frame) {
                    delayed_frame = vk_frame_counter();
                    SDL_DelayPrecise((Uint64)(delay * 1e6));
                }
            }
            if (mode == 2 && type == 0 && !frozen) {  // (type 0: timestamp)
                VkCommandBuffer cb = vk_cmd();  // (first: may begin the buffer, which resets the slot's queries)
                CounterQ *q = &cq[cur_sub];
                pthread_mutex_lock(&cq_lock);
                if (q->pool && q->n < CQ_MAX) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, q->pool, q->n);
#ifdef __ANDROID__
                    if (vk_timing_trace_on()) { q->frame[q->n] = vk_frame_counter(); q->host_ns[q->n] = plat_now_ns(); }
#endif
                    q->out[q->n++] = out;
                }
#ifdef __ANDROID__
                else vk_timing_trace_query_failure(-1, 1, q->seq);
#endif
                pthread_mutex_unlock(&cq_lock);
            }
            break;
        }
        case CMD_COPY_TEXTURE_TO_TEXTURE: { const TexRefRec *t = x; copy_texture(&t[0], &t[1], r->x[6]); break; }
        case CMD_DOWNSAMPLE: { const TexRefRec *t = x; copy_texture(&t[0], &t[1], 1); break; }
        case CMD_COPY_BUFFER_TO_TEXTURE: copy_buffer_to_texture(r->x[0], x); break;
        case CMD_COPY_TEXTURE_TO_BUFFER: copy_texture_to_buffer(x, r->x[3]); break;
        case CMD_COPY_BUFFER_TO_BUFFER:
            wait_why = "buffer -> buffer copy";
            {   // LARECOMP_LOG_BUFCOPY=1: the first 30 (where in the frame, how large: each waits for the GPU here)
                static int log = -1, n;
                if (log < 0) log = getenv("LARECOMP_LOG_BUFCOPY") != NULL;
                if (log && n++ < 30) {
                    // (whether the GPU writes the source: its bytes before and after the wait)
                    uint64_t h0 = hmix(1469598103934665603ull, (const void *)(uintptr_t)r->x[0], r->x[2] < 4096 ? r->x[2] : 4096);
                    renderer_flush();
                    uint64_t h1 = hmix(1469598103934665603ull, (const void *)(uintptr_t)r->x[0], r->x[2] < 4096 ? r->x[2] : 4096);
                    LOG("[vk] frame %llu: buffer copy %llx -> %llx, %llu bytes; the source %s by the wait\n",
                        (unsigned long long)renderer_present_count(), (unsigned long long)r->x[0], (unsigned long long)r->x[1],
                        (unsigned long long)r->x[2], h0 == h1 ? "unchanged" : "CHANGED");
                }
            }
#ifdef __ANDROID__
            if (gmem_placed || gc_nback > 0) renderer_flush();
            if (r->x[2] >= 4096) plat_write_prepare(r->x[1], r->x[2]);
#else
            renderer_flush();
#endif
            memmove((void *)(uintptr_t)r->x[1], (void *)(uintptr_t)r->x[0], r->x[2]);
            guest_copy_invalidate(r->x[1], r->x[1] + r->x[2]);
            sbuf_gen++;
            break;
        default: break;
        }
        p += r->size;
    }
}

#ifdef __ANDROID__
// LARECOMP_VK_ASYNC=1: queued for the render thread (vulkan/async.c), which runs vk_execute_list_batch
bool vk_async_on(void);
void vk_async_execute(uint64_t handle);
void vk_execute_now(uint64_t handle);
void vk_execute_list_batch(uint64_t handle, bool force_submit);
void backend_execute(uint64_t handle) {
    if (vk_async_on()) vk_async_execute(handle);
    else vk_execute_now(handle);
}
void vk_execute_list_batch(uint64_t handle, bool force_submit) {
    PROF_T0();
    game_pending = true;  // (renderer_fence_seq)
    if (batch_lists == 0) {
        batch_start_draws = stat_draws;
        batch_start_upload_bytes = stat_upload_bytes;
    } else {
        // Guest CPU may modify dynamic bone/UBO/vertex buffers between separate command lists;
        // invalidate per-submission gcopy snapshots so batched lists never alias stale guest memory.
        guest_copy_flush();
    }
    list_had_fence = false;
    static int log_lists = -1;
    if (log_lists < 0) log_lists = getenv("LARECOMP_LOG_LISTS") != NULL;
    uint64_t ll_d = stat_draws, ll_p = stat_passes, ll_t = log_lists ? plat_now_ns() : 0;
    exec_list(handle, 0);
    batch_lists++;
    if (log_lists && renderer_present_count() % 120 == 0)
        LOG("[lists] frame %llu: list %llx %llu draws %llu passes %.2f ms\n", (unsigned long long)renderer_present_count(),
            (unsigned long long)handle, (unsigned long long)(stat_draws - ll_d), (unsigned long long)(stat_passes - ll_p),
            (plat_now_ns() - ll_t) / 1e6);
    PROF_ADD(prof_exec);
    if (prof) cum_exec += SDL_GetTicksNS() - prof_t0_;
    static int no_batch = -1;
    if (no_batch < 0) no_batch = getenv("LARECOMP_VK_NO_BATCH") != NULL;
    static int sync_submit = -1;
    if (sync_submit < 0) sync_submit = getenv("LARECOMP_SYNC_SUBMIT") ? 1 : 0;
    uint64_t batch_up_bytes = stat_upload_bytes - batch_start_upload_bytes;
    bool should_submit = no_batch || sync_submit || force_submit ||
                         (list_had_fence && gmem_placed) ||
                         (stat_draws - batch_start_draws >= 2048) ||
                         (batch_lists >= 128) ||
                         (batch_up_bytes >= (24ull << 20));
    if (should_submit) {
        extern void vk_async_note_exec_submit_ns(uint64_t ns);
        uint64_t sub_t0 = plat_now_ns();
        if (sync_submit) renderer_flush();
        else renderer_submit();
        vk_async_note_exec_submit_ns(plat_now_ns() - sub_t0);
        batch_lists = 0;
        batch_start_draws = stat_draws;
        batch_start_upload_bytes = stat_upload_bytes;
    }
    game_pending = false;
}
void vk_execute_now(uint64_t handle) {
    vk_execute_list_batch(handle, true);
}
#else
void backend_execute(uint64_t handle) {
    PROF_T0();
    static int log_lists = -1;  // LARECOMP_LOG_LISTS=1: the command lists of one frame in 120 (draws, passes, time)
    if (log_lists < 0) log_lists = getenv("LARECOMP_LOG_LISTS") != NULL;
    uint64_t ll_d = stat_draws, ll_p = stat_passes, ll_t = log_lists ? plat_now_ns() : 0;
    exec_list(handle, 0);
    if (log_lists && renderer_present_count() % 120 == 0)
        LOG("[lists] frame %llu: list %llx %llu draws %llu passes %.2f ms\n", (unsigned long long)renderer_present_count(),
            (unsigned long long)handle, (unsigned long long)(stat_draws - ll_d), (unsigned long long)(stat_passes - ll_p),
            (plat_now_ns() - ll_t) / 1e6);
    PROF_ADD(prof_exec);
    if (prof) cum_exec += SDL_GetTicksNS() - prof_t0_;
    static int sync_submit = -1;
    if (sync_submit < 0) sync_submit = getenv("LARECOMP_SYNC_SUBMIT") ? 1 : 0;
    if (sync_submit) renderer_flush();
    else renderer_submit();
}
#endif
