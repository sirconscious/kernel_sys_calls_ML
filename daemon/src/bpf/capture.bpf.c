// SPDX-License-Identifier: GPL-2.0
// Streams every syscall entry and every thread exit on the host to user space.
#include <linux/types.h>
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>

// Layout of the raw_syscalls/sys_enter tracepoint record (stable kernel ABI,
// see /sys/kernel/tracing/events/raw_syscalls/sys_enter/format).
struct sys_enter_ctx {
	__u64 common;          // common_type, flags, preempt_count, common_pid
	long id;               // syscall number
	unsigned long args[6];
};

#define EV_SYSCALL 0
#define EV_EXIT 1

struct event {
	__u32 tid;
	__u32 tgid;
	__s32 nr;
	__u32 kind;
	char comm[16];
};

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 64 * 1024 * 1024);
} events SEC(".maps");

// Index 0: events dropped because the ring buffer was full.
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, __u64);
} drops SEC(".maps");

// Set by user space before load: the daemon's own process, which is never traced.
const volatile __u32 self_tgid = 0;

static __always_inline int emit(__u32 kind, long nr)
{
	__u64 id = bpf_get_current_pid_tgid();
	__u32 tgid = id >> 32;
	if (tgid == 0 || tgid == self_tgid)
		return 0;
	struct event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		__u32 k = 0;
		__u64 *d = bpf_map_lookup_elem(&drops, &k);
		if (d)
			*d += 1;
		return 0;
	}
	e->tid = (__u32)id;
	e->tgid = tgid;
	e->nr = (__s32)nr;
	e->kind = kind;
	bpf_get_current_comm(e->comm, sizeof(e->comm));
	bpf_ringbuf_submit(e, 0);
	return 0;
}

SEC("tracepoint/raw_syscalls/sys_enter")
int on_sys_enter(struct sys_enter_ctx *ctx)
{
	return emit(EV_SYSCALL, ctx->id);
}

SEC("tracepoint/sched/sched_process_exit")
int on_exit(void *ctx)
{
	return emit(EV_EXIT, -1);
}

char LICENSE[] SEC("license") = "GPL";
