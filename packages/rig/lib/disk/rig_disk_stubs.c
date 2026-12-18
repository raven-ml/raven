/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Files for the disk: opening, identity, positional reads and writes between
   a file and host memory, many reads at once, read-ahead advice and ordering
   a file's writes before later changes.

   A descriptor crosses to OCaml as an int: a file descriptor on POSIX, a
   HANDLE on Windows. A system call's failure raises [Unix.Unix_error],
   which the OCaml side reports naming the file.

   Opening and closing release the runtime running no signal handler
   first: a handler that raised there would end the call holding what it
   took, the path's copy before an open or the descriptor a close marked
   closed, which nothing gives back then. */

#define _GNU_SOURCE

/* FILE_ID_INFO and PrefetchVirtualMemory are Windows 8's, which mingw-w64's
   headers declare from _WIN32_WINNT 0x0602 on. Before any header:
   <stdint.h> fixes _WIN32_WINNT. */
#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0602)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif

#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/osdeps.h>
#include <caml/signals.h>
#include <caml/threads.h>
#include <caml/unixsupport.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#include <stddef.h>
#include <windows.h>

/* caml/unixsupport.h declares the unix library's functions without
   CAMLextern: a stub DLL loaded at run time on Windows would call them
   directly, which flexdll links within 2 GiB only. Declared again with
   CAMLextern, each call goes through a pointer. */
CAMLnoret CAMLextern void caml_unix_error(int errcode, const char *cmdname,
                                         value arg);
CAMLextern value caml_win32_alloc_handle(HANDLE h);
CAMLextern int caml_win32_get_CRT_fd(value handle);
CAMLextern void caml_win32_maperr(DWORD errcode);
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/mount.h>
#endif

#include "rig_pool.h"
#endif

/* A path that names no regular file. */
#define NOT_REGULAR (-1)

/* How a file is opened: for reading, for reading and writing, or created for
   reading and writing where its path names nothing. */
#define MODE_READ 0
#define MODE_WRITE 1
#define MODE_CREATE 2

/* The most bytes one read or write system call moves: below the limits of
   Linux (0x7ffff000) and of the BSDs (INT_MAX). */
#define CALL_BYTES ((intnat)1 << 30)

/* The most bytes of an identity: a device, a handle's type and its bytes. */
#define IDENTITY_BYTES 160

/* Windows */

#ifdef _WIN32

/* The volume's serial and the 128-bit file ID: NTFS's IDs carry a sequence
   number a reused record advances, and ReFS's are never reused. A file
   system without them, such as FAT, gives no exact identity. */
static void identify(HANDLE h, unsigned char *id, size_t *len) {
  FILE_ID_INFO info;
  *len = 0;
  if (GetFileInformationByHandleEx(h, FileIdInfo, &info, sizeof info)) {
    memcpy(id, &info, sizeof info);
    *len = sizeof info;
  }
}

static int open_file(const char *path, int mode, int64_t size, intnat *handle,
                     int64_t *file_size, unsigned char *id, size_t *len) {
  int create = mode == MODE_CREATE;
  wchar_t *wpath = caml_stat_strdup_to_utf16(path);
  caml_enter_blocking_section_no_pending();
  HANDLE h = CreateFileW(
      wpath, mode == MODE_READ ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
      create ? CREATE_NEW : OPEN_EXISTING,
      /* A link at the path is the name that exists: creating there fails
         rather than create the link's target. */
      FILE_ATTRIBUTE_NORMAL | (create ? FILE_FLAG_OPEN_REPARSE_POINT : 0),
      NULL);
  int code = 0;
  /* A device name such as NUL opens whatever CREATE_NEW says: only a disk
     file is one this call can have made. */
  int disk = h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK;
  BY_HANDLE_FILE_INFORMATION info;
  LARGE_INTEGER n;
  if (h == INVALID_HANDLE_VALUE) {
    DWORD e = GetLastError();
    /* CreateFileW opens no directory, and fails on one as access denied. */
    DWORD attributes = e == ERROR_ACCESS_DENIED ? GetFileAttributesW(wpath)
                                                : INVALID_FILE_ATTRIBUTES;
    if (attributes != INVALID_FILE_ATTRIBUTES &&
        (attributes & FILE_ATTRIBUTE_DIRECTORY))
      code = NOT_REGULAR;
    else
      code = (int)e;
  } else if (!disk || !GetFileInformationByHandle(h, &info) ||
             (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
    code = NOT_REGULAR;
  } else if (create) {
    n.QuadPart = size;
    if (!SetFilePointerEx(h, n, NULL, FILE_BEGIN) || !SetEndOfFile(h))
      code = (int)GetLastError();
    *file_size = size;
  } else if (!GetFileSizeEx(h, &n)) {
    code = (int)GetLastError();
  } else {
    *file_size = n.QuadPart;
  }
  if (code == 0) identify(h, id, len);
  /* A file this call created is its own, made with CREATE_NEW: it goes
     when the call fails once it holds the file's handle. */
  if (code != 0 && h != INVALID_HANDLE_VALUE) CloseHandle(h);
  if (code != 0 && disk && create) DeleteFileW(wpath);
  caml_leave_blocking_section();
  caml_stat_free(wpath);
  *handle = (intnat)h;
  return code;
}

static void close_file(intnat h) { CloseHandle((HANDLE)h); }

static int sync_file(intnat h) {
  return FlushFileBuffers((HANDLE)h) ? 0 : (int)GetLastError();
}

/* The writes through the mapping at [addr] of [n] bytes, in its file. */
static int sync_mapping(void *addr, uintnat n) {
  return FlushViewOfFile(addr, n) ? 0 : (int)GetLastError();
}

/* The errno of the system's error [code], GetLastError's. */
static int unix_code(int code) {
  caml_win32_maperr((DWORD)code);
  return errno;
}

static intnat transfer_calls(int write, intnat h, int64_t pos, char *buf,
                             intnat n) {
  intnat done = 0;
  while (done < n) {
    DWORD len = (DWORD)(n - done < CALL_BYTES ? n - done : CALL_BYTES);
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(uint64_t)(pos + done);
    ov.OffsetHigh = (DWORD)((uint64_t)(pos + done) >> 32);
    DWORD moved = 0;
    BOOL ok = write ? WriteFile((HANDLE)h, buf + done, len, &moved, &ov)
                    : ReadFile((HANDLE)h, buf + done, len, &moved, &ov);
    if (!ok) {
      DWORD e = GetLastError();
      if (!write && e == ERROR_HANDLE_EOF) break;
      return -(intnat)e;
    }
    if (moved == 0) {
      if (write) return -(intnat)ERROR_WRITE_FAULT;
      break;
    }
    done += moved;
  }
  return done;
}

static intnat transfer(int write, intnat h, int64_t pos, char *buf,
                       intnat n) {
  return transfer_calls(write, h, pos, buf, n);
}

static void watch_forks(void) {}

static int fork_count(void) { return 0; }

/* Sleeps [ns] rounded up to whole milliseconds, Sleep's unit, so a pause
   shorter than one still waits. */
static void pause_ns(int64_t ns) { Sleep((DWORD)((ns + 999999) / 1000000)); }

/* The error of a run the suite fails (caml_rig_disk_fault_reads). */
#define FAULT_CODE ERROR_READ_FAULT

static value handle_descr(intnat h) {
  return caml_win32_alloc_handle((HANDLE)h);
}

static void advise_file(intnat h, char *pages, int64_t pos, int64_t n) {
  (void)h;
  if (pages == NULL || n <= 0) return;
  WIN32_MEMORY_RANGE_ENTRY range = {pages + pos, (SIZE_T)n};
  PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}

#else

/* POSIX */

#if defined(__linux__) || defined(__APPLE__)
static void append(unsigned char *id, size_t *len, const void *p, size_t n) {
  memcpy(id + *len, p, n);
  *len += n;
}
#endif

#if defined(__linux__)

/* The device and the file's handle (name_to_handle_at(2)), which holds the
   inode's number and generation on ext4, xfs and btrfs: a reused inode has
   a new generation, while its number and its coarse-clock times may repeat.
   A file system that gives no handle gives no exact identity. */
_Static_assert(sizeof(dev_t) + sizeof(int) + MAX_HANDLE_SZ <= IDENTITY_BYTES,
               "an identity holds a device, a handle's type and its bytes");

static void identify(int fd, const struct stat *st, unsigned char *id,
                     size_t *len) {
  struct {
    struct file_handle fh;
    unsigned char bytes[MAX_HANDLE_SZ];
  } handle;
  int mount;
  *len = 0;
  handle.fh.handle_bytes = MAX_HANDLE_SZ;
  if (name_to_handle_at(fd, "", &handle.fh, &mount, AT_EMPTY_PATH) != 0)
    return;
  append(id, len, &st->st_dev, sizeof st->st_dev);
  append(id, len, &handle.fh.handle_type, sizeof handle.fh.handle_type);
  append(id, len, handle.fh.f_handle, handle.fh.handle_bytes);
}

#elif defined(__APPLE__)

/* The device, the inode and its birth time, on APFS, which takes inode
   numbers from a counter it never winds back, and HFS+, where the birth time
   tells apart a number reused after its counter wrapped. Other file systems,
   such as FAT, exFAT or a network's, may give a new file an old number and no
   birth time: they give no exact identity. */
static void identify(int fd, const struct stat *st, unsigned char *id,
                     size_t *len) {
  struct statfs fs;
  *len = 0;
  if (fstatfs(fd, &fs) != 0 || (strcmp(fs.f_fstypename, "apfs") != 0 &&
                                strcmp(fs.f_fstypename, "hfs") != 0))
    return;
  append(id, len, &st->st_dev, sizeof st->st_dev);
  append(id, len, &st->st_ino, sizeof st->st_ino);
  append(id, len, &st->st_birthtimespec, sizeof st->st_birthtimespec);
}

#else

/* No exact identity known for this system. */
static void identify(int fd, const struct stat *st, unsigned char *id,
                     size_t *len) {
  (void)fd;
  (void)st;
  (void)id;
  *len = 0;
}

#endif

static int open_file(const char *path, int mode, int64_t size, intnat *handle,
                     int64_t *file_size, unsigned char *id, size_t *len) {
  int create = mode == MODE_CREATE;
  char *p = caml_stat_strdup(path);
  caml_enter_blocking_section_no_pending();
  /* Non-blocking, so that a FIFO is refused rather than waited on. It changes
     nothing for a regular file. */
  int flags = O_CLOEXEC | O_NONBLOCK |
              (create              ? O_RDWR | O_CREAT | O_EXCL
               : mode == MODE_READ ? O_RDONLY
                                   : O_RDWR);
  int fd;
  do
    fd = open(p, flags, 0666);
  while (fd < 0 && errno == EINTR);
  int code = 0;
  struct stat st;
  if (fd < 0)
    code = errno;
  else if (fstat(fd, &st) != 0)
    code = errno;
  else if (!S_ISREG(st.st_mode))
    code = NOT_REGULAR;
  else if (create && ftruncate(fd, (off_t)size) != 0)
    code = errno;
  else {
    *file_size = create ? size : (int64_t)st.st_size;
    identify(fd, &st, id, len);
  }
  /* A file this call created is its own, made with O_EXCL: it goes when the
     call fails once it holds the file's descriptor. */
  if (code != 0 && fd >= 0) close(fd);
  if (code != 0 && fd >= 0 && create) unlink(p);
  caml_leave_blocking_section();
  caml_stat_free(p);
  *handle = fd;
  return code;
}

static void close_file(intnat h) { close((int)h); }

static int fsync_retrying(int fd) {
  int r;
  do
    r = fsync(fd);
  while (r != 0 && errno == EINTR);
  return r == 0 ? 0 : errno;
}

/* Whether a file system refused a sync call, as some refuse to sync a
   directory, or macOS's barrier on a file system without one. */
static int refused(int code) {
  return code == ENOTSUP || code == ENOTTY || code == EINVAL;
}

#if defined(__APPLE__)

/* macOS's fsync reaches the drive, which may still reorder the writes
   (fsync(2)); a barrier orders them before later ones. A file system without
   barriers may take a full flush to the medium, which orders too, and one
   with neither, such as some network file systems, only fsync. Only a file
   system's refusal of a call falls through to the next: any other failure,
   such as a write the drive could not make, is the sync's, since a later
   call's success would hide it. */

static int fcntl_retrying(int fd, int cmd) {
  int r;
  do
    r = fcntl(fd, cmd);
  while (r == -1 && errno == EINTR);
  return r == -1 ? errno : 0;
}

static int sync_file(intnat h) {
  int fd = (int)h;
  int code = fcntl_retrying(fd, F_BARRIERFSYNC);
  if (code == 0 || !refused(code)) return code;
  code = fcntl_retrying(fd, F_FULLFSYNC);
  if (code == 0 || !refused(code)) return code;
  return fsync_retrying(fd);
}

#else

static int sync_file(intnat h) { return fsync_retrying((int)h); }

#endif

static int sync_mapping(void *addr, uintnat n) {
  return msync(addr, n, MS_SYNC) == 0 ? 0 : errno;
}

static int unix_code(int code) { return code; }

static intnat transfer_calls(int write, intnat h, int64_t pos, char *buf,
                             intnat n) {
  int fd = (int)h;
  intnat done = 0;
  while (done < n) {
    size_t len = (size_t)(n - done < CALL_BYTES ? n - done : CALL_BYTES);
    ssize_t moved = write ? pwrite(fd, buf + done, len, (off_t)(pos + done))
                          : pread(fd, buf + done, len, (off_t)(pos + done));
    if (moved < 0) {
      if (errno == EINTR) continue;
      return -(intnat)errno;
    }
    if (moved == 0) {
      if (write) return -(intnat)EIO;
      break;
    }
    done += moved;
  }
  return done;
}

/* Long reads

   A read of more than [SEGMENT] bytes is a blocking job of the host's pool
   (rig_pool.h), one chunk a segment; each segment is read by system calls.
   Its threads mostly copy the file's cached pages, as a CPU kernel copies
   memory, so it runs on at most the threads a compute job of the calling
   thread would, and on the performance cores. It stays a blocking job so
   that a read waiting on storage holds up no compute job. A
   read copies the file's cached pages on the thread that makes it, so one
   thread moves them at the speed of one core's copy, and storage serves
   several reads at once. A 32 MiB piece of a file took, on fudge (Core
   Ultra 5 235, Linux 6.12, ext4 on NVMe), 3.0 ms in one pread from the page
   cache and 1.1 ms on six threads that claim its segments, and 10.2 and 6.1
   ms from the disk. io_uring with 16 reads in flight took as long as one
   pread, 3.0 and 10.5 ms: it copies cached pages on the submitting thread
   too.

   A read that finds the end of the file reads up to it: the bytes read are
   those before the first segment that came short. Segments past that end,
   or after an error, are not read. */

#define SEGMENT ((intnat)2 << 20)

/* A read: [n] bytes of [h] from [pos] into [buf]. [end] is where a segment
   found the end of the file, else [n], and [error] the first system error,
   else 0. */
struct reading {
  intnat h;
  int64_t pos;
  char *buf;
  intnat n;
  _Atomic intnat end;
  _Atomic int error;
};

/* Reads segments [lo, hi) of [ctx]'s read, until an error came or a
   segment starts past the end of the file. */
static void read_segments(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  struct reading *r = ctx;
  for (int64_t s = lo; s < hi; s++) {
    intnat at = (intnat)s * SEGMENT;
    if (atomic_load(&r->error) != 0 || at >= atomic_load(&r->end)) return;
    intnat len = r->n - at < SEGMENT ? r->n - at : SEGMENT;
    intnat got = transfer_calls(0, r->h, r->pos + at, r->buf + at, len);
    if (got < 0) {
      int none = 0;
      atomic_compare_exchange_strong(&r->error, &none, (int)-got);
    } else if (got < len) {
      intnat end = atomic_load(&r->end);
      while (at + got < end &&
             !atomic_compare_exchange_weak(&r->end, &end, at + got)) {
      }
    }
  }
}

static intnat read_long(intnat h, int64_t pos, char *buf, intnat n) {
  struct reading r = {h, pos, buf, n, n, 0};
  int64_t segments = (n + SEGMENT - 1) / SEGMENT;
  int threads = rig_pool_performance_cores();
  int own = rig_pool_thread_cores();
  rig_pool_run_blocking(own < threads ? own : threads, segments, segments,
                        read_segments, &r);
  return r.error != 0 ? -(intnat)r.error : atomic_load(&r.end);
}

static intnat transfer(int write, intnat h, int64_t pos, char *buf,
                       intnat n) {
  if (!write && n > SEGMENT) return read_long(h, pos, buf, n);
  return transfer_calls(write, h, pos, buf, n);
}

/* Forks

   A forked child makes anew what a thread of its parent may have held at the
   fork: the descriptor table's lock and the files' sync locks, which the
   OCaml side makes anew once [forks] has moved. */

static atomic_int forks;

static void forked_child(void) { atomic_fetch_add(&forks, 1); }

static pthread_once_t watch_once = PTHREAD_ONCE_INIT;
static void watch(void) { pthread_atfork(NULL, NULL, forked_child); }

static void watch_forks(void) { pthread_once(&watch_once, watch); }

static int fork_count(void) { return atomic_load(&forks); }

static value handle_descr(intnat h) { return Val_long(h); }

static void pause_ns(int64_t ns) {
  struct timespec ts = {(time_t)(ns / 1000000000), (long)(ns % 1000000000)};
  while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
  }
}

#define FAULT_CODE EIO

static void advise_file(intnat h, char *pages, int64_t pos, int64_t n) {
#if defined(__APPLE__)
  (void)pages;
  while (n > 0) {
    int count = n > (1 << 30) ? (1 << 30) : (int)n;
    struct radvisory ra = {.ra_offset = (off_t)pos, .ra_count = count};
    if (fcntl((int)h, F_RDADVISE, &ra) != 0) break;
    pos += count;
    n -= count;
  }
#else
  (void)pages;
  if (n > 0) posix_fadvise((int)h, (off_t)pos, (off_t)n, POSIX_FADV_WILLNEED);
#endif
}

#endif

/* Many runs

   A read of many runs, the rows of a copy's boxes that share no byte of
   memory (Rig_edge.Io.read), keeps up to [DEPTH] of them in flight outside
   Windows: a blocking job of the host's pool (rig_pool.h), one chunk a run,
   on the calling thread and up to [DEPTH] - 1 blocking workers, each
   reading one run at a time. Once that job ends, each run longer than
   [SEGMENT] is a long read of its own, as above. A run that fails or finds
   the end of the file stops the runs not yet begun. A job returns only
   once each of its bodies has, so no read still writes memory when the
   read of runs returns. On Windows the runs are read one after the other,
   since a handle opened without FILE_FLAG_OVERLAPPED serializes its
   reads.

   [DEPTH] is the top of this read's own curve as measured on fudge (Core
   Ultra 5 235, Linux 6.12, ext4 on NVMe), cold, 16,384 runs a copy,
   pinned to two CPUs under a load of 3 to 26, three runs each, medians
   [min-max]:
   - random 4 KiB rows: 182K [125K-186K] rows/s at 16 in flight, 222K
     [195K-270K] at 32, 194K [143K-210K] at 64 and 239K [161K-250K] at 128,
     at 5.34, 5.58, 5.85 and 5.81 us of CPU a row: from 32 on the rates
     overlap within the load's spread, and 128 costs no more than 64;
   - a ragged corpus's pixels, two rounds of a 16-byte and a range read per
     sensor: 50K, 65K and 87K pixels/s at 32, 64 and 128, run back to back,
     at 18.3, 18.1 and 18.8 us of CPU a pixel.
   The pixels' curve was still rising at 128, where the two CPUs ran
   1.6 to 1.9 cores busy: the pin, not the device, ended it, so it shows no
   knee, and an unpinned measurement on a quiet machine may place one past
   128. 128 is chosen because the pixels gain to it at no measured CPU
   cost, and because a copy serves at most DEPTH / W reads a second at
   latency W (Little's law), whatever the device: more depth raises that
   bound where storage serves that many reads at once. */

#define DEPTH 128

/* A read of [n] runs of [h]: run i's position, host address and length,
   and the bytes it read, at runs[4 i] to runs[4 i + 3]. [short_run] is the
   least index of a run read that found the end of the file, else [n], and
   [error] the first system error, else 0. */
struct batch {
  intnat h, n;
  intnat *runs;
  _Atomic intnat short_run;
  _Atomic int error;
};

/* For the suite (caml_rig_disk_fault_reads below): [fault_batch] is NULL, or
   [&fault_armed] until a run begins, then that run's batch until its read
   ends. */
#define FAULT_POLL_NS 50000

static struct batch fault_armed;
static _Atomic(struct batch *) fault_batch;
static _Atomic int64_t fault_wait;

/* Whether a run of [b] that began fails: the first run to begin once the
   suite armed the fault does. Every other run of its batch returns only once
   that one failed, then [fault_wait] ns later, looking for the failure every
   [FAULT_POLL_NS] ns. It waits on a body already running, which waits on
   nothing, so the job ends. */
static int fault(struct batch *b) {
  struct batch *p = atomic_load(&fault_batch);
  if (p == NULL) return 0;
  if (p == &fault_armed && atomic_compare_exchange_strong(&fault_batch, &p, b))
    return 1;
  if (p != b) return 0;
  while (atomic_load(&b->error) == 0) pause_ns(FAULT_POLL_NS);
  int64_t wait = atomic_load(&fault_wait);
  if (wait > 0) pause_ns(wait);
  return 0;
}

/* Reads run [i] of [b], unless a run failed or came short. */
static void read_run(struct batch *b, intnat i) {
  if (atomic_load(&b->error) != 0 || atomic_load(&b->short_run) < b->n)
    return;
  intnat *r = &b->runs[4 * i];
  intnat got = fault(b) ? -(intnat)FAULT_CODE
                        : transfer(0, b->h, r[0], (char *)r[1], r[2]);
  if (got < 0) {
    int none = 0;
    atomic_compare_exchange_strong(&b->error, &none, (int)-got);
    return;
  }
  r[3] = got;
  if (got < r[2]) {
    intnat least = atomic_load(&b->short_run);
    while (i < least &&
           !atomic_compare_exchange_weak(&b->short_run, &least, i)) {
    }
  }
}

#ifdef _WIN32

static void read_batch(struct batch *b) {
  for (intnat i = 0; i < b->n; i++) read_run(b, i);
}

#else

/* Reads runs [lo, hi) of [ctx]'s batch but the long ones. */
static void read_short_runs(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  struct batch *b = ctx;
  for (int64_t i = lo; i < hi; i++)
    if (b->runs[4 * i + 2] <= SEGMENT) read_run(b, (intnat)i);
}

static void read_batch(struct batch *b) {
  intnat shorts = 0;
  for (intnat i = 0; i < b->n; i++) shorts += b->runs[4 * i + 2] <= SEGMENT;
  int threads = shorts < DEPTH ? (int)shorts : DEPTH;
  rig_pool_run_blocking(threads, b->n, b->n, read_short_runs, b);
  for (intnat i = 0; i < b->n; i++)
    if (b->runs[4 * i + 2] > SEGMENT) read_run(b, i);
}

#endif

/* Raises [Unix.Unix_error] for the system's error [code] (errno, or
   GetLastError on Windows) of [call] on [arg]. */
static void fail(int code, const char *call, value arg) {
  caml_unix_error(unix_code(code), call, arg);
}

/* [open_file path mode size] is [(handle, size, id)], [handle] -1 if [path]
   names no regular file: [id] names the opened file exactly, two files never
   having the same, or is empty where the system gives no exact identity.
   [MODE_CREATE] creates the file at [size] bytes. Releases the runtime. */
value caml_rig_disk_open(value v_path, value v_mode, value v_size) {
  CAMLparam3(v_path, v_mode, v_size);
  CAMLlocal2(r, s);
  intnat h = -1;
  int64_t size = 0;
  unsigned char id[IDENTITY_BYTES];
  size_t len = 0;
  int code = open_file(String_val(v_path), Int_val(v_mode), Long_val(v_size),
                       &h, &size, id, &len);
  if (code == NOT_REGULAR) h = -1;
  else if (code != 0) fail(code, "open", v_path);
  s = caml_alloc_initialized_string(len, (const char *)id);
  r = caml_alloc_tuple(3);
  Store_field(r, 0, Val_long(h));
  Store_field(r, 1, Val_long(size));
  Store_field(r, 2, s);
  CAMLreturn(r);
}

/* [close h] closes the descriptor [h]. Releases the runtime. */
value caml_rig_disk_close(value v_handle) {
  intnat h = Long_val(v_handle);
  caml_enter_blocking_section_no_pending();
  close_file(h);
  caml_leave_blocking_section();
  return Val_unit;
}

/* [sync h] returns once the bytes written to the file [h] are ordered before
   every later change to the file system, across a crash. Releases the
   runtime without running a pending signal's handler: the caller marks the
   file synced just before, and on Windows, where no mask blocks a Ctrl-C, a
   handler that raised here would leave the mark over writes no sync made
   durable, whose failure a later barrier would then never report. */
value caml_rig_disk_sync(value v_handle) {
  intnat h = Long_val(v_handle);
  caml_enter_blocking_section_no_pending();
  int code = sync_file(h);
  caml_leave_blocking_section();
  if (code != 0) fail(code, "fsync", Nothing);
  return Val_unit;
}

/* Transfers

   [transfer write h pos buf n] moves [n] bytes between the file [h] from byte
   [pos] and host memory at [buf]: from the file when [write] is 0, into it
   otherwise. It is the number of bytes moved, fewer than [n] when a read
   reaches the end of the file, or the system's error negated. */

/* [read_runs h at dst len] reads, for each [i], [len.(i)] bytes of the file
   [h] from byte [at.(i)] into host memory at [dst.(i)] (Many runs): [None],
   or [Some (i, k)] for the least [i] of the runs read that found the end of
   the file, after [k] bytes. Releases the runtime, the runs copied out of
   the arrays first. */
value caml_rig_disk_read_runs(value v_h, value v_at, value v_dst,
                              value v_len) {
  CAMLparam4(v_h, v_at, v_dst, v_len);
  CAMLlocal1(found);
  intnat n = (intnat)Wosize_val(v_at), small[4 * 4];
  intnat *runs = n <= 4 ? small : malloc((size_t)n * 4 * sizeof *runs);
  if (runs == NULL) caml_raise_out_of_memory();
  for (intnat i = 0; i < n; i++) {
    runs[4 * i] = Long_val(Field(v_at, i));
    runs[4 * i + 1] = Long_val(Field(v_dst, i));
    runs[4 * i + 2] = Long_val(Field(v_len, i));
    runs[4 * i + 3] = 0;
  }
  struct batch b = {Long_val(v_h), n, runs, n, 0};
  caml_release_runtime_system();
  read_batch(&b);
  struct batch *faulted = &b;
  atomic_compare_exchange_strong(&fault_batch, &faulted, NULL);
  caml_acquire_runtime_system();
  int error = atomic_load(&b.error);
  intnat i = atomic_load(&b.short_run), got = i < n ? runs[4 * i + 3] : 0;
  if (runs != small) free(runs);
  if (error != 0) fail(error, "pread", Nothing);
  if (i == n) CAMLreturn(Val_none);
  found = caml_alloc_tuple(2);
  Store_field(found, 0, Val_long(i));
  Store_field(found, 1, Val_long(got));
  CAMLreturn(caml_alloc_some(found));
}

/* [fault_reads armed wait], for rig.disk's suite: with [armed], the first
   run that begins after the call fails with an I/O error without reading,
   and each other run of its read that began waits until that run failed,
   then [wait] seconds, before it reads. Every other read of runs reads as
   without the call, those after the failed one included. [armed] false
   restores the reads. Keeps the runtime. */
value caml_rig_disk_fault_reads(value v_armed, value v_wait) {
  atomic_store(&fault_wait, (int64_t)(Double_val(v_wait) * 1e9));
  atomic_store(&fault_batch, Bool_val(v_armed) ? &fault_armed : NULL);
  return Val_unit;
}

/* [write h pos src n] writes [n] bytes of host memory at [src] into the file
   [h] from byte [pos]: [n]. Releases the runtime. */
intnat caml_rig_disk_write(intnat h, intnat pos, intnat src, intnat n) {
  caml_release_runtime_system();
  intnat r = transfer(1, h, pos, (char *)src, n);
  caml_acquire_runtime_system();
  if (r < 0) fail((int)-r, "pwrite", Nothing);
  return r;
}

value caml_rig_disk_write_byte(value h, value pos, value src, value n) {
  return Val_long(caml_rig_disk_write(Long_val(h), Long_val(pos),
                                         Long_val(src), Long_val(n)));
}

/* [watch_forks ()] has a forked child run [forked_child]. Called as the
   library starts, before any of its locks can be held. Keeps the runtime. */
value caml_rig_disk_watch_forks(value unit) {
  (void)unit;
  watch_forks();
  return Val_unit;
}

/* [forks ()] is the number of forks between the process the library started
   in and this one. Keeps the runtime. */
value caml_rig_disk_forks(value unit) {
  (void)unit;
  return Val_int(fork_count());
}

/* [descr h] is the descriptor [h] as a [Unix.file_descr]. Keeps the
   runtime. */
value caml_rig_disk_descr(value v_handle) {
  return handle_descr(Long_val(v_handle));
}

/* [advise h pages pos n] asks the system to read the [n] bytes of the file
   [h] from byte [pos] ahead of their use, without waiting for them. Linux and
   macOS take advice on the descriptor, so the pages read belong to the cache,
   which macOS does not count in the process's footprint; Windows takes it on
   the file's mapping [pages]. A hint: failures are ignored. Releases the
   runtime, with [pages] rooted: Linux allocates the range's pages and submits
   their reads in the caller. */

value caml_rig_disk_advise(value v_handle, value v_pages, value v_pos,
                           value v_n) {
  CAMLparam4(v_handle, v_pages, v_pos, v_n);
  char *pages =
      Is_some(v_pages) ? (char *)Caml_ba_data_val(Some_val(v_pages)) : NULL;
  intnat h = Long_val(v_handle);
  int64_t pos = Long_val(v_pos), n = Long_val(v_n);
  caml_release_runtime_system();
  advise_file(h, pages, pos, n);
  caml_acquire_runtime_system();
  CAMLreturn(Val_unit);
}

/* [msync pages] returns once the writes through the shared mapping [pages]
   are in its file, as the file's sync then makes durable. Releases the
   runtime, with [pages] rooted so the mapping outlives the call, without
   running a pending signal's handler, as [sync] does. */
value caml_rig_disk_msync(value v_pages) {
  CAMLparam1(v_pages);
  void *addr = Caml_ba_data_val(v_pages);
  uintnat n = caml_ba_byte_size(Caml_ba_array_val(v_pages));
  caml_enter_blocking_section_no_pending();
  int code = sync_mapping(addr, n);
  caml_leave_blocking_section();
  if (code != 0) fail(code, "msync", Nothing);
  CAMLreturn(Val_unit);
}

/* Replacing a file

   Rig_disk.replace writes a new file beside a path, then commits it: syncs
   it, closes it, renames it over the path and syncs the directory. The
   commit runs no pending signal's handler, so its steps are one call that
   nothing interrupts, and it always closes the descriptor.

   A rename puts a file at a path, replacing the file there in one step, as
   POSIX's rename does. On Windows, a rename of POSIX semantics
   (FileRenameInfoEx), which NTFS takes on Windows 10 and later, unlinks the
   old file as POSIX's rename does: its handles and views keep reading it,
   if each handle shares deletion. Where it fails, such as on a file system
   without such renames, an older Windows or an old file open without
   sharing deletion, MoveFileExW renames, and its error is the rename's: it
   refuses to replace a file that a handle holds open, even one shared for
   deletion, or that a view maps.

   A rename needs a handle with DELETE access to the file it renames, and
   CreateFileW refuses an open without FILE_SHARE_DELETE of a file such a
   handle holds, with ERROR_SHARING_VIOLATION. So from the moment the path
   names the new file until the rename's handle closes, such an open of the
   path fails, as the C runtime's open does. Every rename has this instant,
   MoveFileExW's included; the handle closes as soon as the rename returns.

   The directory's sync orders the names a rename put in it before later
   changes to the file system, as the file's sync orders its bytes. A
   directory that cannot be opened, or whose file system refuses to sync
   one, is left as it is, as SQLite does for its journal's. Windows opens no
   directory as a file, so a rename there is ordered by the file system
   alone. */

#ifdef _WIN32

/* FILE_RENAME_INFO with the flags that older headers lack in place of its
   ReplaceIfExists, and the values winbase.h gives FileRenameInfoEx and
   FILE_RENAME_FLAG_REPLACE_IF_EXISTS and _POSIX_SEMANTICS. */
struct rename_info {
  DWORD flags;
  HANDLE root;
  DWORD length;
  WCHAR name[1];
};

#define RENAME_INFO_EX ((FILE_INFO_BY_HANDLE_CLASS)22)
#define REPLACE_IF_EXISTS 0x1
#define POSIX_SEMANTICS 0x2

/* Renames [src] to [dst] with POSIX semantics: [0], or the system's error.
   The name is [dst]'s full path, which SetFileInformationByHandle takes. A
   directory at [dst] is left to MoveFileExW, which refuses it as POSIX's
   rename of a file does, and which such a rename might replace if empty. */
static DWORD rename_posix(const wchar_t *src, const wchar_t *dst) {
  DWORD attributes = GetFileAttributesW(dst);
  if (attributes != INVALID_FILE_ATTRIBUTES &&
      (attributes & FILE_ATTRIBUTE_DIRECTORY))
    return ERROR_ACCESS_DENIED;
  DWORD n = GetFullPathNameW(dst, 0, NULL, NULL);
  if (n == 0) return GetLastError();
  DWORD size = (DWORD)(offsetof(struct rename_info, name) + n * sizeof(WCHAR));
  struct rename_info *info = malloc(size);
  if (info == NULL) return ERROR_NOT_ENOUGH_MEMORY;
  /* The length without the NUL, or the room needed if the current directory
     changed since the first call. */
  DWORD len = GetFullPathNameW(dst, n, info->name, NULL);
  DWORD code = len == 0 ? GetLastError() : 0;
  if (len >= n) code = ERROR_FILENAME_EXCED_RANGE;
  if (code == 0) {
    info->flags = REPLACE_IF_EXISTS | POSIX_SEMANTICS;
    info->root = NULL;
    info->length = len * sizeof(WCHAR);
    HANDLE h = CreateFileW(
        src, DELETE | SYNCHRONIZE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE)
      code = GetLastError();
    else {
      if (!SetFileInformationByHandle(h, RENAME_INFO_EX, info, size))
        code = GetLastError();
      CloseHandle(h);
    }
  }
  free(info);
  return code;
}

static DWORD rename_over(const wchar_t *src, const wchar_t *dst) {
  if (rename_posix(src, dst) == 0) return 0;
  return MoveFileExW(src, dst,
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)
             ? 0
             : GetLastError();
}

/* A descriptor of the unix library, as its close finds it: the C runtime's
   descriptor when one was made for it, which owns the handle, or the
   handle. */
struct descr {
  HANDLE handle;
  int crt;
};

static struct descr descr_of(value v) {
  struct descr d = {Handle_val(v), caml_win32_get_CRT_fd(v)};
  return d;
}

/* Closes [d]: [0], or the system's error. The C runtime's close fails only
   for a descriptor that is not open. */
static DWORD close_descr(struct descr d) {
  if (d.crt != NO_CRT_FD) return _close(d.crt) == 0 ? 0 : ERROR_INVALID_HANDLE;
  return CloseHandle(d.handle) ? 0 : GetLastError();
}

typedef wchar_t path_t;

static path_t *path_copy(value v) {
  return caml_stat_strdup_noexc_to_utf16(String_val(v));
}

static DWORD sync_descr(struct descr d) {
  return (DWORD)sync_file((intnat)d.handle);
}

static DWORD remove_path(const path_t *p) {
  return DeleteFileW(p) ? 0 : GetLastError();
}

static DWORD sync_dir(const path_t *dir) {
  (void)dir;
  return 0;
}

#else

struct descr {
  int fd;
};

static struct descr descr_of(value v) {
  struct descr d = {Int_val(v)};
  return d;
}

/* A close that EINTR ends has closed the descriptor on Linux and macOS, and
   another close could close a descriptor another thread opened since. */
static int close_descr(struct descr d) {
  return close(d.fd) == 0 || errno == EINTR ? 0 : errno;
}

typedef char path_t;

static path_t *path_copy(value v) {
  return caml_stat_strdup_noexc(String_val(v));
}

static int sync_descr(struct descr d) { return sync_file(d.fd); }

static int remove_path(const path_t *p) { return unlink(p) == 0 ? 0 : errno; }

static int rename_over(const path_t *src, const path_t *dst) {
  return rename(src, dst) == 0 ? 0 : errno;
}

static int sync_dir(const path_t *dir) {
  int fd;
  do
    fd = open(dir, O_RDONLY | O_CLOEXEC);
  while (fd < 0 && errno == EINTR);
  if (fd < 0) return 0;
  int code = sync_file(fd);
  close(fd);
  return refused(code) ? 0 : code;
}

#endif

/* [commit fd temp path dir] syncs and closes [fd], the file [temp], renames
   [temp] to [path] and syncs [dir], [path]'s directory. Raises
   [Unix.Unix_error] naming the step that failed and [temp], or [dir] for its
   sync; the steps after it are not taken. Closes [fd] whatever happens. */
value caml_rig_disk_commit(value v_fd, value v_temp, value v_path,
                           value v_dir) {
  CAMLparam4(v_fd, v_temp, v_path, v_dir);
  struct descr d = descr_of(v_fd);
  path_t *temp = path_copy(v_temp);
  path_t *path = path_copy(v_path);
  path_t *dir = path_copy(v_dir);
  caml_enter_blocking_section_no_pending();
  const char *call = "fsync";
  int on_dir = 0;
  int code = temp == NULL || path == NULL || dir == NULL ? 0 : sync_descr(d);
  int closed = close_descr(d);
  if (code == 0 && closed != 0) {
    code = closed;
    call = "close";
  }
  if (code == 0 && temp != NULL && path != NULL && dir != NULL) {
    code = rename_over(temp, path);
    call = "rename";
    if (code == 0) {
      code = sync_dir(dir);
      call = "fsync";
      on_dir = 1;
    }
  }
  caml_leave_blocking_section();
  int copied = temp != NULL && path != NULL && dir != NULL;
  caml_stat_free(temp);
  caml_stat_free(path);
  caml_stat_free(dir);
  if (!copied) caml_raise_out_of_memory();
  if (code != 0) fail(code, call, on_dir ? v_dir : v_temp);
  CAMLreturn(Val_unit);
}

/* [remove path] removes the file at [path], and is whether it did. Releases
   the runtime without running a pending signal's handler, as Sys.remove's
   wait does on Windows, where no mask blocks a Ctrl-C: the handler of an
   exception that created the file removes it first. */
value caml_rig_disk_remove(value v_path) {
  CAMLparam1(v_path);
  path_t *p = path_copy(v_path);
  if (p == NULL) caml_raise_out_of_memory();
  caml_enter_blocking_section_no_pending();
  int removed = remove_path(p) == 0;
  caml_leave_blocking_section();
  caml_stat_free(p);
  CAMLreturn(Val_bool(removed));
}

/* [rename src dst] renames the file [src] to [dst], replacing the file [dst]
   names. Raises [Unix.Unix_error] naming [src]. */
value caml_rig_disk_rename(value v_src, value v_dst) {
  CAMLparam2(v_src, v_dst);
  path_t *src = path_copy(v_src);
  path_t *dst = path_copy(v_dst);
  if (src == NULL || dst == NULL) {
    caml_stat_free(src);
    caml_stat_free(dst);
    caml_raise_out_of_memory();
  }
  caml_enter_blocking_section_no_pending();
  int code = (int)rename_over(src, dst);
  caml_leave_blocking_section();
  caml_stat_free(src);
  caml_stat_free(dst);
  if (code != 0) fail(code, "rename", v_src);
  CAMLreturn(Val_unit);
}

/* [discard fd temp] closes [fd] and removes the file [temp], ignoring their
   failures. */
value caml_rig_disk_discard(value v_fd, value v_temp) {
  CAMLparam2(v_fd, v_temp);
  struct descr d = descr_of(v_fd);
  path_t *temp = path_copy(v_temp);
  caml_enter_blocking_section_no_pending();
  (void)close_descr(d);
  if (temp != NULL) (void)remove_path(temp);
  caml_leave_blocking_section();
  caml_stat_free(temp);
  CAMLreturn(Val_unit);
}
