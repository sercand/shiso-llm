//! The driver surface on a target that has one.
//!
//! Thin wrappers over generated bindings, one per driver entry point, and
//! nothing else: no caching, no policy, no bookkeeping. Everything that decides
//! *when* to call one of these lives a layer up, where it is portable Rust that
//! a machine without a GPU can still compile and test. What is left here is the
//! part that cannot be tested anywhere but on a real device, and keeping it
//! mechanical is what makes that acceptable.
//!
//! # Why raw bindings and not the binding crate's safe layer
//!
//! The launch path builds its argument array at runtime, one slot per kernel
//! parameter, from a list whose length and element types are only known then.
//! The safe layer's launch builder wants the parameter list at compile time, so
//! the only way to launch a kernel whose signature the host learned from a
//! registry is the raw entry point with a `*mut *mut c_void`.
//!
//! # Status handling
//!
//! Every call funnels through [`check`], which turns a non-success status into
//! a [`SysError::Driver`] carrying the driver's own symbolic name and message.
//! Those two strings come from the driver, not from a table here, so a status
//! this build has never heard of still prints as something a reader can search
//! for.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_int, c_void};

use cudarc::cublas::sys as blas;
use cudarc::cublaslt::sys as lt;
use cudarc::driver::sys as cu;
use parking_lot::Mutex;
use shiso_core::Extent3;

use super::{
    CuBlas, CuBlasLt, CuContext, CuDevice, CuEvent, CuFunction, CuGraph, CuGraphExec, CuModule,
    CuStream, DevicePtr, GemmCall, GemmStride, MathType, Mxfp8GemmCall, Op, PinnedPtr, SysError,
    SysResult,
};

/// Turns a driver status into a result, naming the failing entry point.
fn check(op: &'static str, status: cu::CUresult) -> SysResult<()> {
    if status == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    Err(SysError::Driver {
        op,
        code: status as i32,
        name: status_text(status, true),
        text: status_text(status, false),
    })
}

/// Asks the driver for its own name or message for a status.
///
/// Falls back to a placeholder rather than failing: this runs on the error
/// path, and an error about an error helps nobody.
fn status_text(status: cu::CUresult, symbolic: bool) -> String {
    let mut ptr: *const std::ffi::c_char = std::ptr::null();
    // SAFETY: the driver writes a pointer to one of its own static strings into
    // `ptr` and reads nothing else; `ptr` is a live local for the whole call.
    let got = unsafe {
        if symbolic {
            cu::cuGetErrorName(status, &raw mut ptr)
        } else {
            cu::cuGetErrorString(status, &raw mut ptr)
        }
    };
    if got != cu::CUresult::CUDA_SUCCESS || ptr.is_null() {
        return "<no description>".to_owned();
    }
    // SAFETY: the driver returned success, so `ptr` addresses a NUL-terminated
    // static string owned by the driver and valid for the process lifetime.
    let text = unsafe { CStr::from_ptr(ptr) };
    text.to_string_lossy().into_owned()
}

/// Turns a math-library status into a result.
fn check_blas(op: &'static str, status: blas::cublasStatus_t) -> SysResult<()> {
    if status == blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    Err(SysError::Math {
        op,
        code: status as i32,
    })
}

/// Turns a heuristic-library status into a result.
fn check_lt(op: &'static str, status: lt::cublasStatus_t) -> SysResult<()> {
    if status == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    Err(SysError::Math {
        op,
        code: status as i32,
    })
}

/// A count or dimension in the shape the driver takes it.
fn as_int(op: &'static str, value: u64) -> SysResult<c_int> {
    c_int::try_from(value).map_err(|_| SysError::Host {
        op,
        what: "a dimension does not fit the driver's signed 32-bit argument",
    })
}

/// A byte count in the shape the driver takes it.
fn as_size(op: &'static str, value: u64) -> SysResult<usize> {
    usize::try_from(value).map_err(|_| SysError::Host {
        op,
        what: "a byte count does not fit a host word",
    })
}

/// Whether the driver library can be found on this host.
///
/// cudarc loads libcuda lazily and panics in `cuInit` when it is missing, so
/// every path to the driver asks this first.
pub(crate) fn library_present() -> bool {
    // SAFETY: the probe walks the same candidate list `culib()` later loads
    // (so present implies the later load succeeds) and closes the handle at
    // once; each probe runs the library's initialisers again until `culib()`
    // caches a handle.
    unsafe { cudarc::driver::sys::is_culib_present() }
}

/// Whether libcublas can be found; cudarc panics in `cublasCreate_v2` without it.
pub(crate) fn blas_library_present() -> bool {
    // SAFETY: as `library_present`: same candidate list `culib()` loads, closed
    // at once.
    unsafe { cudarc::cublas::sys::is_culib_present() }
}

/// Whether libcublasLt can be found; cudarc panics in `cublasLtCreate` without it.
pub(crate) fn blas_lt_library_present() -> bool {
    // SAFETY: as `library_present`: same candidate list `culib()` loads, closed
    // at once.
    unsafe { cudarc::cublaslt::sys::is_culib_present() }
}

/// Initialises the driver.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver library is absent or refuses to
/// initialise.
pub(crate) fn init() -> SysResult<()> {
    // SAFETY: no arguments and no pointers; the flag is reserved and must be 0.
    check("cuInit", unsafe { cu::cuInit(0) })
}

/// Resolves a device by ordinal.
///
/// # Errors
///
/// [`SysError::Driver`] when no device carries that ordinal.
pub(crate) fn device_get(ordinal: u32) -> SysResult<CuDevice> {
    let ordinal = as_int("cuDeviceGet", u64::from(ordinal))?;
    let mut device: cu::CUdevice = 0;
    // SAFETY: `device` is a live local of exactly the type the driver writes.
    check("cuDeviceGet", unsafe {
        cu::cuDeviceGet(&raw mut device, ordinal)
    })?;
    Ok(CuDevice::from_raw(device))
}

/// Retains the device's primary context.
///
/// # Errors
///
/// [`SysError::Driver`] when the device refuses a context.
pub(crate) fn primary_ctx_retain(device: CuDevice) -> SysResult<CuContext> {
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    // SAFETY: `ctx` is a live local of exactly the type the driver writes, and
    // `device` came from `cuDeviceGet`.
    check("cuDevicePrimaryCtxRetain", unsafe {
        cu::cuDevicePrimaryCtxRetain(&raw mut ctx, device.raw())
    })?;
    Ok(CuContext::from_raw(ctx as usize))
}

/// Releases one retain of the device's primary context.
///
/// # Safety
///
/// `device` must name a context this process previously retained and has not
/// yet released that retain of.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the release.
pub(crate) unsafe fn primary_ctx_release(device: CuDevice) -> SysResult<()> {
    // SAFETY: the caller guarantees the outstanding retain.
    check("cuDevicePrimaryCtxRelease", unsafe {
        cu::cuDevicePrimaryCtxRelease_v2(device.raw())
    })
}

/// Binds a context to the calling thread.
///
/// # Safety
///
/// `ctx` must be a live context that has not been released.
///
/// # Errors
///
/// [`SysError::Driver`] when the context cannot be made current.
pub(crate) unsafe fn ctx_set_current(ctx: CuContext) -> SysResult<()> {
    // SAFETY: the caller guarantees `ctx` is live; the driver only records it
    // as this thread's current context.
    check("cuCtxSetCurrent", unsafe {
        cu::cuCtxSetCurrent(ctx.raw() as cu::CUcontext)
    })
}

/// Number of multiprocessors on the device.
///
/// Used to size a cooperative grid and to report in a trace. It is never used
/// to pick a kernel or an algorithm: device properties are reported
/// inconsistently enough across drivers and emulation layers that branching
/// numerics on them is how a build starts producing different answers on
/// different machines.
///
/// # Errors
///
/// [`SysError::Driver`] when the attribute cannot be read.
pub(crate) fn multiprocessor_count(device: CuDevice) -> SysResult<u32> {
    let mut count: c_int = 0;
    // SAFETY: `count` is a live local of the type the driver writes.
    check("cuDeviceGetAttribute", unsafe {
        cu::cuDeviceGetAttribute(
            &raw mut count,
            cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device.raw(),
        )
    })?;
    u32::try_from(count).map_err(|_| SysError::Host {
        op: "cuDeviceGetAttribute",
        what: "the device reported a negative multiprocessor count",
    })
}

/// Whether the device shares its memory with the host.
///
/// Read for one purpose: on such a device the driver's free figure leaves out
/// the host's reclaimable page cache, which the kernel hands back on demand,
/// so sizing a cache from it alone undercounts what is really available.
///
/// # Errors
///
/// [`SysError::Driver`] when the attribute cannot be read.
pub(crate) fn integrated(device: CuDevice) -> SysResult<bool> {
    let mut flag: c_int = 0;
    // SAFETY: `flag` is a live local of the type the driver writes.
    check("cuDeviceGetAttribute", unsafe {
        cu::cuDeviceGetAttribute(
            &raw mut flag,
            cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED,
            device.raw(),
        )
    })?;
    Ok(flag != 0)
}

/// Queries the context's supported stream priority range `(least, greatest)`.
///
/// Numerically lower values represent higher priority in CUDA.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the query.
pub(crate) fn stream_priority_range() -> SysResult<(i32, i32)> {
    let mut least: c_int = 0;
    let mut greatest: c_int = 0;
    // SAFETY: `least` and `greatest` are live locals written by the driver.
    check("cuCtxGetStreamPriorityRange", unsafe {
        cu::cuCtxGetStreamPriorityRange(&raw mut least, &raw mut greatest)
    })?;
    Ok((least, greatest))
}

/// Opens a non-blocking stream at `priority`.
///
/// # Errors
///
/// [`SysError::Driver`] when the device refuses a stream.
pub(crate) fn stream_create_with_priority(priority: i32) -> SysResult<CuStream> {
    let mut stream: cu::CUstream = std::ptr::null_mut();
    // SAFETY: `stream` is a live local; `CU_STREAM_NON_BLOCKING` decouples
    // stream scheduling from the legacy default stream.
    check("cuStreamCreateWithPriority", unsafe {
        cu::cuStreamCreateWithPriority(
            &raw mut stream,
            cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
            priority,
        )
    })?;
    Ok(CuStream::from_raw(stream as usize))
}

/// Maximum persisting L2 cache reservation supported by `device`, in bytes.
///
/// Caps the returned ceiling to `16 MiB` on compact devices (`multiprocessors <= 96`)
/// where larger reservations evict working sets and degrade dense GEMM throughput,
/// and `64 MiB` on larger devices. Returns `0` when unsupported.
pub(crate) fn max_persisting_l2_cache_size(device: CuDevice, multiprocessors: u32) -> u64 {
    let mut raw: c_int = 0;
    // SAFETY: `raw` is a live local of the type the driver writes.
    let st = unsafe {
        cu::cuDeviceGetAttribute(
            &raw mut raw,
            cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            device.raw(),
        )
    };
    if st != cu::CUresult::CUDA_SUCCESS || raw <= 0 {
        return 0;
    }
    let cap = if multiprocessors <= 96 {
        16u64 << 20
    } else {
        64u64 << 20
    };
    u64::try_from(raw).unwrap_or(0).min(cap)
}

/// Sets the current context's persisting L2 cache reservation limit if it is
/// currently below `bytes`.
pub(crate) fn ctx_ensure_persisting_l2_limit(bytes: u64) -> SysResult<()> {
    let want = as_size("cuCtxSetLimit", bytes)?;
    let mut cur: usize = 0;
    let limit = cu::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE;
    // SAFETY: `cur` is a live local of the type `cuCtxGetLimit` writes.
    let st = unsafe { cu::cuCtxGetLimit(&raw mut cur, limit) };
    if st == cu::CUresult::CUDA_SUCCESS && cur >= want {
        return Ok(());
    }
    // SAFETY: `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` takes a byte count <= device max.
    check("cuCtxSetLimit", unsafe {
        cu::cuCtxSetLimit(cu::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want)
    })
}

/// Configures a persisting L2 access policy window over `[base, base + bytes)`
/// on `stream`.
///
/// # Safety
///
/// `stream` must be live and `base` must point to a live device allocation of at
/// least `bytes` bytes while the window is active.
pub(crate) unsafe fn stream_set_l2_persist_window(
    stream: CuStream,
    base: DevicePtr,
    bytes: u64,
) -> SysResult<()> {
    let num_bytes = as_size("cuStreamSetAttribute", bytes)?;
    let attr = cu::CUstreamAttrValue {
        accessPolicyWindow: cu::CUaccessPolicyWindow {
            base_ptr: base.raw() as *mut c_void,
            num_bytes,
            hitRatio: 1.0,
            hitProp: cu::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
            missProp: cu::CUaccessProperty::CU_ACCESS_PROPERTY_STREAMING,
        },
    };
    // SAFETY: `stream` is live and `attr` holds a valid `CUaccessPolicyWindow`.
    check("cuStreamSetAttribute", unsafe {
        cu::cuStreamSetAttribute(
            stream.raw() as cu::CUstream,
            cu::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &raw const attr,
        )
    })
}

/// Clears any persisting L2 access policy window on `stream`.
///
/// # Safety
///
/// `stream` must be live.
pub(crate) unsafe fn stream_reset_l2_persist_window(stream: CuStream) -> SysResult<()> {
    let attr = cu::CUstreamAttrValue {
        accessPolicyWindow: cu::CUaccessPolicyWindow {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hitRatio: 0.0,
            hitProp: cu::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
            missProp: cu::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
        },
    };
    // SAFETY: `stream` is live and clearing a window sets `num_bytes = 0`.
    check("cuStreamSetAttribute", unsafe {
        cu::cuStreamSetAttribute(
            stream.raw() as cu::CUstream,
            cu::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &raw const attr,
        )
    })
}

/// Synchronizes `stream`, resets persisting L2 lines, and returns the context
/// persisting L2 reservation limit to `0` if currently nonzero.
///
/// # Safety
///
/// `stream` must be live.
pub(crate) unsafe fn ctx_release_persisting_l2_cache(stream: CuStream) -> SysResult<()> {
    let mut cur: usize = 0;
    let limit = cu::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE;
    // SAFETY: `cur` is a live local for `cuCtxGetLimit`.
    let st = unsafe { cu::cuCtxGetLimit(&raw mut cur, limit) };
    if st != cu::CUresult::CUDA_SUCCESS || cur == 0 {
        return Ok(());
    }
    // SAFETY: caller guarantees `stream` is live.
    unsafe { stream_synchronize(stream) }?;
    // SAFETY: current context is bound and stream has been synchronized.
    let _ = unsafe { cu::cuCtxResetPersistingL2Cache() };
    // SAFETY: setting `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` to `0` releases the partition.
    check("cuCtxSetLimit", unsafe {
        cu::cuCtxSetLimit(cu::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0)
    })
}

/// Closes a stream.
///
/// # Safety
///
/// `stream` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the destroy.
pub(crate) unsafe fn stream_destroy(stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check("cuStreamDestroy", unsafe {
        cu::cuStreamDestroy_v2(stream.raw() as cu::CUstream)
    })
}

/// Blocks until every operation queued on `stream` has finished.
///
/// # Safety
///
/// `stream` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the stream reports a failure while draining. That
/// includes a fault raised by a kernel launched earlier: an asynchronous launch
/// reports here, not at the launch.
pub(crate) unsafe fn stream_synchronize(stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live.
    check("cuStreamSynchronize", unsafe {
        cu::cuStreamSynchronize(stream.raw() as cu::CUstream)
    })
}

/// Opens an event that records ordering only, not time.
///
/// # Errors
///
/// [`SysError::Driver`] when the device refuses an event.
pub(crate) fn event_create() -> SysResult<CuEvent> {
    let mut event: cu::CUevent = std::ptr::null_mut();
    // SAFETY: `event` is a live local of the type the driver writes.
    check("cuEventCreate", unsafe {
        cu::cuEventCreate(
            &raw mut event,
            cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
        )
    })?;
    Ok(CuEvent::from_raw(event as usize))
}

/// Closes an event.
///
/// # Safety
///
/// `event` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the destroy.
pub(crate) unsafe fn event_destroy(event: CuEvent) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check("cuEventDestroy", unsafe {
        cu::cuEventDestroy_v2(event.raw() as cu::CUevent)
    })
}

/// Marks the point `stream` has reached. Inside a capture this is a node the
/// graph orders later nodes against rather than a host-visible time.
///
/// # Safety
///
/// `event` and `stream` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the record.
pub(crate) unsafe fn event_record(event: CuEvent, stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees both handles are live.
    check("cuEventRecord", unsafe {
        cu::cuEventRecord(event.raw() as cu::CUevent, stream.raw() as cu::CUstream)
    })
}

/// Makes everything queued on `stream` from now on wait for `event`. Waiting
/// on an event recorded in a capturing stream is what pulls `stream` into
/// that capture as a parallel branch.
///
/// # Safety
///
/// `stream` and `event` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the wait.
pub(crate) unsafe fn stream_wait_event(stream: CuStream, event: CuEvent) -> SysResult<()> {
    // SAFETY: the caller guarantees both handles are live.
    check("cuStreamWaitEvent", unsafe {
        cu::cuStreamWaitEvent(stream.raw() as cu::CUstream, event.raw() as cu::CUevent, 0)
    })
}

/// Reserves device memory.
///
/// # Errors
///
/// [`SysError::Driver`] when the device cannot reserve `bytes`.
pub(crate) fn mem_alloc(bytes: u64) -> SysResult<DevicePtr> {
    let size = as_size("cuMemAlloc", bytes)?;
    let mut ptr: cu::CUdeviceptr = 0;
    // SAFETY: `ptr` is a live local of the type the driver writes.
    check("cuMemAlloc", unsafe {
        cu::cuMemAlloc_v2(&raw mut ptr, size)
    })?;
    Ok(DevicePtr::from_raw(ptr))
}

/// The current context's free and total device memory, in bytes.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the query, which it does with
/// no current context.
pub(crate) fn mem_get_info() -> SysResult<(u64, u64)> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: both are live locals of the type the driver writes.
    check("cuMemGetInfo", unsafe {
        cu::cuMemGetInfo_v2(&raw mut free, &raw mut total)
    })?;
    Ok((free as u64, total as u64))
}

/// Releases device memory.
///
/// # Safety
///
/// `ptr` must be the exact address [`mem_alloc`] returned, and must not already
/// have been freed.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the free.
pub(crate) unsafe fn mem_free(ptr: DevicePtr) -> SysResult<()> {
    // SAFETY: the caller guarantees the address is a live allocation of its own.
    check("cuMemFree", unsafe { cu::cuMemFree_v2(ptr.raw()) })
}

/// Copies host bytes into device memory and waits for the copy.
///
/// The wait is not optional. `src` is borrowed for the duration of this call
/// and nothing keeps it alive afterwards, so returning before the device has
/// read it would leave the driver reading a dead stack frame. The two
/// host-touching transfers are exactly the points where this backend drains its
/// stream, which is the same discipline its sibling backend follows.
///
/// # Safety
///
/// `dst .. dst + src.len()` must lie inside one live allocation.
///
/// # Errors
///
/// [`SysError::Driver`] when the copy or the wait fails.
pub(crate) unsafe fn memcpy_htod(dst: DevicePtr, src: &[u8], stream: CuStream) -> SysResult<()> {
    let stream = stream.raw() as cu::CUstream;
    // SAFETY: the caller guarantees the destination range; `src` is a live
    // borrow for the whole call and the synchronise below keeps it live until
    // the device has finished reading it.
    check("cuMemcpyHtoDAsync", unsafe {
        cu::cuMemcpyHtoDAsync_v2(dst.raw(), src.as_ptr().cast::<c_void>(), src.len(), stream)
    })?;
    // SAFETY: the stream was just used successfully, so it is live.
    check("cuStreamSynchronize", unsafe {
        cu::cuStreamSynchronize(stream)
    })
}

/// Reserves page-locked host memory.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver cannot lock `bytes` of host memory.
pub(crate) fn mem_host_alloc(bytes: u64) -> SysResult<PinnedPtr> {
    let size = as_size("cuMemAllocHost", bytes)?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `ptr` is a live local of the type the driver writes.
    check("cuMemAllocHost", unsafe {
        cu::cuMemAllocHost_v2(&raw mut ptr, size)
    })?;
    Ok(PinnedPtr::from_raw(ptr as usize))
}

/// Releases page-locked host memory.
///
/// # Safety
///
/// `ptr` must be the exact address [`mem_host_alloc`] returned, must not
/// already have been freed, and no queued copy may still be reading it.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the free.
pub(crate) unsafe fn mem_host_free(ptr: PinnedPtr) -> SysResult<()> {
    // SAFETY: the caller guarantees the address is a live allocation of its own
    // that nothing is still reading.
    check("cuMemFreeHost", unsafe {
        cu::cuMemFreeHost(ptr.raw() as *mut c_void)
    })
}

/// Queues a copy of `len` bytes of page-locked host memory into device memory.
///
/// No wait, unlike [`memcpy_htod`]: the source is memory the caller owns and
/// keeps alive until it has synchronised `stream`, which is the whole reason
/// pinned memory is used for it.
///
/// # Safety
///
/// `dst .. dst + len` must lie inside one live allocation, `src .. src + len`
/// inside one live pinned allocation, and neither may be freed or written until
/// `stream` has been synchronised.
///
/// # Errors
///
/// [`SysError::Driver`] when the copy cannot be queued.
pub(crate) unsafe fn memcpy_htod_pinned(
    dst: DevicePtr,
    src: PinnedPtr,
    len: usize,
    stream: CuStream,
) -> SysResult<()> {
    // SAFETY: the caller guarantees both ranges and their lifetimes.
    check("cuMemcpyHtoDAsync", unsafe {
        cu::cuMemcpyHtoDAsync_v2(
            dst.raw(),
            src.raw() as *const c_void,
            len,
            stream.raw() as cu::CUstream,
        )
    })
}

/// Asks the kernel to start reading `bytes` in, if they are a file mapping.
///
/// Advice, not a request that can fail: a range that is not a mapping, or a
/// kernel that ignores the hint, costs the copy that follows its readahead and
/// nothing else, so the status is not reported.
pub(crate) fn advise_willneed(bytes: &[u8]) {
    const PAGE: usize = 4096;
    let start = bytes.as_ptr() as usize;
    let aligned = start & !(PAGE - 1);
    let len = bytes.len().saturating_add(start - aligned);
    // SAFETY: `MADV_WILLNEED` neither reads nor writes the range and never
    // changes its contents; the range starts at the page holding `bytes` and
    // covers only pages that hold part of it, all of which are mapped for as
    // long as the borrow lives.
    let _ = unsafe { libc::madvise(aligned as *mut c_void, len, libc::MADV_WILLNEED) };
}

/// Writes `len` zero bytes at `dst`, on the stream.
///
/// A device-side fill rather than a copy of zeros from the host: it takes no
/// host buffer, it does not drain the stream, and - the reason it exists at
/// all - it can be recorded into a graph capture, which a host round trip
/// cannot.
///
/// # Safety
///
/// `dst .. dst + len` must lie inside one live allocation.
///
/// # Errors
///
/// [`SysError::Driver`] when the fill fails.
pub(crate) unsafe fn memset_zero(dst: DevicePtr, len: usize, stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees the destination range, and the stream was
    // created by this backend and lives as long as it does.
    check("cuMemsetD8Async", unsafe {
        cu::cuMemsetD8Async(dst.raw(), 0, len, stream.raw() as cu::CUstream)
    })
}

/// Copies device memory into host bytes and waits for the copy.
///
/// # Safety
///
/// `src .. src + dst.len()` must lie inside one live allocation.
///
/// # Errors
///
/// [`SysError::Driver`] when the copy or the wait fails.
pub(crate) unsafe fn memcpy_dtoh(
    dst: &mut [u8],
    src: DevicePtr,
    stream: CuStream,
) -> SysResult<()> {
    let stream = stream.raw() as cu::CUstream;
    let len = dst.len();
    // SAFETY: the caller guarantees the source range; `dst` is a live exclusive
    // borrow for the whole call and the synchronise below keeps it live until
    // the device has finished writing it.
    check("cuMemcpyDtoHAsync", unsafe {
        cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr().cast::<c_void>(), src.raw(), len, stream)
    })?;
    // SAFETY: the stream was just used successfully, so it is live.
    check("cuStreamSynchronize", unsafe {
        cu::cuStreamSynchronize(stream)
    })
}

/// Queues a device-to-device copy on `stream`.
///
/// No wait: both ends are device memory the caller owns, so the copy is ordered
/// against the launches around it by the stream and nothing on the host has to
/// observe it.
///
/// # Safety
///
/// Both ranges must lie inside live allocations and must not overlap.
///
/// # Errors
///
/// [`SysError::Driver`] when the copy cannot be queued.
pub(crate) unsafe fn memcpy_dtod(
    dst: DevicePtr,
    src: DevicePtr,
    bytes: u64,
    stream: CuStream,
) -> SysResult<()> {
    let size = as_size("cuMemcpyDtoDAsync", bytes)?;
    // SAFETY: the caller guarantees both ranges and that they do not overlap.
    check("cuMemcpyDtoDAsync", unsafe {
        cu::cuMemcpyDtoDAsync_v2(dst.raw(), src.raw(), size, stream.raw() as cu::CUstream)
    })
}

/// Loads a kernel module from an in-memory image.
///
/// Two image shapes reach here. A compiled object starts with the ELF magic and
/// is handed to the driver as it stands. Anything else is assembly text, which
/// the driver reads as a C string, so it is copied into a NUL-terminated buffer
/// first — passing a slice that merely happens to be followed by a zero byte
/// would work until the day it was not.
///
/// # Errors
///
/// [`SysError::Host`] when the image is empty or holds an interior NUL, and
/// [`SysError::Driver`] when the driver refuses it — which is where an image
/// built for a different architecture surfaces.
pub(crate) fn module_load(image: &[u8]) -> SysResult<CuModule> {
    const OP: &str = "cuModuleLoadData";
    if image.is_empty() {
        return Err(SysError::Host {
            op: "cuModuleLoadData",
            what: "the kernel image is empty",
        });
    }
    let text_buf = if image.starts_with(b"\x7fELF") {
        None
    } else {
        let text = image.strip_suffix(b"\0").unwrap_or(image);
        Some(CString::new(text).map_err(|_| SysError::Host {
            op: "cuModuleLoadData",
            what: "the kernel image is text with an interior NUL byte",
        })?)
    };
    // Lazy module loading can occur on a thread whose stream is currently in
    // `THREAD_LOCAL` capture mode (for example when a resumed checkpoint goes
    // straight into graph-captured decode before any eager prefill kernel has
    // loaded the module). Temporarily relax this thread's capture mode for the
    // driver load call and unconditionally restore the previous mode after.
    let mut prev_mode = cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED;
    // SAFETY: `prev_mode` is a valid local `CUstreamCaptureMode` pointer.
    let exchanged = unsafe { cu::cuThreadExchangeStreamCaptureMode(&raw mut prev_mode) }
        == cu::CUresult::CUDA_SUCCESS;
    let mut module: cu::CUmodule = std::ptr::null_mut();
    let status = match text_buf {
        None => {
            // SAFETY: `image` is a live borrow for the whole call and the driver
            // copies whatever it needs out of it before returning.
            unsafe { cu::cuModuleLoadData(&raw mut module, image.as_ptr().cast::<c_void>()) }
        }
        Some(ref text) => {
            // SAFETY: `text` is a live NUL-terminated buffer for the whole call.
            unsafe { cu::cuModuleLoadData(&raw mut module, text.as_ptr().cast::<c_void>()) }
        }
    };
    if exchanged {
        // SAFETY: restores the exact thread capture mode saved above.
        let _ = unsafe { cu::cuThreadExchangeStreamCaptureMode(&raw mut prev_mode) };
    }
    check(OP, status)?;
    Ok(CuModule::from_raw(module as usize))
}

/// Unloads a kernel module.
///
/// # Safety
///
/// `module` must be live and must not be unloaded twice.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the unload.
pub(crate) unsafe fn module_unload(module: CuModule) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check("cuModuleUnload", unsafe {
        cu::cuModuleUnload(module.raw() as cu::CUmodule)
    })
}

/// Resolves one entry point inside a loaded module.
///
/// # Safety
///
/// `module` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the module declares no such entry point.
pub(crate) unsafe fn module_get_function(module: CuModule, entry: &CStr) -> SysResult<CuFunction> {
    let mut func: cu::CUfunction = std::ptr::null_mut();
    // SAFETY: the caller guarantees the module is live; `entry` is a live
    // NUL-terminated borrow for the whole call.
    check("cuModuleGetFunction", unsafe {
        cu::cuModuleGetFunction(
            &raw mut func,
            module.raw() as cu::CUmodule,
            entry.as_ptr().cast(),
        )
    })?;
    // For static-SMEM-heavy kernels (>= 32 KiB), request 100% SMEM carveout so
    // 2 CTAs/SM remain resident concurrently on 99-100 KiB SMs.
    let mut static_smem: c_int = 0;
    // SAFETY: `func` was just returned by `cuModuleGetFunction` and `static_smem` is a live local.
    let attr_st = unsafe {
        cu::cuFuncGetAttribute(
            &raw mut static_smem,
            cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            func,
        )
    };
    if attr_st == cu::CUresult::CUDA_SUCCESS && static_smem >= 32 * 1024 {
        // SAFETY: `func` is live; carveout hint `100` requests maximum shared memory.
        let _ = unsafe {
            cu::cuFuncSetAttribute(
                func,
                cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            )
        };
    }
    Ok(CuFunction::from_raw(func as usize))
}

/// Raises the dynamic shared-memory ceiling for one entry point.
///
/// # Safety
///
/// `func` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the device cannot give that entry point that much
/// shared memory.
pub(crate) unsafe fn func_set_max_dynamic_smem(func: CuFunction, bytes: u32) -> SysResult<()> {
    let bytes = as_int("cuFuncSetAttribute", u64::from(bytes))?;
    // SAFETY: the caller guarantees the handle is live.
    check("cuFuncSetAttribute", unsafe {
        cu::cuFuncSetAttribute(
            func.raw() as cu::CUfunction,
            cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes,
        )
    })
}

/// Threads per block this entry point may be launched with.
///
/// The driver's own answer, which is the `__launch_bounds__` the unit was
/// compiled with when there is one and the device maximum when there is not -
/// and which is therefore a property of the COMPILED entry rather than of the
/// device. That is what the caller wants: a variant compiled for 1024 lanes on
/// a part that allows 1024 is viable, and the same variant on a part that
/// allows 512 is not, and neither question can be answered from the device
/// limit alone.
///
/// # Safety
///
/// `func` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the device cannot answer for this entry point.
pub(crate) unsafe fn func_max_threads_per_block(func: CuFunction) -> SysResult<u32> {
    const OP: &str = "cuFuncGetAttribute";
    let mut value: c_int = 0;
    // SAFETY: the caller guarantees the handle is live; `value` is a live local
    // of the type the driver writes.
    check(OP, unsafe {
        cu::cuFuncGetAttribute(
            &raw mut value,
            cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            func.raw() as cu::CUfunction,
        )
    })?;
    u32::try_from(value).map_err(|_| SysError::Host {
        op: OP,
        what: "the device reported a negative thread limit",
    })
}

/// Blocks of `func` that stay resident on one multiprocessor.
///
/// # Safety
///
/// `func` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the device cannot answer for this entry point.
pub(crate) unsafe fn occupancy_max_active_blocks(
    func: CuFunction,
    block_threads: u32,
    smem: u32,
) -> SysResult<u32> {
    const OP: &str = "cuOccupancyMaxActiveBlocksPerMultiprocessor";
    let threads = as_int(OP, u64::from(block_threads))?;
    let smem = as_size(OP, u64::from(smem))?;
    let mut blocks: c_int = 0;
    // SAFETY: the caller guarantees the handle is live; `blocks` is a live
    // local of the type the driver writes.
    check(OP, unsafe {
        cu::cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &raw mut blocks,
            func.raw() as cu::CUfunction,
            threads,
            smem,
        )
    })?;
    u32::try_from(blocks).map_err(|_| SysError::Host {
        op: OP,
        what: "the device reported a negative occupancy",
    })
}

/// Queues an ordinary launch on `stream`.
///
/// Grid, block and shared-memory size go through untouched. Nothing here
/// divides, rounds up or reinterprets a dimension: the geometry a caller
/// computed is the geometry the device runs, because a backend that silently
/// adjusted one would make every kernel's index arithmetic a guess.
///
/// # Safety
///
/// `params` must hold exactly one pointer per declared kernel parameter, in
/// order, each addressing a live value of that parameter's type and size;
/// `func` and `stream` must be live. Every device address reachable from those
/// values must name memory the kernel is allowed to touch.
///
/// # Errors
///
/// [`SysError::Driver`] when the launch is refused. A fault *inside* the kernel
/// is reported by the next synchronise, not here.
pub(crate) unsafe fn launch_kernel(
    func: CuFunction,
    grid: Extent3,
    block: Extent3,
    smem: u32,
    stream: CuStream,
    params: &mut [*mut c_void],
) -> SysResult<()> {
    // SAFETY: the caller guarantees the parameter array matches the entry
    // point's signature and that both handles are live; `params` is a live
    // exclusive borrow for the whole call and the driver copies the argument
    // values out of it before returning.
    check("cuLaunchKernel", unsafe {
        cu::cuLaunchKernel(
            func.raw() as cu::CUfunction,
            grid.x,
            grid.y,
            grid.z,
            block.x,
            block.y,
            block.z,
            smem,
            stream.raw() as cu::CUstream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    })
}

/// Queues a launch whose whole grid must be resident at once.
///
/// # Safety
///
/// As [`launch_kernel`], and the grid must additionally fit the device's
/// co-residency limit for this entry point — a grid that does not is refused
/// rather than run, but a grid that fits and whose blocks then wait on each
/// other incorrectly will hang the device.
///
/// # Errors
///
/// [`SysError::Driver`] when the launch is refused, which includes a grid the
/// device cannot make co-resident.
pub(crate) unsafe fn launch_cooperative(
    func: CuFunction,
    grid: Extent3,
    block: Extent3,
    smem: u32,
    stream: CuStream,
    params: &mut [*mut c_void],
) -> SysResult<()> {
    // SAFETY: as `launch_kernel`, plus the caller's co-residency guarantee.
    check("cuLaunchCooperativeKernel", unsafe {
        cu::cuLaunchCooperativeKernel(
            func.raw() as cu::CUfunction,
            grid.x,
            grid.y,
            grid.z,
            block.x,
            block.y,
            block.z,
            smem,
            stream.raw() as cu::CUstream,
            params.as_mut_ptr(),
        )
    })
}

/// Puts `stream` into capture mode.
///
/// The mode is thread-local: on the capturing thread any potentially unsafe
/// call - an allocation, work submitted outside the capture - fails instead of
/// being silently left out of the graph, which turns a whole class of "the
/// graph replayed but did less than the eager pass" bug into an immediate
/// error. It is not the global mode, which forbids those calls on *every*
/// thread of the process: another thread driving its own backend instance
/// (the speech models beside the language model) has nothing to do with this
/// capture, and under the global mode each of its allocations failed while
/// one ran.
///
/// # Safety
///
/// `stream` must be live and must not already be capturing.
///
/// # Errors
///
/// [`SysError::Driver`] when the stream cannot enter capture mode.
pub(crate) unsafe fn stream_begin_capture(stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees the stream is live and not already
    // capturing.
    check("cuStreamBeginCapture", unsafe {
        cu::cuStreamBeginCapture_v2(
            stream.raw() as cu::CUstream,
            cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    })
}

/// Takes `stream` out of capture mode and yields what it captured.
///
/// # Safety
///
/// `stream` must be the stream a capture was begun on.
///
/// # Errors
///
/// [`SysError::Driver`] when the capture was invalidated — which is how the
/// strict capture mode reports illegal work — and [`SysError::Host`] when the
/// driver reports success but hands back nothing.
pub(crate) unsafe fn stream_end_capture(stream: CuStream) -> SysResult<CuGraph> {
    let mut graph: cu::CUgraph = std::ptr::null_mut();
    // SAFETY: the caller guarantees the stream is the capturing one; `graph` is
    // a live local of the type the driver writes.
    check("cuStreamEndCapture", unsafe {
        cu::cuStreamEndCapture(stream.raw() as cu::CUstream, &raw mut graph)
    })?;
    if graph.is_null() {
        return Err(SysError::Host {
            op: "cuStreamEndCapture",
            what: "the capture produced no graph",
        });
    }
    Ok(CuGraph::from_raw(graph as usize))
}

/// Turns a captured graph into a replayable one.
///
/// # Safety
///
/// `graph` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when the graph cannot be instantiated.
pub(crate) unsafe fn graph_instantiate(graph: CuGraph) -> SysResult<CuGraphExec> {
    let mut exec: cu::CUgraphExec = std::ptr::null_mut();
    // SAFETY: the caller guarantees the graph is live; `exec` is a live local
    // of the type the driver writes. No flags: this backend never auto-frees
    // or uploads a graph at instantiation.
    check("cuGraphInstantiateWithFlags", unsafe {
        cu::cuGraphInstantiateWithFlags(&raw mut exec, graph.raw() as cu::CUgraph, 0)
    })?;
    Ok(CuGraphExec::from_raw(exec as usize))
}

/// Assigns per-node scheduling priorities to kernel nodes in `graph` and
/// instantiates it with `CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY`.
///
/// Kernel nodes whose function handle is in `low_funcs` receive `least_prio`;
/// all other kernel nodes receive `greatest_prio`. Driver/library kernel nodes
/// that reject parameter queries or attribute writes are skipped rather than
/// failing instantiation.
///
/// # Safety
///
/// `graph` must be live.
///
/// # Errors
///
/// [`SysError::Driver`] when querying graph nodes or instantiating the graph
/// fails.
pub(crate) unsafe fn graph_instantiate_with_priorities(
    graph: CuGraph,
    greatest_prio: i32,
    least_prio: i32,
    low_funcs: &std::collections::HashSet<usize>,
) -> SysResult<CuGraphExec> {
    let raw_graph = graph.raw() as cu::CUgraph;
    let mut num_nodes: usize = 0;
    // SAFETY: `raw_graph` is live; null buffer queries the node count.
    check("cuGraphGetNodes", unsafe {
        cu::cuGraphGetNodes(raw_graph, std::ptr::null_mut(), &raw mut num_nodes)
    })?;
    if num_nodes > 0 {
        let mut nodes: Vec<cu::CUgraphNode> = vec![std::ptr::null_mut(); num_nodes];
        // SAFETY: `nodes` has space for `num_nodes` handles.
        check("cuGraphGetNodes", unsafe {
            cu::cuGraphGetNodes(raw_graph, nodes.as_mut_ptr(), &raw mut num_nodes)
        })?;
        let mut n_high = 0usize;
        let mut n_low = 0usize;
        for &node in &nodes[..num_nodes] {
            let mut node_type = cu::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            // SAFETY: `node` was returned by `cuGraphGetNodes` for `raw_graph`.
            if unsafe { cu::cuGraphNodeGetType(node, &raw mut node_type) }
                != cu::CUresult::CUDA_SUCCESS
                || node_type != cu::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL
            {
                continue;
            }
            // SAFETY: zeroed POD struct filled by `cuGraphKernelNodeGetParams_v2`.
            let mut params: cu::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
            // SAFETY: `node` is a kernel node in `raw_graph` and `params` is a live local.
            let got_params = unsafe { cu::cuGraphKernelNodeGetParams_v2(node, &raw mut params) };
            let is_low = if got_params == cu::CUresult::CUDA_SUCCESS {
                low_funcs.contains(&(params.func as usize))
            } else {
                false
            };
            let prio = if is_low { least_prio } else { greatest_prio };
            let attr = cu::CUkernelNodeAttrValue { priority: prio };
            // SAFETY: `node` is a kernel node in `raw_graph` and `attr` carries
            // a valid priority value returned by `cuCtxGetStreamPriorityRange`.
            let status = unsafe {
                cu::cuGraphKernelNodeSetAttribute(
                    node,
                    cu::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PRIORITY,
                    &raw const attr,
                )
            };
            if status == cu::CUresult::CUDA_SUCCESS {
                if is_low {
                    n_low += 1;
                } else {
                    n_high += 1;
                }
            }
        }
        tracing::debug!(
            num_nodes,
            n_high,
            n_low,
            greatest_prio,
            least_prio,
            "configured CUDA graph kernel node priorities"
        );
    }
    let mut exec: cu::CUgraphExec = std::ptr::null_mut();
    let flags = cu::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY as u64;
    // SAFETY: `raw_graph` is live; `exec` is a live local; `flags` enables per-node priority.
    check("cuGraphInstantiateWithFlags", unsafe {
        cu::cuGraphInstantiateWithFlags(&raw mut exec, raw_graph, flags)
    })?;
    Ok(CuGraphExec::from_raw(exec as usize))
}

/// Releases a captured graph.
///
/// Safe to call as soon as the graph has been instantiated: the instantiated
/// copy does not borrow from it.
///
/// # Safety
///
/// `graph` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the destroy.
pub(crate) unsafe fn graph_destroy(graph: CuGraph) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check("cuGraphDestroy", unsafe {
        cu::cuGraphDestroy(graph.raw() as cu::CUgraph)
    })
}

/// Releases an instantiated graph.
///
/// # Safety
///
/// `exec` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Driver`] when the driver refuses the destroy.
pub(crate) unsafe fn graph_exec_destroy(exec: CuGraphExec) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check("cuGraphExecDestroy", unsafe {
        cu::cuGraphExecDestroy(exec.raw() as cu::CUgraphExec)
    })
}

/// Replays an instantiated graph on `stream`.
///
/// # Safety
///
/// `exec` and `stream` must be live, and every buffer the graph names must
/// still be allocated at the address it was captured with. A graph bakes its
/// addresses in at capture: nothing updates them afterwards, so a replay after
/// a reallocation reads whatever now lives there.
///
/// # Errors
///
/// [`SysError::Driver`] when the replay cannot be queued.
pub(crate) unsafe fn graph_launch(exec: CuGraphExec, stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees both handles are live and that the graph's
    // baked-in addresses are still valid.
    check("cuGraphLaunch", unsafe {
        cu::cuGraphLaunch(exec.raw() as cu::CUgraphExec, stream.raw() as cu::CUstream)
    })
}

/// Opens a classic math-library handle.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses a handle.
pub(crate) fn blas_create() -> SysResult<CuBlas> {
    if !blas_library_present() {
        return Err(SysError::missing_library("libcublas"));
    }
    let mut handle: blas::cublasHandle_t = std::ptr::null_mut();
    // SAFETY: `handle` is a live local of the type the library writes.
    check_blas("cublasCreate", unsafe {
        blas::cublasCreate_v2(&raw mut handle)
    })?;
    Ok(CuBlas::from_raw(handle as usize))
}

/// Closes a classic math-library handle.
///
/// # Safety
///
/// `handle` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the destroy.
pub(crate) unsafe fn blas_destroy(handle: CuBlas) -> SysResult<()> {
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check_blas("cublasDestroy", unsafe {
        blas::cublasDestroy_v2(handle.raw() as blas::cublasHandle_t)
    })
}

/// Binds the stream every later call on `handle` runs on.
///
/// This is what lets a matrix multiply be part of a captured graph: the library
/// records its work on whatever stream it is bound to, so a capture that did
/// not rebind it first would either miss the multiply or fail outright.
///
/// # Safety
///
/// `handle` and `stream` must be live.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the binding.
pub(crate) unsafe fn blas_set_stream(handle: CuBlas, stream: CuStream) -> SysResult<()> {
    // SAFETY: the caller guarantees both handles are live.
    check_blas("cublasSetStream", unsafe {
        blas::cublasSetStream_v2(
            handle.raw() as blas::cublasHandle_t,
            stream.raw() as blas::cudaStream_t,
        )
    })
}

/// Chooses between reduced-precision and full-precision accumulation.
///
/// # Safety
///
/// `handle` must be live.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the mode.
pub(crate) unsafe fn blas_set_math_mode(handle: CuBlas, tf32: bool) -> SysResult<()> {
    let mode = if tf32 {
        blas::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
    } else {
        blas::cublasMath_t::CUBLAS_DEFAULT_MATH
    };
    // SAFETY: the caller guarantees the handle is live.
    check_blas("cublasSetMathMode", unsafe {
        blas::cublasSetMathMode(handle.raw() as blas::cublasHandle_t, mode)
    })
}

/// The library's spelling of an operand's transposition.
const fn blas_op(op: Op) -> blas::cublasOperation_t {
    match op {
        Op::N => blas::cublasOperation_t::CUBLAS_OP_N,
        Op::T => blas::cublasOperation_t::CUBLAS_OP_T,
    }
}

/// The library's spelling of an operand's element type.
const fn blas_dtype(dtype: MathType) -> blas::cudaDataType {
    match dtype {
        MathType::F32 => blas::cudaDataType::CUDA_R_32F,
        MathType::F16 => blas::cudaDataType::CUDA_R_16F,
        MathType::Bf16 => blas::cudaDataType::CUDA_R_16BF,
    }
}

/// The element type the *accumulator* is written back as.
///
/// Always single precision, for the same reason [`blas_compute`] always is: the
/// operand type says how the inputs are stored and the compute type says what
/// the multiply accumulates in, and the destination of every multiply this
/// engine issues is a single-precision activation. Handing the library the
/// operand type here instead is not a refusal - it is a successful call that
/// writes halves into a float buffer, so a chunk wide enough to reach this tier
/// comes back as noise and a narrow one, which never reaches it, does not.
///
/// The one exception is a call that asked for a half-precision destination
/// outright, which the engine makes only where the buffer it writes is read as
/// halves.
const fn blas_out_dtype(out_half: bool) -> blas::cudaDataType {
    if out_half {
        blas::cudaDataType::CUDA_R_16F
    } else {
        blas::cudaDataType::CUDA_R_32F
    }
}

/// The accumulator this call asks for.
///
/// Always single precision. `tf32` only chooses whether single-precision
/// *operands* may be rounded on their way into the multiplier; it never changes
/// what the accumulator is, and half and brain-float operands accumulate in
/// single precision either way.
const fn blas_compute(dtype: MathType, tf32: bool) -> blas::cublasComputeType_t {
    match dtype {
        MathType::F32 if tf32 => blas::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        MathType::F32 | MathType::F16 | MathType::Bf16 => {
            blas::cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
    }
}

/// Queues one matrix multiply.
///
/// # Safety
///
/// Every address in `call` must lie inside a live allocation large enough for
/// the dimensions and strides the call declares.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the call.
pub(crate) unsafe fn blas_gemm(handle: CuBlas, call: &GemmCall) -> SysResult<()> {
    let alpha = call.alpha;
    let beta = call.beta;
    // SAFETY: the caller guarantees every device range; `alpha` and `beta` are
    // live locals the library reads during the call, and the handle is live.
    check_blas("cublasGemmEx", unsafe {
        blas::cublasGemmEx(
            handle.raw() as blas::cublasHandle_t,
            blas_op(call.op_a),
            blas_op(call.op_b),
            call.m,
            call.n,
            call.k,
            (&raw const alpha).cast::<c_void>(),
            call.a.raw() as *const c_void,
            blas_dtype(call.dtype),
            call.lda,
            call.b.raw() as *const c_void,
            blas_dtype(call.dtype),
            call.ldb,
            (&raw const beta).cast::<c_void>(),
            call.c.raw() as *mut c_void,
            blas_out_dtype(call.out_half),
            call.ldc,
            blas_compute(call.dtype, call.tf32),
            blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    })
}

/// Queues a batch of matrix multiplies at fixed strides.
///
/// # Safety
///
/// As [`blas_gemm`], with each allocation additionally covering
/// `stride * (count - 1)` further elements.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the call.
pub(crate) unsafe fn blas_gemm_strided(
    handle: CuBlas,
    call: &GemmCall,
    stride: &GemmStride,
) -> SysResult<()> {
    let alpha = call.alpha;
    let beta = call.beta;
    // SAFETY: as `blas_gemm`, and the caller additionally guarantees every
    // batch element stays inside its allocation.
    check_blas("cublasGemmStridedBatchedEx", unsafe {
        blas::cublasGemmStridedBatchedEx(
            handle.raw() as blas::cublasHandle_t,
            blas_op(call.op_a),
            blas_op(call.op_b),
            call.m,
            call.n,
            call.k,
            (&raw const alpha).cast::<c_void>(),
            call.a.raw() as *const c_void,
            blas_dtype(call.dtype),
            call.lda,
            stride.a,
            call.b.raw() as *const c_void,
            blas_dtype(call.dtype),
            call.ldb,
            stride.b,
            (&raw const beta).cast::<c_void>(),
            call.c.raw() as *mut c_void,
            blas_out_dtype(call.out_half),
            call.ldc,
            stride.c,
            stride.count,
            blas_compute(call.dtype, call.tf32),
            blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    })
}

/// Opens a heuristic-driven math-library handle.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses a handle.
pub(crate) fn blas_lt_create() -> SysResult<CuBlasLt> {
    if !blas_lt_library_present() {
        return Err(SysError::missing_library("libcublasLt"));
    }
    let mut handle: lt::cublasLtHandle_t = std::ptr::null_mut();
    // SAFETY: `handle` is a live local of the type the library writes.
    check_lt("cublasLtCreate", unsafe {
        lt::cublasLtCreate(&raw mut handle)
    })?;
    Ok(CuBlasLt::from_raw(handle as usize))
}

/// Closes a heuristic-driven math-library handle.
///
/// # Safety
///
/// `handle` must be live and must not be destroyed twice.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses the destroy.
pub(crate) unsafe fn blas_lt_destroy(handle: CuBlasLt) -> SysResult<()> {
    algo_cache().lock().clear();
    pin_cache().lock().clear();
    // SAFETY: the caller guarantees the handle is live and unreleased.
    check_lt("cublasLtDestroy", unsafe {
        lt::cublasLtDestroy(handle.raw() as lt::cublasLtHandle_t)
    })
}

/// What makes two heuristic queries the same question.
///
/// The library's own answer depends on nothing else: same shapes, same
/// transpositions, same element type, same workspace budget means the same
/// best algorithm. Caching on exactly that is what removes a heuristic query
/// from every decode step without ever returning an algorithm chosen for a
/// different problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AlgoKey {
    op_a: bool,
    op_b: bool,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
    dtype: u32,
    tf32: bool,
    workspace: u64,
}

/// Largest number of distinct problem shapes whose chosen algorithm is kept.
///
/// A decode loop asks about a handful of shapes forever; a prefill loop asks
/// about a few more. The bound exists so that a workload that keeps inventing
/// shapes cannot grow this without limit, and it is enforced by clearing rather
/// than evicting one entry, because the next few queries repopulate it and a
/// least-recently-used list would cost more than the query it saves.
const ALGO_CACHE_CAP: usize = 256;

/// The process-wide algorithm cache.
type AlgoCache = Mutex<HashMap<AlgoKey, lt::cublasLtMatmulAlgo_t>>;

/// The cache, created on first use.
fn algo_cache() -> &'static AlgoCache {
    static CACHE: std::sync::OnceLock<AlgoCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Owns one heuristic-path descriptor for the length of a call.
///
/// The library's descriptors are created and destroyed explicitly, and a `?`
/// between the two would leak one on every failure. Each of these releases its
/// own on drop, so the failure paths need no cleanup at all.
struct LtDesc(lt::cublasLtMatmulDesc_t);

impl Drop for LtDesc {
    fn drop(&mut self) {
        // SAFETY: the handle was created by `cublasLtMatmulDescCreate` and this
        // is the only owner, so it is live and has not been destroyed.
        let status = unsafe { lt::cublasLtMatmulDescDestroy(self.0) };
        if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            tracing::error!(status = status as i32, "matmul descriptor destroy failed");
        }
    }
}

/// Owns one heuristic-path matrix layout for the length of a call.
struct LtLayout(lt::cublasLtMatrixLayout_t);

impl Drop for LtLayout {
    fn drop(&mut self) {
        // SAFETY: the handle was created by `cublasLtMatrixLayoutCreate` and
        // this is the only owner, so it is live and has not been destroyed.
        let status = unsafe { lt::cublasLtMatrixLayoutDestroy(self.0) };
        if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            tracing::error!(status = status as i32, "matrix layout destroy failed");
        }
    }
}

/// Owns one heuristic-path preference block for the length of a call.
struct LtPreference(lt::cublasLtMatmulPreference_t);

impl Drop for LtPreference {
    fn drop(&mut self) {
        // SAFETY: the handle was created by `cublasLtMatmulPreferenceCreate`
        // and this is the only owner, so it is live and has not been destroyed.
        let status = unsafe { lt::cublasLtMatmulPreferenceDestroy(self.0) };
        if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            tracing::error!(status = status as i32, "matmul preference destroy failed");
        }
    }
}

/// The heuristic library's spelling of an operand's element type.
const fn lt_dtype(dtype: MathType) -> lt::cudaDataType {
    match dtype {
        MathType::F32 => lt::cudaDataType::CUDA_R_32F,
        MathType::F16 => lt::cudaDataType::CUDA_R_16F,
        MathType::Bf16 => lt::cudaDataType::CUDA_R_16BF,
    }
}

/// The accumulator the heuristic path asks for; see [`blas_compute`].
const fn lt_compute(dtype: MathType, tf32: bool) -> lt::cublasComputeType_t {
    match dtype {
        MathType::F32 if tf32 => lt::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        MathType::F32 | MathType::F16 | MathType::Bf16 => {
            lt::cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
    }
}

/// Builds the operation descriptor, both layouts and the accumulator layout.
///
/// Split out of [`blas_lt_matmul`] so the guards above have one obvious scope
/// and the call itself stays readable.
fn lt_setup(call: &GemmCall) -> SysResult<(LtDesc, LtLayout, LtLayout, LtLayout)> {
    let scale = lt::cudaDataType::CUDA_R_32F;
    let mut desc: lt::cublasLtMatmulDesc_t = std::ptr::null_mut();
    // SAFETY: `desc` is a live local of the type the library writes.
    check_lt("cublasLtMatmulDescCreate", unsafe {
        lt::cublasLtMatmulDescCreate(&raw mut desc, lt_compute(call.dtype, call.tf32), scale)
    })?;
    let desc = LtDesc(desc);

    for (attr, op) in [
        (
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            call.op_a,
        ),
        (
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            call.op_b,
        ),
    ] {
        let value: i32 = match op {
            Op::N => 0,
            Op::T => 1,
        };
        // SAFETY: `desc.0` is live and owned here; `value` is a live local of
        // exactly the width declared, which the library copies during the call.
        check_lt("cublasLtMatmulDescSetAttribute", unsafe {
            lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                attr,
                (&raw const value).cast::<c_void>(),
                size_of::<i32>(),
            )
        })?;
    }

    // Column-major layouts, so the stored extents of an operand are its
    // pre-transposition shape: the transposition flags above are what tell the
    // library how to read them.
    let (a_rows, a_cols) = match call.op_a {
        Op::N => (call.m, call.k),
        Op::T => (call.k, call.m),
    };
    let (b_rows, b_cols) = match call.op_b {
        Op::N => (call.k, call.n),
        Op::T => (call.n, call.k),
    };
    let a = lt_layout(call.dtype, a_rows, a_cols, call.lda)?;
    let b = lt_layout(call.dtype, b_rows, b_cols, call.ldb)?;
    // Single precision unless the call asked for halves: see `blas_out_dtype`.
    let out = if call.out_half {
        MathType::F16
    } else {
        MathType::F32
    };
    let c = lt_layout(out, call.m, call.n, call.ldc)?;
    Ok((desc, a, b, c))
}

/// One matrix layout of the given element type, extents and leading dimension.
fn lt_layout(dtype: MathType, rows: i32, cols: i32, ld: i32) -> SysResult<LtLayout> {
    let rows = u64::try_from(rows).map_err(|_| SysError::Host {
        op: "cublasLtMatrixLayoutCreate",
        what: "a matrix extent is negative",
    })?;
    let cols = u64::try_from(cols).map_err(|_| SysError::Host {
        op: "cublasLtMatrixLayoutCreate",
        what: "a matrix extent is negative",
    })?;
    let mut layout: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
    // SAFETY: `layout` is a live local of the type the library writes.
    check_lt("cublasLtMatrixLayoutCreate", unsafe {
        lt::cublasLtMatrixLayoutCreate(&raw mut layout, lt_dtype(dtype), rows, cols, i64::from(ld))
    })?;
    Ok(LtLayout(layout))
}

/// Queues one matrix multiply through the heuristic path.
///
/// The library is asked which algorithm to use once per problem shape and the
/// answer is remembered; a decode loop runs the same handful of shapes for the
/// life of the process, so re-asking every step would spend measurable time
/// re-deriving an answer that cannot have changed.
///
/// # Safety
///
/// As [`blas_gemm`], and `workspace .. workspace + workspace_bytes` must be a
/// live allocation this call may overwrite.
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses any step, and
/// [`SysError::Host`] when it reports no usable algorithm for this shape.
pub(crate) unsafe fn blas_lt_matmul(
    handle: CuBlasLt,
    call: &GemmCall,
    workspace: DevicePtr,
    workspace_bytes: u64,
    stream: CuStream,
) -> SysResult<()> {
    let lt_handle = handle.raw() as lt::cublasLtHandle_t;
    let (desc, a, b, c) = lt_setup(call)?;
    let key = AlgoKey {
        op_a: matches!(call.op_a, Op::T),
        op_b: matches!(call.op_b, Op::T),
        m: call.m,
        n: call.n,
        k: call.k,
        lda: call.lda,
        ldb: call.ldb,
        ldc: call.ldc,
        dtype: lt_dtype(call.dtype) as u32,
        tf32: call.tf32,
        workspace: workspace_bytes,
    };

    let algo = if let Some(algo) = algo_cache().lock().get(&key).copied() {
        algo
    } else {
        // SAFETY: every handle passed here is live and owned by this call.
        let algo = unsafe { lt_heuristic(lt_handle, &desc, &a, &b, &c, workspace_bytes) }?;
        let mut cache = algo_cache().lock();
        if cache.len() >= ALGO_CACHE_CAP {
            tracing::debug!(
                cap = ALGO_CACHE_CAP,
                "matmul algorithm cache full; clearing"
            );
            cache.clear();
        }
        cache.insert(key, algo);
        algo
    };

    let alpha = call.alpha;
    let beta = call.beta;
    let workspace_size = as_size("cublasLtMatmul", workspace_bytes)?;
    // SAFETY: the caller guarantees every device range and the workspace;
    // `alpha`, `beta` and `algo` are live locals the library reads during the
    // call, and the descriptors live until this function returns.
    check_lt("cublasLtMatmul", unsafe {
        lt::cublasLtMatmul(
            lt_handle,
            desc.0,
            (&raw const alpha).cast::<c_void>(),
            call.a.raw() as *const c_void,
            a.0,
            call.b.raw() as *const c_void,
            b.0,
            (&raw const beta).cast::<c_void>(),
            call.c.raw() as *const c_void,
            c.0,
            call.c.raw() as *mut c_void,
            c.0,
            &raw const algo,
            workspace.raw() as *mut c_void,
            workspace_size,
            stream.raw() as lt::cudaStream_t,
        )
    })
}

/// The column count a pinned algorithm is chosen at.
///
/// Any fixed number keeps the promise - what matters is that the choice never
/// sees the caller's own column count - and this one is a whole prefill chunk,
/// the shape the pinned tier spends nearly all of its time on.
const PIN_REFERENCE_COLUMNS: i32 = 4_096;

/// What makes two pinned multiplies the same question: [`AlgoKey`] without the
/// column count or a workspace, and with the output precision, which the
/// ordinary key reads off the element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PinKey {
    op_a: Op,
    op_b: Op,
    m: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
    dtype: u32,
    tf32: bool,
    out_half: bool,
}

/// The process-wide pinned-algorithm table. Unbounded, because it holds one
/// entry per projection shape and a model has a few dozen.
type PinCache = Mutex<HashMap<PinKey, lt::cublasLtMatmulAlgo_t>>;

/// The table, created on first use.
fn pin_cache() -> &'static PinCache {
    static CACHE: std::sync::OnceLock<PinCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Sets one attribute of an algorithm's configuration.
fn algo_set(
    algo: &mut lt::cublasLtMatmulAlgo_t,
    attr: lt::cublasLtMatmulAlgoConfigAttributes_t,
    value: u32,
) -> SysResult<()> {
    // SAFETY: `algo` is a live, initialised algorithm the caller owns, and
    // `value` a live local of exactly the width declared, copied by the call.
    check_lt("cublasLtMatmulAlgoConfigSetAttribute", unsafe {
        lt::cublasLtMatmulAlgoConfigSetAttribute(
            &raw mut *algo,
            attr,
            (&raw const value).cast::<c_void>(),
            size_of::<u32>(),
        )
    })
}

/// The algorithm every multiply of `call`'s shape takes, whatever its column
/// count: the library's choice at [`PIN_REFERENCE_COLUMNS`] columns with no
/// workspace, then held to one slice of the contraction.
///
/// # Safety
///
/// `handle` must be live.
unsafe fn pinned_algo(
    handle: lt::cublasLtHandle_t,
    call: &GemmCall,
) -> SysResult<lt::cublasLtMatmulAlgo_t> {
    let key = PinKey {
        op_a: call.op_a,
        op_b: call.op_b,
        m: call.m,
        k: call.k,
        lda: call.lda,
        ldb: call.ldb,
        ldc: call.ldc,
        dtype: lt_dtype(call.dtype) as u32,
        tf32: call.tf32,
        out_half: call.out_half,
    };
    if let Some(algo) = pin_cache().lock().get(&key).copied() {
        return Ok(algo);
    }
    // The reference problem is described, never run, so a transposed right
    // operand's leading dimension only has to be wide enough to describe it.
    let reference = GemmCall {
        n: PIN_REFERENCE_COLUMNS,
        ldb: match call.op_b {
            Op::N => call.ldb,
            Op::T => call.ldb.max(PIN_REFERENCE_COLUMNS),
        },
        ..*call
    };
    let (desc, a, b, c) = lt_setup(&reference)?;
    // No workspace: a split contraction reduces through one, and an algorithm
    // that cannot run without it is not one this tier may take.
    // SAFETY: every handle is live for the call.
    let mut algo = unsafe { lt_heuristic(handle, &desc, &a, &b, &c, 0) }?;
    algo_set(
        &mut algo,
        lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        1,
    )?;
    algo_set(
        &mut algo,
        lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
        lt::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as u32,
    )?;
    pin_cache().lock().insert(key, algo);
    Ok(algo)
}

/// Queues one matrix multiply through the heuristic path with its algorithm
/// pinned per shape, so a column sums the same way at every column count.
///
/// # Safety
///
/// As [`blas_gemm`].
///
/// # Errors
///
/// [`SysError::Math`] when the library refuses any step - including when the
/// pinned algorithm cannot run at this column count, which is a refusal rather
/// than a quiet change of algorithm - and [`SysError::Host`] when it offers
/// none for the reference shape.
pub(crate) unsafe fn blas_lt_matmul_pinned(
    handle: CuBlasLt,
    call: &GemmCall,
    stream: CuStream,
) -> SysResult<()> {
    let lt_handle = handle.raw() as lt::cublasLtHandle_t;
    // SAFETY: the caller guarantees the handle is live.
    let algo = unsafe { pinned_algo(lt_handle, call) }?;
    let (desc, a, b, c) = lt_setup(call)?;
    let mut fit = std::mem::MaybeUninit::<lt::cublasLtMatmulHeuristicResult_t>::zeroed();
    // SAFETY: every handle is live; `algo` and `fit` are live locals of the
    // types the library reads and writes.
    check_lt("cublasLtMatmulAlgoCheck", unsafe {
        lt::cublasLtMatmulAlgoCheck(
            lt_handle,
            desc.0,
            a.0,
            b.0,
            c.0,
            c.0,
            &raw const algo,
            fit.as_mut_ptr(),
        )
    })?;
    // SAFETY: the check succeeded, so the library filled the result.
    let fit = unsafe { fit.assume_init() };
    if fit.workspaceSize != 0 {
        return Err(SysError::Host {
            op: "cublasLtMatmulAlgoCheck",
            what: "the pinned algorithm asks for a workspace at this column count",
        });
    }
    let alpha = call.alpha;
    let beta = call.beta;
    // SAFETY: the caller guarantees every device range; `alpha`, `beta` and
    // `algo` are live locals the library reads during the call, and the
    // descriptors live until this function returns.
    check_lt("cublasLtMatmul", unsafe {
        lt::cublasLtMatmul(
            lt_handle,
            desc.0,
            (&raw const alpha).cast::<c_void>(),
            call.a.raw() as *const c_void,
            a.0,
            call.b.raw() as *const c_void,
            b.0,
            (&raw const beta).cast::<c_void>(),
            call.c.raw() as *const c_void,
            c.0,
            call.c.raw() as *mut c_void,
            c.0,
            &raw const algo,
            std::ptr::null_mut(),
            0,
            stream.raw() as lt::cudaStream_t,
        )
    })
}

/// Asks the library which algorithm fits this problem best.
///
/// # Safety
///
/// Every handle must be live for the duration of the call.
unsafe fn lt_heuristic(
    handle: lt::cublasLtHandle_t,
    desc: &LtDesc,
    a: &LtLayout,
    b: &LtLayout,
    c: &LtLayout,
    workspace_bytes: u64,
) -> SysResult<lt::cublasLtMatmulAlgo_t> {
    let mut pref: lt::cublasLtMatmulPreference_t = std::ptr::null_mut();
    // SAFETY: `pref` is a live local of the type the library writes.
    check_lt("cublasLtMatmulPreferenceCreate", unsafe {
        lt::cublasLtMatmulPreferenceCreate(&raw mut pref)
    })?;
    let pref = LtPreference(pref);
    let budget = workspace_bytes;
    // SAFETY: `pref.0` is live and owned here; `budget` is a live local of
    // exactly the width declared, which the library copies during the call.
    check_lt("cublasLtMatmulPreferenceSetAttribute", unsafe {
        lt::cublasLtMatmulPreferenceSetAttribute(
            pref.0,
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&raw const budget).cast::<c_void>(),
            size_of::<u64>(),
        )
    })?;

    let mut result = std::mem::MaybeUninit::<lt::cublasLtMatmulHeuristicResult_t>::zeroed();
    let mut found: c_int = 0;
    // SAFETY: every handle is live; `result` and `found` are live locals of the
    // types the library writes, and exactly one result is requested.
    check_lt("cublasLtMatmulAlgoGetHeuristic", unsafe {
        lt::cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc.0,
            a.0,
            b.0,
            c.0,
            c.0,
            pref.0,
            1,
            result.as_mut_ptr(),
            &raw mut found,
        )
    })?;
    if found < 1 {
        return Err(SysError::Host {
            op: "cublasLtMatmulAlgoGetHeuristic",
            what: "the library found no algorithm for this problem shape",
        });
    }
    // SAFETY: the library reported at least one result, so it initialised the
    // first element of the array it was given.
    let result = unsafe { result.assume_init() };
    Ok(result.algo)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Mx8PlanKey {
    m: i32,
    n: i32,
    k: i32,
    ldy: i32,
    out_f32: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Mx8BucketKey {
    m_bucket: i32,
    n: i32,
    k: i32,
    out_f32: bool,
}

const fn mx8_m_bucket(m: i32) -> i32 {
    if m >= 12_288 {
        16_384
    } else if m >= 6_144 {
        8_192
    } else if m >= 3_072 {
        4_096
    } else if m >= 1_536 {
        2_048
    } else {
        128
    }
}

struct Mx8CachedPlan {
    desc: LtDesc,
    a_desc: LtLayout,
    b_desc: LtLayout,
    c_desc: LtLayout,
    algo: lt::cublasLtMatmulAlgo_t,
    cands: [lt::cublasLtMatmulAlgo_t; 16],
    num_cands: usize,
    tuned: bool,
}

// SAFETY: `Mx8CachedPlan` is only accessed while holding `mx8_plan_cache()` mutex.
unsafe impl Send for Mx8CachedPlan {}

struct Mx8CacheState {
    plans: HashMap<Mx8PlanKey, Option<Mx8CachedPlan>>,
    bucket_best: HashMap<Mx8BucketKey, lt::cublasLtMatmulAlgo_t>,
}

// SAFETY: `cublasLtMatmulAlgo_t` is a plain value struct accessed only under the cache mutex.
unsafe impl Send for Mx8CacheState {}

fn mx8_plan_cache() -> &'static Mutex<Mx8CacheState> {
    static CACHE: std::sync::OnceLock<Mutex<Mx8CacheState>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(Mx8CacheState {
            plans: HashMap::new(),
            bucket_best: HashMap::new(),
        })
    })
}

fn mx8_create_desc(workspace: DevicePtr) -> Option<LtDesc> {
    let mut desc: lt::cublasLtMatmulDesc_t = std::ptr::null_mut();
    // SAFETY: `desc` is a live local pointer for `cublasLtMatmulDescCreate`.
    let st = unsafe {
        lt::cublasLtMatmulDescCreate(
            &raw mut desc,
            lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt::cudaDataType::CUDA_R_32F,
        )
    };
    if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return None;
    }
    let desc = LtDesc(desc);

    let op_t: i32 = 1; // CUBLAS_OP_T
    let op_n: i32 = 0; // CUBLAS_OP_N
    let smode = lt::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    let dummy_sf = workspace.raw() as *const c_void;

    // SAFETY: `desc.0` is live and each attribute pointer points to a live stack value of matching size.
    let ok_attrs = unsafe {
        lt::cublasLtMatmulDescSetAttribute(
            desc.0,
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            (&raw const op_t).cast::<c_void>(),
            size_of::<i32>(),
        ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                (&raw const op_n).cast::<c_void>(),
                size_of::<i32>(),
            ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                (&raw const smode).cast::<c_void>(),
                size_of::<lt::cublasLtMatmulMatrixScale_t>(),
            ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                (&raw const smode).cast::<c_void>(),
                size_of::<lt::cublasLtMatmulMatrixScale_t>(),
            ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&raw const dummy_sf).cast::<c_void>(),
                size_of::<*const c_void>(),
            ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && lt::cublasLtMatmulDescSetAttribute(
                desc.0,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                (&raw const dummy_sf).cast::<c_void>(),
                size_of::<*const c_void>(),
            ) == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
    };
    ok_attrs.then_some(desc)
}

#[expect(
    clippy::too_many_lines,
    reason = "cuBLASLt heuristic enumeration and algorithm verification"
)]
fn build_mx8_plan(
    lt_handle: lt::cublasLtHandle_t,
    key: Mx8PlanKey,
    workspace: DevicePtr,
    workspace_bytes: u64,
    bucket_best: &HashMap<Mx8BucketKey, lt::cublasLtMatmulAlgo_t>,
) -> Option<Mx8CachedPlan> {
    let desc = mx8_create_desc(workspace)?;

    let make_layout = |dt: lt::cudaDataType, rows: i32, cols: i32, ld: i32| -> Option<LtLayout> {
        let r = u64::try_from(rows).ok()?;
        let c = u64::try_from(cols).ok()?;
        let mut l: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
        // SAFETY: `l` is a live local pointer for `cublasLtMatrixLayoutCreate`.
        let st = unsafe { lt::cublasLtMatrixLayoutCreate(&raw mut l, dt, r, c, i64::from(ld)) };
        (st == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS).then_some(LtLayout(l))
    };

    let out_dt = if key.out_f32 {
        lt::cudaDataType::CUDA_R_32F
    } else {
        lt::cudaDataType::CUDA_R_16BF
    };
    let a_desc = make_layout(lt::cudaDataType::CUDA_R_8F_E4M3, key.k, key.n, key.k)?;
    let b_desc = make_layout(lt::cudaDataType::CUDA_R_8F_E4M3, key.k, key.m, key.k)?;
    let c_desc = make_layout(out_dt, key.n, key.m, key.ldy)?;

    let mut cands = [lt::cublasLtMatmulAlgo_t { data: [0; 8] }; 16];
    let bkey = Mx8BucketKey {
        m_bucket: mx8_m_bucket(key.m),
        n: key.n,
        k: key.k,
        out_f32: key.out_f32,
    };
    if let Some(&saved) = bucket_best.get(&bkey) {
        let mut chk = lt::cublasLtMatmulHeuristicResult_t {
            algo: lt::cublasLtMatmulAlgo_t { data: [0; 8] },
            workspaceSize: 0,
            state: lt::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
            wavesCount: 0.0,
            reserved: [0; 4],
        };
        // SAFETY: all handles are live and `saved`/`chk` are valid stack structs.
        let chk_st = unsafe {
            lt::cublasLtMatmulAlgoCheck(
                lt_handle,
                desc.0,
                a_desc.0,
                b_desc.0,
                c_desc.0,
                c_desc.0,
                &raw const saved,
                &raw mut chk,
            )
        };
        if chk_st == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && chk.state == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            && (chk.workspaceSize as u64) <= workspace_bytes
        {
            return Some(Mx8CachedPlan {
                desc,
                a_desc,
                b_desc,
                c_desc,
                algo: saved,
                cands,
                num_cands: 0,
                tuned: true,
            });
        }
    }

    let mut pref: lt::cublasLtMatmulPreference_t = std::ptr::null_mut();
    // SAFETY: `pref` is a live local pointer.
    if unsafe { lt::cublasLtMatmulPreferenceCreate(&raw mut pref) }
        != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
    {
        return None;
    }
    let pref = LtPreference(pref);
    let budget = workspace_bytes;
    // SAFETY: `pref.0` is live and `budget` has matching size `size_of::<u64>()`.
    let _ = unsafe {
        lt::cublasLtMatmulPreferenceSetAttribute(
            pref.0,
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&raw const budget).cast::<c_void>(),
            size_of::<u64>(),
        )
    };

    let mut results = [lt::cublasLtMatmulHeuristicResult_t {
        algo: lt::cublasLtMatmulAlgo_t { data: [0; 8] },
        workspaceSize: 0,
        state: lt::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
        wavesCount: 0.0,
        reserved: [0; 4],
    }; 16];
    let mut found: c_int = 0;
    // SAFETY: all descriptor handles are live and `results` holds 16 entries.
    let st = unsafe {
        lt::cublasLtMatmulAlgoGetHeuristic(
            lt_handle,
            desc.0,
            a_desc.0,
            b_desc.0,
            c_desc.0,
            c_desc.0,
            pref.0,
            16,
            results.as_mut_ptr(),
            &raw mut found,
        )
    };
    let found_n = usize::try_from(found).unwrap_or(0);
    if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS || found_n == 0 {
        return None;
    }

    let mut chosen: Option<lt::cublasLtMatmulAlgo_t> = None;
    let mut picked_s1 = false;
    let mut num_cands = 0usize;
    for res in results.iter().take(found_n) {
        if res.state != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            || (res.workspaceSize as u64) > workspace_bytes
        {
            continue;
        }
        let mut chk = results[0];
        // SAFETY: all handles and stack structs are live.
        let chk_st = unsafe {
            lt::cublasLtMatmulAlgoCheck(
                lt_handle,
                desc.0,
                a_desc.0,
                b_desc.0,
                c_desc.0,
                c_desc.0,
                &raw const res.algo,
                &raw mut chk,
            )
        };
        if chk_st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            || chk.state != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            || (chk.workspaceSize as u64) > workspace_bytes
        {
            continue;
        }
        if chosen.is_none() {
            chosen = Some(res.algo);
        }
        let mut splitk: i32 = 1;
        let mut red: i32 = 0;
        // SAFETY: `res.algo` and stack locals are live with matching sizes.
        let _ = unsafe {
            lt::cublasLtMatmulAlgoConfigGetAttribute(
                &raw const res.algo,
                lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                (&raw mut splitk).cast::<c_void>(),
                size_of::<i32>(),
                std::ptr::null_mut(),
            )
        };
        // SAFETY: `res.algo` and stack locals are live with matching sizes.
        let _ = unsafe {
            lt::cublasLtMatmulAlgoConfigGetAttribute(
                &raw const res.algo,
                lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                (&raw mut red).cast::<c_void>(),
                size_of::<i32>(),
                std::ptr::null_mut(),
            )
        };
        if splitk == 1 && red == 0 {
            if !picked_s1 {
                chosen = Some(res.algo);
                picked_s1 = true;
            }
            if num_cands < cands.len() {
                cands[num_cands] = res.algo;
                num_cands += 1;
            }
        }
    }
    let algo = chosen?;
    Some(Mx8CachedPlan {
        desc,
        a_desc,
        b_desc,
        c_desc,
        algo,
        cands,
        num_cands,
        tuned: false,
    })
}

/// Empirically benchmarks `plan.cands[..plan.num_cands]` on `stream` and selects
/// the fastest tile, sharing the winner across its `(M_bucket, N, K, out_f32)`
/// bucket. Must only be called when `stream` is not capturing and `beta == 0.0`.
///
/// # Safety
///
/// All device pointers in `call` and `workspace` must be live for the duration
/// of the timed launches on `stream`.
#[expect(
    clippy::too_many_lines,
    reason = "CUDA event timing loop over candidate cuBLASLt algorithms"
)]
unsafe fn autotune_mx8_plan(
    lt_handle: lt::cublasLtHandle_t,
    plan: &mut Mx8CachedPlan,
    call: &Mxfp8GemmCall,
    workspace: DevicePtr,
    workspace_size: usize,
    stream: CuStream,
) {
    let mut cap_st = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let raw_stream = stream.raw() as cu::CUstream;
    // SAFETY: `stream` is live and `cap_st` is a live local.
    let cap_rc = unsafe { cu::cuStreamIsCapturing(raw_stream, &raw mut cap_st) };
    let is_cap_ok = cap_rc == cu::CUresult::CUDA_SUCCESS;
    if !is_cap_ok || cap_st != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
        return;
    }

    let mut e0: cu::CUevent = std::ptr::null_mut();
    let mut e1: cu::CUevent = std::ptr::null_mut();
    // SAFETY: `e0` and `e1` are live locals; flag `0` enables timing.
    let ev_ok = unsafe {
        cu::cuEventCreate(&raw mut e0, 0) == cu::CUresult::CUDA_SUCCESS
            && cu::cuEventCreate(&raw mut e1, 0) == cu::CUresult::CUDA_SUCCESS
    };
    if !ev_ok {
        if !e0.is_null() {
            // SAFETY: `e0` was created above.
            let _ = unsafe { cu::cuEventDestroy_v2(e0) };
        }
        if !e1.is_null() {
            // SAFETY: `e1` was created above.
            let _ = unsafe { cu::cuEventDestroy_v2(e1) };
        }
        return;
    }

    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let mut best_ms = f32::INFINITY;
    let mut best_idx = 0usize;
    let cu_stream = stream.raw() as cu::CUstream;
    let lt_stream = stream.raw() as lt::cudaStream_t;

    for (ci, algo) in plan.cands.iter().take(plan.num_cands).enumerate() {
        // Warmup launch.
        // SAFETY: caller guarantees device pointers and handles remain live on `stream`.
        let wst = unsafe {
            lt::cublasLtMatmul(
                lt_handle,
                plan.desc.0,
                (&raw const alpha).cast::<c_void>(),
                call.w_fp8.raw() as *const c_void,
                plan.a_desc.0,
                call.x_fp8.raw() as *const c_void,
                plan.b_desc.0,
                (&raw const beta).cast::<c_void>(),
                call.y.raw() as *const c_void,
                plan.c_desc.0,
                call.y.raw() as *mut c_void,
                plan.c_desc.0,
                std::ptr::from_ref(algo),
                workspace.raw() as *mut c_void,
                workspace_size,
                lt_stream,
            )
        };
        if wst != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            continue;
        }
        // SAFETY: `e0`, `e1`, and `cu_stream` are live.
        let _ = unsafe { cu::cuEventRecord(e0, cu_stream) };
        let mut rep_ok = true;
        for _ in 0..2 {
            // SAFETY: caller guarantees device pointers and handles remain live on `stream`.
            let st = unsafe {
                lt::cublasLtMatmul(
                    lt_handle,
                    plan.desc.0,
                    (&raw const alpha).cast::<c_void>(),
                    call.w_fp8.raw() as *const c_void,
                    plan.a_desc.0,
                    call.x_fp8.raw() as *const c_void,
                    plan.b_desc.0,
                    (&raw const beta).cast::<c_void>(),
                    call.y.raw() as *const c_void,
                    plan.c_desc.0,
                    call.y.raw() as *mut c_void,
                    plan.c_desc.0,
                    std::ptr::from_ref(algo),
                    workspace.raw() as *mut c_void,
                    workspace_size,
                    lt_stream,
                )
            };
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                rep_ok = false;
                break;
            }
        }
        // SAFETY: `e0`, `e1`, and `cu_stream` are live.
        let _ = unsafe { cu::cuEventRecord(e1, cu_stream) };
        // SAFETY: `e1` was recorded on `cu_stream`.
        let _ = unsafe { cu::cuEventSynchronize(e1) };
        if rep_ok {
            let mut ms = f32::INFINITY;
            // SAFETY: both events were recorded and `e1` has completed.
            if unsafe { cu::cuEventElapsedTime_v2(&raw mut ms, e0, e1) }
                == cu::CUresult::CUDA_SUCCESS
                && ms < best_ms
            {
                best_ms = ms;
                best_idx = ci;
            }
        }
    }

    // SAFETY: `e0` and `e1` were created in this function and are no longer in use.
    let _ = unsafe { cu::cuEventDestroy_v2(e0) };
    // SAFETY: `e1` was created in this function and is no longer in use.
    let _ = unsafe { cu::cuEventDestroy_v2(e1) };

    plan.algo = plan.cands[best_idx];
    plan.tuned = true;
    tracing::debug!(
        m = call.m,
        n = call.n,
        k = call.k,
        out_f32 = call.out_f32,
        best_idx,
        num_cands = plan.num_cands,
        best_ms = format_args!("{:.3}", best_ms * 0.5),
        "autotuned cuBLASLt MXFP8 bucket"
    );
}

/// Runs one block-scaled MXFP8 (`VEC32_UE8M0`) cuBLASLt matmul.
///
/// Returns `Ok(true)` if executed, `Ok(false)` if this shape/dtype is unsupported.
///
/// # Safety
///
/// Every device pointer in `call` and `workspace` must remain live on `stream`.
pub(crate) unsafe fn blas_lt_matmul_mxfp8(
    handle: CuBlasLt,
    call: &Mxfp8GemmCall,
    workspace: DevicePtr,
    workspace_bytes: u64,
    stream: CuStream,
) -> SysResult<bool> {
    if call.m <= 0 || call.n <= 0 || call.k <= 0 || (call.k % 128) != 0 {
        return Ok(false);
    }
    let lt_handle = handle.raw() as lt::cublasLtHandle_t;
    let key = Mx8PlanKey {
        m: call.m,
        n: call.n,
        k: call.k,
        ldy: call.ldy,
        out_f32: call.out_f32,
    };
    let bkey = Mx8BucketKey {
        m_bucket: mx8_m_bucket(call.m),
        n: call.n,
        k: call.k,
        out_f32: call.out_f32,
    };

    let mut cache = mx8_plan_cache().lock();
    if !cache.plans.contains_key(&key) {
        let built = build_mx8_plan(
            lt_handle,
            key,
            workspace,
            workspace_bytes,
            &cache.bucket_best,
        );
        cache.plans.insert(key, built);
    }
    let Some(plan) = cache.plans.get_mut(&key).and_then(Option::as_mut) else {
        return Ok(false);
    };

    let a_sf = call.w_scale_lt.raw() as *const c_void;
    let b_sf = call.x_scale_lt.raw() as *const c_void;
    // SAFETY: `plan.desc.0` is live and `a_sf` is a live stack pointer.
    check_lt("cublasLtMatmulDescSetAttribute", unsafe {
        lt::cublasLtMatmulDescSetAttribute(
            plan.desc.0,
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            (&raw const a_sf).cast::<c_void>(),
            size_of::<*const c_void>(),
        )
    })?;
    // SAFETY: `plan.desc.0` is live and `b_sf` is a live stack pointer.
    check_lt("cublasLtMatmulDescSetAttribute", unsafe {
        lt::cublasLtMatmulDescSetAttribute(
            plan.desc.0,
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            (&raw const b_sf).cast::<c_void>(),
            size_of::<*const c_void>(),
        )
    })?;

    let workspace_size = as_size("cublasLtMatmul", workspace_bytes)?;
    if !plan.tuned && call.beta == 0.0 && call.m >= 512 && plan.num_cands > 1 {
        // SAFETY: caller guarantees all device pointers in `call` and `workspace` are live.
        unsafe { autotune_mx8_plan(lt_handle, plan, call, workspace, workspace_size, stream) };
        if plan.tuned {
            let winner = plan.algo;
            cache.bucket_best.insert(bkey, winner);
        }
    }

    let plan = cache
        .plans
        .get(&key)
        .and_then(Option::as_ref)
        .ok_or(SysError::Host {
            op: "cublasLtMatmul",
            what: "cached MXFP8 plan disappeared",
        })?;

    let alpha: f32 = 1.0;
    let beta: f32 = call.beta;
    // SAFETY: caller guarantees every device pointer in `call` and `workspace` remains live on `stream`.
    check_lt("cublasLtMatmul", unsafe {
        lt::cublasLtMatmul(
            lt_handle,
            plan.desc.0,
            (&raw const alpha).cast::<c_void>(),
            call.w_fp8.raw() as *const c_void,
            plan.a_desc.0,
            call.x_fp8.raw() as *const c_void,
            plan.b_desc.0,
            (&raw const beta).cast::<c_void>(),
            call.y.raw() as *const c_void,
            plan.c_desc.0,
            call.y.raw() as *mut c_void,
            plan.c_desc.0,
            &raw const plan.algo,
            workspace.raw() as *mut c_void,
            workspace_size,
            stream.raw() as lt::cudaStream_t,
        )
    })?;
    Ok(true)
}
