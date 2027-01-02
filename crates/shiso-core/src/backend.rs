//! The device abstraction.
//!
//! One trait describes everything a compute device must do: allocate, transfer,
//! launch. It is object-safe on purpose — engines hold `Arc<dyn Backend>` and
//! hand `&dyn Backend` down the call stack, so a model never knows which device
//! it is running on and a backend can be swapped without touching a call site.
//!
//! Transfers and launches are ordered: calls on one backend are ordered on a
//! single implicit stream, so a copy issued before a launch is ordered before
//! it. A device that cannot promise that ordering must not implement the trait.

use std::fmt;
use std::ops::Range;

use crate::buffer::{DeviceView, HostBytes, RawBuffer};

use crate::error::{CoreError, CoreResult};

/// A three-dimensional extent: a grid or a block, always three-dimensional.
///
/// A one-dimensional launch uses [`Extent3::linear`] rather than three
/// positional arguments, so a one-dimensional grid cannot accidentally be
/// passed as `(1, 1, x)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent3 {
    /// Fastest-varying extent.
    pub x: u32,
    /// Second dimension, `1` for a linear launch.
    pub y: u32,
    /// Third dimension, `1` for a linear launch.
    pub z: u32,
}

impl Extent3 {
    /// A one-dimensional launch of `x` units.
    #[must_use]
    pub const fn linear(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// An explicit three-dimensional launch.
    #[must_use]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Total number of units, for sizing scratch space.
    #[must_use]
    pub const fn volume(self) -> u64 {
        self.x as u64 * self.y as u64 * self.z as u64
    }
}

impl From<u32> for Extent3 {
    fn from(x: u32) -> Self {
        Self::linear(x)
    }
}

impl From<(u32, u32, u32)> for Extent3 {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Self { x, y, z }
    }
}

/// A specialization constant baked into a pipeline: a Metal function constant
/// or a CUDA template variant.
///
/// Specialization travels *inside* the [`KernelRef`], so nothing parses a name
/// suffix at launch time and a misspelled variant is a missing table entry at
/// compile time rather than a launch failure at request time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FnConst {
    /// Index of the constant in the kernel's constant table.
    pub index: u16,
    /// Its value.
    pub value: FnConstValue,
}

/// Value of a specialization constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FnConstValue {
    /// A toggle such as "apply the output gate".
    Bool(bool),
    /// Signed tile dimension.
    I16(i16),
    /// Unsigned tile dimension.
    U16(u16),
    /// Count or stride baked into the kernel.
    U32(u32),
}

/// Names one kernel entry point together with its specialization.
///
/// Values come from a generated registry or a backend's own const table, never
/// from a runtime-formatted string: a kernel that does not exist is then a
/// compile error in the table, not a failed launch under load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KernelRef {
    /// Module or library the entry point lives in.
    pub module: &'static str,
    /// Entry point name.
    pub entry: &'static str,
    /// Specialization constants baked into the pipeline.
    pub consts: &'static [FnConst],
}

impl KernelRef {
    /// An unspecialized entry point.
    #[must_use]
    pub const fn new(module: &'static str, entry: &'static str) -> Self {
        Self {
            module,
            entry,
            consts: &[],
        }
    }

    /// An entry point with a specialization table attached.
    #[must_use]
    pub const fn specialized(
        module: &'static str,
        entry: &'static str,
        consts: &'static [FnConst],
    ) -> Self {
        Self {
            module,
            entry,
            consts,
        }
    }
}

/// One kernel parameter.
///
/// Arguments are passed in kernel declaration order: ordinal *i* here is
/// parameter *i* for a CUDA launch and binding index *i* for a Metal encoder.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum KernelArg<'a> {
    /// Unsigned 32-bit scalar.
    U32(u32),
    /// Signed 32-bit scalar.
    I32(i32),
    /// Unsigned 64-bit scalar, typically a byte stride.
    U64(u64),
    /// Single-precision scalar.
    F32(f32),
    /// A range of device memory.
    Buffer(DeviceView<'a>),
    /// A by-value struct argument. Built with `bytemuck::bytes_of` at the call
    /// site so the layout comes from the struct definition, never from a
    /// hand-packed byte array.
    Bytes(&'a [u8]),
}

/// A kernel launch: grid, block, dynamic shared memory and arguments.
#[derive(Debug, Clone, Copy)]
pub struct LaunchArgs<'a> {
    /// Number of blocks.
    pub grid: Extent3,
    /// Threads per block.
    pub block: Extent3,
    /// Dynamic shared (threadgroup) memory in bytes, placed at argument index
    /// zero when nonzero.
    pub smem_bytes: u32,
    /// Parameters in declaration order.
    pub args: &'a [KernelArg<'a>],
}

impl<'a> LaunchArgs<'a> {
    /// A launch with no dynamic shared memory.
    #[must_use]
    pub const fn new(grid: Extent3, block: Extent3, args: &'a [KernelArg<'a>]) -> Self {
        Self {
            grid,
            block,
            smem_bytes: 0,
            args,
        }
    }
}

/// A compute device.
///
/// Object-safe, `Send + Sync`, and every method takes `&self`: an engine holds
/// `Arc<dyn Backend>` and hands it to whichever component needs it. Calls are
/// internally serialised and ordered on one implicit stream, so a backend that
/// cannot promise that ordering must not implement this trait.
///
/// Allocation is exposed as `alloc_raw`/`free_raw` rather than a safe
/// constructor: allocation ownership lives in
/// [`crate::buffer::DeviceBuffer`], which calls these through its `Drop`.
pub trait Backend: Send + Sync + fmt::Debug {
    /// Short stable name used in error messages and traces.
    fn backend_name(&self) -> &'static str;

    /// What names the arithmetic this device runs: two values that differ mean
    /// the same launches may compute different bits.
    ///
    /// Stored state is only reusable by a build that computes what the writer
    /// computed - a key/value row or a recurrent state from other kernels
    /// resumes into a state this build would not produce, and answers
    /// differently from a cold run - so a disk cache folds this into every key.
    /// The default is the backend's name, which is right for a backend whose
    /// kernels are compiled from sources that ship with the binary.
    fn numerics_id(&self) -> String {
        self.backend_name().to_owned()
    }

    /// Allocates `bytes` of device memory.
    #[doc(hidden)]
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device refuses the allocation. A
    /// successful call always returns a `RawBuffer` whose `bytes` is the size
    /// actually reserved, which may exceed `bytes`.
    fn alloc_raw(&self, bytes: u64) -> CoreResult<RawBuffer>;

    /// Releases a handle obtained from [`Backend::alloc_raw`].
    #[doc(hidden)]
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device refuses the free. The handle is
    /// still considered dead afterwards, so the handle is never retried.
    fn free_raw(&self, raw: RawBuffer) -> CoreResult<()>;

    /// Wraps host bytes without copying where the device supports it, otherwise
    /// allocates and copies.
    ///
    /// The default allocates and copies. A backend whose device can read host
    /// memory in place overrides this to wrap the mapping instead.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] when `range` runs past the host bytes, and
    /// whatever [`Backend::alloc_raw`] reports for the fallback copy.
    fn import_raw(&self, host: &dyn HostBytes, range: Range<usize>) -> CoreResult<RawBuffer> {
        let len = range.end.saturating_sub(range.start);
        let raw = self.alloc_raw(len as u64)?;
        let view = DeviceView::from_raw(raw, 0, len as u64);
        self.copy_h2d(view, &host.as_ref()[range])?;
        Ok(raw)
    }

    /// [`Backend::import_raw`] for a payload every reader takes a byte at a
    /// time: signed or unsigned codes read through byte loads, never as
    /// words or vectors.
    ///
    /// A device that wraps host memory in place may need a wrapped range to
    /// start on a word or vector boundary for its wider loads, and copies a
    /// range that does not. A byte payload has no such need, so a backend
    /// that can wrap it wherever it lies overrides this; the default is the
    /// ordinary import.
    ///
    /// # Errors
    ///
    /// As [`Backend::import_raw`].
    fn import_raw_bytes(&self, host: &dyn HostBytes, range: Range<usize>) -> CoreResult<RawBuffer> {
        self.import_raw(host, range)
    }
    /// Whether [`Backend::import_raw`] copies the host bytes, so nothing reads
    /// them once it returns.
    ///
    /// A loader uses this to hand a file's pages back to the kernel after each
    /// import: on a device that copies, keeping them cached costs the device's
    /// own allocations a reclaim, and on one that wraps the mapping in place
    /// dropping them would make the device read the file from disk. The
    /// default copies.
    fn imports_copy(&self) -> bool {
        true
    }

    /// Says the load is over: no more [`Backend::import_raw`] calls are coming.
    ///
    /// A backend that keeps host resources to make a burst of imports fast -
    /// page-locked staging, say - releases them here. Another import after this
    /// is still correct; it only pays to set that up again. The default has
    /// nothing to release.
    fn finish_imports(&self) {}

    /// The device's memory as its driver reports it now, or `None` when this
    /// backend cannot say.
    ///
    /// What sizing a cache to a fraction of the device reads, after the
    /// weights are resident. `None` is not zero: a caller that asked to fit a
    /// fraction refuses to start on a device that cannot answer, rather than
    /// guessing a size. The default cannot answer.
    fn memory_info(&self) -> Option<MemoryInfo> {
        None
    }

    /// Bytes the host could hand this process now without paging anything
    /// out, or `None` when the device's memory is its own.
    ///
    /// Only a device that shares memory with its host answers. The driver's
    /// working set ([`Backend::memory_info`]) is a per-process limit and
    /// knows nothing of what the rest of the machine holds: a pool sized to
    /// it alone on a busy machine is paid for in swap, by this process and
    /// every other. Free pages and file cache count; another process's
    /// private pages do not.
    fn host_available(&self) -> Option<u64> {
        None
    }

    /// The ledger this backend's allocations are counted in, or `None` when
    /// it keeps none.
    ///
    /// Every [`crate::buffer::DeviceBuffer`] made through this backend adds
    /// its bytes here under its tag and takes them back out when it drops;
    /// the backend adds its own slabs itself. `None`, the default, is a
    /// backend nothing measures - a test double - and costs nothing.
    fn ledger(&self) -> Option<&std::sync::Arc<crate::ledger::MemLedger>> {
        None
    }

    /// Resolves an entry point whose real name is only known once its module is
    /// loaded, returning `None` when this device has no such kernel.
    ///
    /// Almost every kernel in this project is named by a constant, which is why
    /// [`KernelRef`] holds `&'static str`: a kernel that does not exist is then a
    /// compile error in a table rather than a failed launch under load. One family
    /// breaks that. Template kernels get names their compiler mangles from the
    /// argument list, and the only place those names exist is inside the module
    /// the toolchain produced - they cannot be written down ahead of time without
    /// reimplementing the mangling, and a *nearly* right mangled name is worse than
    /// a wrong one, because it can silently match a different instantiation.
    ///
    /// So a backend that loads such a module reads its entry list and answers here.
    /// `logical` is how the caller names the kernel it wants; what comes back is a
    /// `KernelRef` the caller can launch, interned by the backend for the process's
    /// life - which is exactly as long as the loaded module lives.
    ///
    /// The default answers `None`: a backend whose entry names are all constants
    /// has nothing to resolve, and a caller that gets `None` should report the
    /// missing kernel rather than fall back to a guess.
    fn resolve_entry(&self, _module: &'static str, _logical: &str) -> Option<KernelRef> {
        None
    }

    /// Every entry point `module` exposes, as the built module itself spells
    /// them.
    ///
    /// The companion to [`Backend::resolve_entry`], for the case that method
    /// cannot serve: a template with several instantiations has several mangled
    /// names that all contain the template's own, and telling them apart needs
    /// the argument list each name encodes. Resolving by name is then a choice
    /// no backend can make, because the meaning of those arguments belongs to
    /// the caller's kernel table and not to the device.
    ///
    /// So the names come out whole and the caller decodes them. That is the
    /// safe direction: a decoder reads the arguments a symbol actually carries
    /// and compares them with the ones it wanted, where a *mangler* would have
    /// to reproduce the compiler's encoding and could produce a name that
    /// matches a different instantiation - which launches happily and computes
    /// the wrong thing.
    ///
    /// The default is empty, which is every backend whose entry names are all
    /// constants and every build that compiled no kernels.
    fn module_entries(&self, _module: &'static str) -> Vec<String> {
        Vec::new()
    }

    /// Whether this device needs a specialization spelled into the entry name.
    ///
    /// Metal bakes a function constant into a pipeline when the pipeline is
    /// created, so one entry point serves every specialization of it and the
    /// caller passes the constants beside the name. A CUDA module has one
    /// symbol per instantiation and no way at all to give a compiled entry a
    /// constant at launch time; `crates/shiso-cuda/src/launch.rs` refuses the
    /// attempt rather than launching the wrong variant silently, because
    /// ignoring the field would compute a different product and say nothing.
    /// A caller on such a device has to ask for the variant by name.
    ///
    /// This is a question about the device, not about a kernel, so it is one
    /// method rather than a per-kernel table: the answer is the same for every
    /// entry point a backend owns.
    ///
    /// The default is `false` - a backend that can specialize at launch says
    /// nothing here, and every caller that never specializes can ignore this
    /// entirely.
    fn specializes_by_name(&self) -> bool {
        false
    }

    /// Threads per threadgroup this device will accept for `kernel`.
    ///
    /// `None` is "cannot say", which covers both a backend that does not
    /// describe launch limits and a kernel this device would refuse to build.
    /// The two are not distinguished because the caller's response to them
    /// differs by *how many* came back `None`, not by which reason produced
    /// one: every variant `None` means the backend has no opinion and the
    /// reference shape stands, while some `None` among numbers means those
    /// particular variants are not viable.
    ///
    /// # Cost
    ///
    /// The answer is a property of the *built* pipeline, so a first call for a
    /// given kernel compiles one. That is deliberate rather than incidental:
    /// the caller that asks this question is about to launch the kernel, so
    /// the compile is work brought forward, not work added.
    fn max_block_threads(&self, _kernel: KernelRef) -> Option<u32> {
        None
    }

    /// Copies host bytes into a device range.
    ///
    /// `src.len()` must equal `dst.len()`: a short or long source is
    /// [`crate::CoreError::OutOfBounds`] rather than a partial transfer, because
    /// a half-written tensor is worse than a failed one.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] when `src` is longer than the destination
    /// view, and [`crate::CoreError::Backend`] when the transfer fails.
    fn copy_h2d(&self, dst: DeviceView<'_>, src: &[u8]) -> CoreResult<()>;

    /// Reads a device range back to host bytes.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] when `dst` is shorter than `src`, and
    /// [`crate::CoreError::Backend`] when the copy fails.
    fn copy_d2h(&self, src: DeviceView<'_>, dst: &mut [u8]) -> CoreResult<()>;

    /// Writes zeros over a device range.
    ///
    /// A step of its own rather than a side effect of whoever allocated the
    /// buffer, because the buffers that need it are reused every layer: a
    /// histogram accumulated with `atomicAdd` is only a histogram if it starts
    /// at zero, and a cursor read back as an offset is only an offset if it
    /// does. Zeroing at allocation would be right exactly once.
    ///
    /// The default copies a run of zeros from the host, which is correct
    /// everywhere and is what a backend without a fill primitive gets. A
    /// backend whose device has one overrides this - and should, because the
    /// default's host round trip cannot be recorded into a graph.
    ///
    /// # Errors
    ///
    /// Whatever [`Backend::copy_h2d`] reports.
    fn fill_zero(&self, dst: DeviceView<'_>) -> CoreResult<()> {
        /// One run of zeros, reused rather than allocated per call.
        const ZEROS: [u8; 4096] = [0; 4096];
        let mut at = 0u64;
        while at < dst.len() {
            let len = (dst.len() - at).min(ZEROS.len() as u64);
            let width = usize::try_from(len).unwrap_or(ZEROS.len());
            self.copy_h2d(dst.slice(at, len)?, &ZEROS[..width])?;
            at += len;
        }
        Ok(())
    }

    /// Fills several device ranges from the host in one call: `fill` is handed
    /// one writable slice per view, in order, and whatever it writes is what the
    /// ranges hold afterwards.
    ///
    /// For a writer that produces its bytes in place - a positional read off a
    /// disk - a device whose memory the host can address hands out the ranges
    /// themselves, and nothing is staged or copied; the default stages each
    /// range in a host buffer and copies it across once `fill` returns. Either
    /// way the device has finished with the ranges before `fill` runs, and
    /// nothing launched afterwards sees them half written.
    ///
    /// The views must not overlap: the slices are handed out at once, and two
    /// of them over the same bytes would be two mutable borrows of one place.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::InvalidValue`] for overlapping views, whatever
    /// `fill` reports, and whatever the copies report.
    fn write_host(
        &self,
        dsts: &[DeviceView<'_>],
        fill: &mut dyn FnMut(&mut [&mut [u8]]) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let mut staged: Vec<Vec<u8>> = dsts
            .iter()
            .map(|view| vec![0u8; usize::try_from(view.len()).unwrap_or(usize::MAX)])
            .collect();
        let mut slices: Vec<&mut [u8]> = staged.iter_mut().map(Vec::as_mut_slice).collect();
        fill(&mut slices)?;
        for (view, bytes) in dsts.iter().zip(&staged) {
            self.copy_h2d(*view, bytes)?;
        }
        Ok(())
    }

    /// [`Backend::write_host`] into ranges no queued or running work reads,
    /// without draining the device first.
    ///
    /// The caller's promise is the whole of the safety argument: nothing the
    /// device has been given, or will be given before `fill` returns, reads
    /// or writes `dsts`. A backend that cannot write without draining falls
    /// back to [`Backend::write_host`], which is always correct.
    ///
    /// The default is that fallback, and a backend without an override (CUDA
    /// today) takes it: the bytes are staged in host memory and handed to
    /// [`Backend::copy_h2d`], which that backend orders behind the work
    /// already queued. A caller that streams weights in through this method
    /// still answers correctly there, but its read gets no overlap with the
    /// device.
    ///
    /// # Errors
    ///
    /// As [`Backend::write_host`].
    fn write_host_live(
        &self,
        dsts: &[DeviceView<'_>],
        fill: &mut dyn FnMut(&mut [&mut [u8]]) -> CoreResult<()>,
    ) -> CoreResult<()> {
        self.write_host(dsts, fill)
    }

    /// Hands the device whatever has been queued, without waiting for it.
    ///
    /// A batching backend otherwise holds launches until the next
    /// [`Backend::sync`]; this lets the device start on them while the host
    /// does other work. The default does nothing, which is correct for a
    /// backend that runs each launch as it is issued, and is what a backend
    /// without an override (CUDA today) gets: its launches are already on the
    /// device's queue, so a caller that submits ahead of a host-side read
    /// loses nothing in correctness there, only the earlier start.
    ///
    /// Submitting never waits, not even on an earlier submit no wait point has
    /// seen finish; a fault in submitted work surfaces at the next wait point
    /// ([`Backend::sync`] or a copy back to the host) at the latest.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device refuses the submission.
    fn submit(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Device-to-device copy. Requires `dst.len() == src.len()`.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::ShapeMismatch`] with `field: "copy_d2d len"` when the
    /// two views differ in length, and [`crate::CoreError::Backend`] when the
    /// copy fails.
    fn copy_d2d(&self, dst: DeviceView<'_>, src: DeviceView<'_>) -> CoreResult<()>;

    /// Launches a kernel.
    ///
    /// `args` are in kernel declaration order. `smem_bytes > 0` reserves dynamic
    /// shared (threadgroup) memory, which the backends bind at argument index
    /// zero after the explicit arguments.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the launch fails, and
    /// [`crate::CoreError::Unsupported`] for a kernel this build did not register.
    fn run(&self, kernel: KernelRef, args: &LaunchArgs<'_>) -> CoreResult<()>;

    /// Blocks until the device is idle.
    ///
    /// Also the point at which a batching backend flushes whatever it has
    /// accumulated, so a caller that needs results visible to another queue
    /// calls this rather than a backend-specific flush.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device reports a failure while draining
    /// its queue.
    fn sync(&self) -> CoreResult<()>;

    /// Whether this backend can run a whole pass as one command buffer with
    /// host-handled cuts ([`Backend::encode_cut`]) instead of a drain per fetch.
    /// `false` keeps the serial path; only a backend that implements the whole
    /// cut handshake returns `true`.
    fn supports_segments(&self) -> bool {
        false
    }

    /// Whether a profile region is open, so launches are timed one at a time.
    /// The segmented path runs a whole pass as one buffer and cannot profile
    /// per launch, so a caller chooses the serial path while this is `true`.
    fn is_profiling(&self) -> bool {
        false
    }

    /// Encodes a cut into the open command buffer: the GPU signals that it has
    /// reached this point and then waits for the host to release it. Returns
    /// the cut's index, which [`Backend::wait_cut`] and [`Backend::resume_cut`]
    /// take. The launches before the cut and after it stay in ONE buffer,
    /// committed once by [`Backend::commit_segments`].
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments.
    fn encode_cut(&self) -> CoreResult<u32> {
        Err(CoreError::Unsupported {
            what: "a fetch cut on a backend that runs one command buffer per drain",
            backend: "core",
        })
    }

    /// Commits the command buffer carrying the encoded cuts, without waiting:
    /// the GPU runs up to the first cut while the host handles it.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments.
    fn commit_segments(&self) -> CoreResult<()> {
        Err(CoreError::Unsupported {
            what: "a segmented commit on a backend that runs one command buffer per drain",
            backend: "core",
        })
    }

    /// Blocks until the GPU has reached `cut` (signalled it), so the host may
    /// read what the launches before it wrote.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments, or
    /// [`crate::CoreError::Backend`] if the command buffer faults or the wait
    /// times out.
    fn wait_cut(&self, cut: u32) -> CoreResult<()> {
        let _ = cut;
        Err(CoreError::Unsupported {
            what: "a cut wait on a backend that runs one command buffer per drain",
            backend: "core",
        })
    }

    /// Releases the GPU past `cut`, after the host has written what the
    /// launches after it read.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments.
    fn resume_cut(&self, cut: u32) -> CoreResult<()> {
        let _ = cut;
        Err(CoreError::Unsupported {
            what: "a cut resume on a backend that runs one command buffer per drain",
            backend: "core",
        })
    }

    /// Reads a shared buffer's bytes WITHOUT draining: the caller has already
    /// ordered the GPU (a cut wait), so a flush here would deadlock on the
    /// paused buffer. Only valid on a backend whose buffers are host-visible.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments.
    fn read_shared(&self, src: DeviceView<'_>, dst: &mut [u8]) -> CoreResult<()> {
        let _ = (src, dst);
        Err(CoreError::Unsupported {
            what: "a non-draining shared read on a backend without segments",
            backend: "core",
        })
    }

    /// Fills shared buffers in place WITHOUT draining, as [`Backend::write_host`]
    /// does but for a host already ordered against the GPU by a cut.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] on a backend without segments.
    fn write_shared(
        &self,
        dsts: &[DeviceView<'_>],
        fill: &mut dyn FnMut(&mut [&mut [u8]]) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let _ = (dsts, fill);
        Err(CoreError::Unsupported {
            what: "a non-draining shared write on a backend without segments",
            backend: "core",
        })
    }

    /// Opens a branch: launches from here to [`Backend::resume`] wait for
    /// everything issued before this call, and may run beside whatever is
    /// issued after the resume, until [`Backend::join`].
    ///
    /// For work that does not depend on the launches it overlaps and writes
    /// nothing they read - a small latency-bound projection beside a
    /// bandwidth-bound one. A backend with one queue runs the branch in order,
    /// which is what the default does.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when a branch is already open or the
    /// device refuses the ordering.
    fn fork(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Ends the open branch's launches; what follows runs beside it.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when no branch is open or the device
    /// refuses the ordering.
    fn resume(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Makes what follows wait for the branch that last resumed.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when a branch is still open or the device
    /// refuses the ordering.
    fn join(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Raises or restores the scheduling priority of launches inside an open
    /// [`Backend::fork`] branch when the backend supports per-node graph
    /// priorities.
    fn set_branch_priority_high(&self, _high: bool) {}

    /// Maximum persisting L2 cache window size in bytes on this device, or `0`
    /// when persisting L2 windows are unavailable.
    fn l2_persist_limit_bytes(&self) -> u64 {
        0
    }

    /// Configures a stream-level persisting L2 cache access policy window over
    /// `view` so intermediate activations written by one kernel stay resident
    /// in L2 for an immediately following consumer kernel.
    ///
    /// No-op on backends without hardware L2 persistence support.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] or [`crate::CoreError::Backend`] if
    /// `view` is invalid.
    fn set_l2_persist_window(&self, _view: DeviceView<'_>) -> CoreResult<()> {
        Ok(())
    }

    /// Resets any active stream-level persisting L2 cache access policy window.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] if the driver rejects the reset.
    fn reset_l2_persist_window(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Synchronizes the work stream and releases the context-wide persisting L2
    /// cache reservation back to `0` so subsequent decode passes have 100% of
    /// L2 available.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] if the driver rejects the reset.
    fn release_l2_persist_cache(&self) -> CoreResult<()> {
        Ok(())
    }

    /// Graph capture support, absent by default.
    ///
    /// Capabilities are accessors rather than error variants, so a backend that
    /// cannot do something is `None` and a caller cannot forget to check: there
    /// is nothing to forget to check.
    fn as_graph(&self) -> Option<&dyn GraphBackend> {
        None
    }

    /// BLAS support, absent by default.
    fn as_blas(&self) -> Option<&dyn BlasBackend> {
        None
    }

    /// A host multiplier over this device's buffers, absent by default.
    fn as_host_gemm(&self) -> Option<&dyn HostGemm> {
        None
    }

    /// Cooperative launch support, absent by default.
    fn as_coop(&self) -> Option<&dyn CoopLaunch> {
        None
    }

    /// Device-pointer packing, absent by default.
    fn as_pointers(&self) -> Option<&dyn PointerPack> {
        None
    }

    /// Per-launch GPU timing, absent by default.
    ///
    /// A backend that returns `Some` submits every launch on its own while a
    /// [`crate::ProfileRegion`] is open, and batches as usual otherwise.
    fn as_profiler(&self) -> Option<&dyn crate::profile::Profiler> {
        None
    }
}

/// Device memory at one moment, in bytes.
///
/// `free` is what the driver would still grant, which on a device that shares
/// memory with its host counts everything else the machine holds too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    /// Bytes the driver would still grant.
    pub free: u64,
    /// Bytes the device has.
    pub total: u64,
}

/// Bytes one device pointer occupies in a packed array.
///
/// Every device this workspace targets addresses memory with sixty-four bits,
/// and the kernels that read a packed array index it as an array of pointers,
/// so the stride is the pointer width rather than a layout choice a caller
/// could make differently.
pub const DEVICE_POINTER_BYTES: u64 = 8;

/// A device that can write the addresses of its own allocations into its own
/// memory.
///
/// A capability rather than part of [`Backend`] for the reason the other three
/// are: a device that cannot hand out addresses answers `None` and a caller
/// cannot forget to check.
///
/// # Why this is a backend's job and not a caller's
///
/// A [`DeviceView`] is three numbers - a handle, an offset and a length - and
/// none of them is an address. That is deliberate: it is what makes a view
/// impossible to forge and what lets a plan be built on a machine with no
/// device. Some kernels, though, take an *array of pointers* - one page table
/// per row of a batch, one recurrent state per row - and something has to turn
/// views into the addresses that array holds. Doing it here keeps the
/// translation in the one place that already owns it, so no caller ever holds a
/// raw device address.
pub trait PointerPack: Send + Sync + fmt::Debug {
    /// Writes the address of each range in `srcs` into `dst`, in order, one
    /// [`DEVICE_POINTER_BYTES`]-wide slot each.
    ///
    /// `dst` must be at least `srcs.len() * DEVICE_POINTER_BYTES` long. A
    /// shorter destination is an error rather than a partial write: an array of
    /// pointers with a hole in it is a kernel dereferencing whatever was at that
    /// address before.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] when `dst` is shorter than the slots
    /// `srcs` needs, and [`crate::CoreError::Backend`] when a range names no
    /// live allocation or the write fails.
    fn pack_pointers(&self, dst: DeviceView<'_>, srcs: &[DeviceView<'_>]) -> CoreResult<()>;
}
/// Identifies one captured device-graph replay slot.
///
/// `Copy + Eq + Hash` so a scheduler can key a cache of prepared graphs by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphKey(u64);

impl GraphKey {
    /// Builds a key from a slot number.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// The slot number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Guard returned while a graph is being captured.
///
/// Dropping it without committing aborts the capture, so an early `?` inside a
/// captured region can never leave the device in capture mode. That is the whole
/// reason capture is expressed as a guard rather than a begin/end pair.
#[derive(Debug)]
pub struct GraphCapture<'a> {
    backend: &'a dyn GraphBackend,
    key: GraphKey,
    committed: bool,
}

impl GraphCapture<'_> {
    /// The slot being filled.
    #[must_use]
    pub const fn key(&self) -> GraphKey {
        self.key
    }

    /// Finishes capture and registers the graph for replay.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the capture cannot be instantiated or
    /// uploaded. The guard stays live on failure, so the device still leaves
    /// capture mode on drop.
    pub fn finish(mut self) -> CoreResult<()> {
        self.committed = true;
        self.backend.finish_capture(self.key)
    }
}

impl Drop for GraphCapture<'_> {
    /// Aborts an uncommitted capture.
    ///
    /// A `Drop` cannot report failure, so an abort error is logged rather than
    /// returned; leaving the device mid-capture would corrupt every later launch.
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Err(err) = self.backend.abort_capture(self.key) {
            tracing::error!(
                key = self.key.get(),
                error = %err,
                "graph capture abort failed",
            );
        }
    }
}

/// Device-graph capture and replay.
///
/// This is a capability, not part of [`Backend`]: a device that records command
/// streams incrementally does not implement it, and `as_graph()` returning `None`
/// says so without an error variant every caller must remember to check.
pub trait GraphBackend: Send + Sync + fmt::Debug {
    /// Begins capturing into `key`. The returned guard commits or aborts.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device cannot enter capture mode.
    fn capture(&self, key: GraphKey) -> CoreResult<GraphCapture<'_>>;

    /// Finishes a capture started by [`GraphBackend::capture`] and registers it
    /// for replay.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the capture cannot be instantiated or
    /// uploaded.
    fn finish_capture(&self, key: GraphKey) -> CoreResult<()>;

    /// Discards a capture in progress, returning the device to normal execution.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device cannot leave capture mode.
    /// The [`GraphCapture`] guard logs such a failure rather than swallowing it,
    /// because a device left mid-capture breaks every later launch.
    fn abort_capture(&self, key: GraphKey) -> CoreResult<()>;

    /// Replays a captured graph. `Ok(false)` means no graph is registered.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the graph failed to run.
    fn replay(&self, key: GraphKey) -> CoreResult<bool>;

    /// Drops every captured graph, for example after a device reset.
    fn invalidate_all(&self);
}

impl<'a> GraphCapture<'a> {
    /// Wraps a capture the device has already entered.
    ///
    /// Only a [`GraphBackend`] implementation calls this, immediately after the
    /// device has actually entered capture mode.
    #[must_use]
    pub fn started(backend: &'a dyn GraphBackend, key: GraphKey) -> Self {
        Self {
            backend,
            key,
            committed: false,
        }
    }
}

/// Element types a BLAS call can be asked to multiply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GemmDType {
    /// Both operands and the accumulator are single precision.
    F32,
    /// Single precision that is never rounded on its way into the multiplier,
    /// whatever reduced-precision mode the backend was opened with.
    ///
    /// For the projections whose answer a rounding can flip - a router choosing
    /// experts from logits a hair apart is the one this exists for.
    F32Strict,
    /// Half-precision operands accumulated in single precision.
    F16,
    /// Half-precision operands accumulated in single precision and written
    /// back as halves, for a destination whose every reader takes halves.
    F16ToF16,
    /// Brain-float operands accumulated in single precision.
    BF16,
}

/// How a multiply reads one of its operands.
///
/// A named pair rather than a `bool`, because at a call site `true` says
/// nothing about which of the two it means, and the two produce different
/// numbers from the same three buffers.
///
/// Not `#[non_exhaustive]`: a caller outside this crate builds one for every
/// multiply it describes, and there is no third way to read a matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GemmOp {
    /// Read as stored.
    #[default]
    AsStored,
    /// Read transposed.
    Transposed,
}

/// Whether a multiply's columns may be reduced differently at different
/// column counts.
///
/// A projection's columns are a pass's rows, and a vendor library chooses its
/// algorithm - its tile, and whether it splits the contraction - from the whole
/// problem shape, column count included. The same column then sums in a
/// different order when it is multiplied beside more or fewer others, which is
/// harmless for a decode step and wrong for a prompt: the prompt's answer would
/// depend on where its chunks happened to be cut.
///
/// Not `#[non_exhaustive]`: a caller builds one for every multiply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GemmReduction {
    /// Whatever the device finds fastest for this exact shape.
    #[default]
    Fastest,
    /// One reduction per column, the same at every column count: one algorithm
    /// per shape with the column count left out, and no split of the
    /// contraction. A device that cannot promise it refuses the multiply.
    ColumnInvariant,
}

/// One matrix multiply, as a single argument block.
///
/// Row strides travel with their matrix, so transposing `lda` and `ldb` at a
/// call site does not compile: the fields are named, and the operand views carry
/// their own lengths.
#[derive(Debug, Clone, Copy)]
///
/// Not `#[non_exhaustive]`, and the reason is the same everywhere it is missing
/// in this workspace: that attribute exists so a library can add a field without
/// breaking callers it cannot recompile. Every caller here is in this repository
/// and recompiles with it, and this is a type other crates have to BUILD - so all
/// the attribute would buy is that they cannot. A new field should break every
/// site that now has to supply it.
pub struct GemmDesc<'a> {
    /// How the left operand is read.
    ///
    /// A projection whose weight is stored one output row at a time is read
    /// transposed, and the transposition is not a stride the caller could have
    /// folded into `lda`: it changes which of the two dimensions the leading
    /// dimension counts.
    pub op_a: GemmOp,
    /// How the right operand is read.
    pub op_b: GemmOp,
    /// Rows of the product.
    pub m: u32,
    /// Columns of the product.
    pub n: u32,
    /// Shared inner dimension.
    pub k: u32,
    /// Leading dimension of `a`.
    pub lda: u32,
    /// Leading dimension of `b`.
    pub ldb: u32,
    /// Leading dimension of `c`.
    pub ldc: u32,
    /// Left operand.
    pub a: DeviceView<'a>,
    /// Right operand.
    pub b: DeviceView<'a>,
    /// Accumulator, read-modify-written when `beta` is nonzero.
    pub c: DeviceView<'a>,
    /// Scale applied to the product.
    pub alpha: f32,
    /// Scale applied to the existing accumulator.
    pub beta: f32,
    /// Element type of the operands.
    pub dtype: GemmDType,
    /// Whether a column's sums may depend on how many columns the call has.
    pub reduction: GemmReduction,
}

/// Block-scaled MXFP8 (`E4M3 x E4M3`, 32-element `UE8M0` `128x4` swizzled scales)
/// row-major matrix multiply: `Y[M, N] = X[M, K] @ W[N, K]^T + beta * Y[M, N]`.
#[derive(Debug, Clone, Copy)]
pub struct Mxfp8GemmDesc<'a> {
    /// Output rows (`M`).
    pub m: u32,
    /// Output columns (`N`).
    pub n: u32,
    /// Shared inner dimension (`K`, multiple of 128).
    pub k: u32,
    /// Row-major `W[N, K]` (`E4M3`).
    pub w_fp8: DeviceView<'a>,
    /// `128x4` swizzled `UE8M0` scale factors for `W`.
    pub w_scale_lt: DeviceView<'a>,
    /// Row-major `X[M, K]` (`E4M3`).
    pub x_fp8: DeviceView<'a>,
    /// `128x4` swizzled `UE8M0` scale factors for `X`.
    pub x_scale_lt: DeviceView<'a>,
    /// Row-major output `Y[M, N]` (`F32` when `out_f32` is true, else `BF16`).
    pub y: DeviceView<'a>,
    /// Output row stride in elements (`>= N`).
    pub ldy: u32,
    /// Existing accumulator weight (`0.0` or `1.0`).
    pub beta: f32,
    /// Output element type: `true` for `F32`, `false` for `BF16`.
    pub out_f32: bool,
}

/// A BLAS-capable device.
pub trait BlasBackend: Send + Sync + fmt::Debug {
    /// Multiplies and accumulates.
    ///
    /// One description struct rather than twelve positional arguments: a
    /// transposed stride has to be a deliberate field assignment, not a
    /// plausible-looking integer in the wrong slot.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] for a dtype pair this device has no path for,
    /// [`crate::CoreError::Backend`] when the call fails, and
    /// [`crate::CoreError::OutOfBounds`] when a view is shorter than the descriptor
    /// claims.
    fn gemm(&self, desc: &GemmDesc<'_>) -> CoreResult<()>;

    /// Block-scaled MXFP8 (`VEC32_UE8M0`) matrix multiply via cuBLASLt.
    ///
    /// Returns `Ok(true)` if executed, `Ok(false)` if unsupported on this device/shape
    /// so callers can cleanly fall back to BF16 [`BlasBackend::gemm`].
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the library fails after accepting the shape.
    fn gemm_mxfp8(&self, _desc: &Mxfp8GemmDesc<'_>) -> CoreResult<bool> {
        Ok(false)
    }

    /// Device scratch at least `bytes` long, for an operand this tier cannot
    /// read in the form the caller holds it.
    ///
    /// A vendor matrix library has no quantized operand type, so a caller with
    /// a block-quantized weight has to widen it into somewhere first. That
    /// somewhere cannot be an ordinary allocation taken per call - a hundred
    /// megabytes of `cudaMalloc` and `cudaFree` measured 4.9 ms on this
    /// device's driver, which at one projection per tensor is most of a
    /// prefill chunk - and it cannot be the cooperative slab, whose head is a
    /// live lock chain for a cooperative grid. So it is the tier's own, grown
    /// on demand and released with the device.
    ///
    /// The default is `None`, which is not a failure: it says this device has
    /// no staging tier, and a caller that needs one keeps whatever path it
    /// would have taken anyway. Every caller must handle `None`, because a
    /// device that ran out of memory answers the same way a device that never
    /// had the tier does.
    ///
    /// The returned view is valid until the next call, which is why it is
    /// borrowed from `&self` and not handed out as a buffer: two callers
    /// staging at once would each see the other's operand.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device refuses the allocation.
    fn staging(&self, _bytes: u64) -> CoreResult<Option<DeviceView<'_>>> {
        Ok(None)
    }
}

/// One host-side share of a row-quantized projection:
/// `out[r, c] = sum_i input[r, i] * weight[c, i] * row_scale[c] + bias[c]`
/// for the columns `col_start..col_end` only, or, with a `gate`,
/// `out[r, c] += gate[c] * (that)`.
///
/// The columns outside the range are not read or written, which is the whole
/// point: the device computes them at the same time, from the same operands,
/// into the same accumulator.
#[derive(Debug, Clone, Copy)]
pub struct HostGemmDesc<'a> {
    /// Rows of the product.
    pub m: u32,
    /// Columns of the whole product: the weight's rows and `out`'s row stride.
    pub n: u32,
    /// Shared inner dimension.
    pub k: u32,
    /// First column this call computes.
    pub col_start: u32,
    /// One past the last column this call computes.
    pub col_end: u32,
    /// Left operand, `f32 [m, k]`.
    pub input: DeviceView<'a>,
    /// Signed byte codes, `i8 [n, k]`.
    pub weight: DeviceView<'a>,
    /// One scale per weight row, `f32 [n]`.
    pub row_scale: DeviceView<'a>,
    /// One bias per column, `f32 [n]`, when the projection carries one.
    pub bias: Option<DeviceView<'a>>,
    /// One gate per column, `f32 [n]`: with it the product is added into
    /// `out` scaled by the gate, without it `out` is overwritten.
    pub gate: Option<DeviceView<'a>>,
    /// The product, `f32 [m, n]`.
    pub out: DeviceView<'a>,
}

/// A device whose buffers the host can multiply into while the device works.
///
/// On a machine where the device and the processor share memory, the
/// processor's matrix library is a second, slower multiplier standing idle
/// through every large projection. A caller splits a projection's columns
/// between the two: it launches the device's share, submits it, and runs the
/// rest here on the calling thread.
pub trait HostGemm: Send + Sync + fmt::Debug {
    /// Computes one column range of a per-row INT8 projection on the host,
    /// reading and writing the device's buffers in place.
    ///
    /// The caller has waited ([`Backend::sync`]) past every device write of
    /// `input` and of the range's columns of `out`; work submitted after that
    /// wait may run concurrently as long as it touches neither. The result
    /// for a column depends on the shape and the range, never on what the
    /// device is doing meanwhile.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::OutOfBounds`] when a view is shorter than the
    /// shape claims or the range does not lie inside `n`, and
    /// [`crate::CoreError::Backend`] for a view that is not a live allocation.
    fn gemm_i8_rows(&self, desc: &HostGemmDesc<'_>) -> CoreResult<()>;
}

/// A device that can run cooperative kernels, where every block must be
/// resident at once because they synchronize against each other.
pub trait CoopLaunch: Send + Sync + fmt::Debug {
    /// Largest grid for `kernel` at this block size and shared-memory budget
    /// that still fits the device.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device cannot answer for this kernel.
    fn max_co_resident_blocks(
        &self,
        kernel: KernelRef,
        block: Extent3,
        smem: u32,
    ) -> CoreResult<u32>;

    /// Reserves the per-stream scratch a cooperative kernel needs, growing it if
    /// what is already reserved is too small.
    ///
    /// Separate from an ordinary allocation because of when it has to happen: the
    /// kernels that need it synchronize across their whole grid, so every block
    /// addresses one shared slab, and the slab has to exist and keep its address
    /// for the life of a captured graph. A caller that allocated per launch would
    /// hand a captured graph an address that is free by the time it replays.
    ///
    /// Reserving less than is already held is a no-op rather than a shrink, for the
    /// same reason.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Backend`] when the device cannot reserve that much, and
    /// [`crate::CoreError::Unsupported`] when a reservation is attempted while a
    /// graph capture is open - the growth would move an address the capture has
    /// already baked in.
    fn reserve_scratch(&self, bytes: u64) -> CoreResult<()>;

    /// The scratch reserved by [`CoopLaunch::reserve_scratch`], or `None` when
    /// nothing has been reserved yet.
    fn scratch(&self) -> Option<DeviceView<'_>>;

    /// Launches with the whole grid resident.
    ///
    /// # Errors
    ///
    /// [`crate::CoreError::Unsupported`] when the device cannot launch cooperatively,
    /// [`crate::CoreError::Backend`] when the launch itself fails.
    fn run_cooperative(&self, kernel: KernelRef, args: &LaunchArgs<'_>) -> CoreResult<()>;
}

#[cfg(test)]
mod tests {
    //! The provided methods a backend inherits when it does not override them.

    use std::sync::{Arc, Mutex, PoisonError};

    use super::{Backend, KernelRef, LaunchArgs};
    use crate::buffer::{DeviceView, RawBuffer, alloc};
    use crate::error::{CoreError, CoreResult};

    /// A device that overrides only what the trait requires, and records every
    /// host-to-device copy, so a provided method's route is visible.
    #[derive(Debug, Default)]
    struct PlainBackend {
        /// One allocation is enough: every test here writes into one buffer.
        bytes: Mutex<Vec<u8>>,
        /// `(offset, len)` of each `copy_h2d`, in call order.
        h2d: Mutex<Vec<(u64, u64)>>,
        launches: Mutex<u32>,
    }

    impl PlainBackend {
        fn bytes(&self) -> Vec<u8> {
            self.bytes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        fn h2d(&self) -> Vec<(u64, u64)> {
            self.h2d
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    impl Backend for PlainBackend {
        fn backend_name(&self) -> &'static str {
            "plain"
        }

        fn alloc_raw(&self, bytes: u64) -> CoreResult<RawBuffer> {
            let width = usize::try_from(bytes).expect("a test allocation fits the host");
            *self.bytes.lock().unwrap_or_else(PoisonError::into_inner) = vec![0; width];
            Ok(RawBuffer::new(std::num::NonZeroU64::MIN, bytes))
        }

        fn free_raw(&self, _raw: RawBuffer) -> CoreResult<()> {
            Ok(())
        }

        fn copy_h2d(&self, dst: DeviceView<'_>, src: &[u8]) -> CoreResult<()> {
            let start = usize::try_from(dst.offset()).expect("a test offset fits the host");
            self.bytes.lock().unwrap_or_else(PoisonError::into_inner)[start..start + src.len()]
                .copy_from_slice(src);
            self.h2d
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((dst.offset(), dst.len()));
            Ok(())
        }

        fn copy_d2h(&self, _src: DeviceView<'_>, _dst: &mut [u8]) -> CoreResult<()> {
            Err(CoreError::Unsupported {
                what: "copy_d2h",
                backend: "plain",
            })
        }

        fn copy_d2d(&self, _dst: DeviceView<'_>, _src: DeviceView<'_>) -> CoreResult<()> {
            Err(CoreError::Unsupported {
                what: "copy_d2d",
                backend: "plain",
            })
        }

        fn run(&self, _kernel: KernelRef, _args: &LaunchArgs<'_>) -> CoreResult<()> {
            *self.launches.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            Ok(())
        }

        fn sync(&self) -> CoreResult<()> {
            Ok(())
        }
    }

    #[test]
    fn write_host_live_without_an_override_is_the_staged_write() {
        let plain = Arc::new(PlainBackend::default());
        let device: Arc<dyn Backend> = plain.clone();
        let buffer = alloc(&device, 16).expect("alloc");
        let head = buffer.slice(0, 4).expect("head");
        let tail = buffer.slice(8, 8).expect("tail");
        device
            .write_host_live(&[head, tail], &mut |slices| {
                assert_eq!(slices.len(), 2, "one slice per view");
                assert_eq!((slices[0].len(), slices[1].len()), (4, 8));
                slices[0].fill(0xAB);
                slices[1].fill(0xCD);
                Ok(())
            })
            .expect("write_host_live");
        // The route the default takes: one staged copy per view, in view
        // order, and nothing written outside the views.
        assert_eq!(plain.h2d(), vec![(0, 4), (8, 8)]);
        let mut expected = vec![0xAB; 4];
        expected.extend([0; 4]);
        expected.extend([0xCD; 8]);
        assert_eq!(plain.bytes(), expected);
    }

    #[test]
    fn write_host_live_without_an_override_copies_nothing_when_fill_fails() {
        let plain = Arc::new(PlainBackend::default());
        let device: Arc<dyn Backend> = plain.clone();
        let buffer = alloc(&device, 8).expect("alloc");
        let err = device
            .write_host_live(&[buffer.view()], &mut |_| {
                Err(CoreError::Unsupported {
                    what: "fill",
                    backend: "plain",
                })
            })
            .expect_err("the fill's error reaches the caller");
        assert!(
            matches!(err, CoreError::Unsupported { what: "fill", .. }),
            "{err:?}"
        );
        assert!(
            plain.h2d().is_empty(),
            "a failed fill must not reach the device"
        );
    }

    #[test]
    fn submit_without_an_override_does_nothing() {
        let plain = Arc::new(PlainBackend::default());
        let device: Arc<dyn Backend> = plain.clone();
        device.submit().expect("submit");
        assert_eq!(plain.h2d(), Vec::new());
        assert_eq!(
            *plain
                .launches
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            0
        );
    }
}
