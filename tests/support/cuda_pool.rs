//! Process-scoped CUDA default memory-pool queries for VRAM allocation tests.
//!
//! `cuMemGetInfo` reports device-wide free memory across every process sharing
//! the GPU, so concurrent workloads on a runner can shift a `before - after`
//! delta by one or more 32 MiB chunks in either direction. Querying this
//! process's default memory pool measures the physical backing bytes reserved
//! for our own `cuMemAllocAsync` allocations without external noise.

use cudarc::driver::{result, sys, CudaContext};
use std::ffi::c_void;

/// Synchronize the context, trim unused cached chunks from this process's
/// default CUDA memory pool, and return the currently reserved physical bytes.
pub fn trim_and_reserved_bytes(ctx: &CudaContext) -> usize {
    ctx.synchronize().expect("synchronize CUDA context");
    let pool = default_pool(ctx);
    // SAFETY: `pool` is the valid default memory pool for `ctx`'s device.
    unsafe {
        result::mem_pool::trim_to(pool, 0).expect("trim default CUDA memory pool");
    }
    reserved_bytes(ctx)
}

/// Physical backing bytes currently reserved from the GPU driver by this
/// process's default CUDA memory pool (`CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`).
pub fn reserved_bytes(ctx: &CudaContext) -> usize {
    let pool = default_pool(ctx);
    let mut bytes: u64 = 0;
    // SAFETY: `pool` is valid and `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`
    // writes a `cuuint64_t` (`u64`) into the target pointer.
    unsafe {
        result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            (&raw mut bytes).cast::<c_void>(),
        )
        .expect("query CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT");
    }
    usize::try_from(bytes).expect("pool reserved bytes fit in usize")
}

fn default_pool(ctx: &CudaContext) -> sys::CUmemoryPool {
    ctx.bind_to_thread().expect("bind CUDA context");
    // SAFETY: `ctx.cu_device()` returns the valid `CUdevice` bound to `ctx`.
    unsafe {
        result::device::get_default_mem_pool(ctx.cu_device()).expect("get default CUDA memory pool")
    }
}
