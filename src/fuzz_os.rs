//! Architecture B: Dedicated Bare-Metal Static-Snapshot Fuzzing OS.
//!
//! When `bootloader` passes a `BLOGSNAP` (`.bhs`) static snapshot via
//! `boot_info.ramdisk_addr`, `kernel_main` enters this module instead of the
//! legacy single-core demos:
//!
//! 1. Parses the sparse `.bhs` static snapshot directly from the ramdisk.
//! 2. Loads immutable guest physical RAM once into shared physical frames.
//! 3. Discovers all bare-metal AMD logical CPUs from ACPI `MADT`.
//! 4. Allocates one independent `FuzzWorker` per physical core (private NPT
//!    mapped read-only to shared golden frames, private `SnapshotEngine` and
//!    `ScratchFramePool`, private `VMCB`/`HSAVE`/`MSRPM`/`IOPM`, private PRNG).
//! 5. Boots every Application Processor directly into 64-bit host mode via
//!    `ap_trampoline.rs` + `INIT-SIPI-SIPI`.
//! 6. Runs lock-free parallel `VMRUN` fuzz loops across every core with live
//!    telemetry and crash artifact reporting over serial + framebuffer.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use bootloader_api::BootInfo;
use hypervisor::svm::{
    SvmCapabilities,
    ap_trampoline::{install_ap_trampoline, set_ap_trampoline_stack},
    check_svm_support, enable_svm,
    fuzzer::{FuzzCaseOutcome, FuzzWorker, GoldenRamSegment},
    lapic::host_is_x2apic,
    paging::{PTE_HUGE, PTE_PRESENT, PTE_WRITABLE, RawPageTable},
    passthrough::HostDescriptorTables,
    static_snapshot::{STATIC_SNAPSHOT_MAGIC, StaticSnapshotView},
    vmcb::{LAPIC_ICR_HIGH_OFFSET, LAPIC_ICR_LOW_OFFSET, MSR_VM_HSAVE_PA, MSR_X2APIC_ICR},
};
use hypervisor::utils::{PAGE_SIZE, PhysMemory, ScratchFramePool};
use x86_64::{
    PhysAddr, VirtAddr,
    registers::{
        control::{Cr0, Cr0Flags, Cr3, Cr4, Cr4Flags},
        model_specific::Msr,
    },
};

use crate::acpi::discover_cpu_topology;
use crate::memory::BootInfoFrameAllocator;
use crate::svm::KernelPhysMemory;
use crate::{println, serial_println};

/// Maximum physical AMD cores participating in parallel lock-free fuzzing.
pub const MAX_FUZZ_WORKERS: usize = 16;
/// Per-worker private CoW scratch pool capacity (512 x 4 KiB = 2 MiB per core).
pub const WORKER_POOL_CAP: usize = 512;
pub const WORKER_MAX_DIRTY: usize = 512;
/// Private host stack size per AP worker (64 KiB = 16 x 4 KiB pages).
const AP_STACK_PAGES: usize = 16;

macro_rules! fuzz_println {
    () => {
        println!();
        serial_println!();
    };
    ($($arg:tt)*) => {
        println!($($arg)*);
        serial_println!($($arg)*);
    };
}

/// Zero-lock `PhysMemory` view used by each fuzz worker on the hot path.
///
/// Because `FuzzWorker::init_in_place` pre-maps all golden RAM at 4 KiB
/// granularity and pre-allocates each worker's private `ScratchFramePool`,
/// fuzz iterations never allocate frames or touch shared memory structures.
struct OffsetOnlyPhysMemory {
    phys_mem_offset: VirtAddr,
}

impl PhysMemory for OffsetOnlyPhysMemory {
    fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr> {
        None
    }

    fn phys_to_virt(&self, phys: PhysAddr) -> VirtAddr {
        self.phys_mem_offset + phys.as_u64()
    }
}

/// Cache-line padded per-worker live telemetry published with relaxed atomics
/// (zero false sharing across physical cores).
#[repr(C, align(64))]
struct WorkerTelemetry {
    executions: AtomicU64,
    normal: AtomicU64,
    crashes: AtomicU64,
    io_bailouts: AtomicU64,
    mmio_bailouts: AtomicU64,
    timeouts: AtomicU64,
    cow_faults: AtomicU64,
    crash_reported: AtomicBool,
}

impl WorkerTelemetry {
    const fn new() -> Self {
        Self {
            executions: AtomicU64::new(0),
            normal: AtomicU64::new(0),
            crashes: AtomicU64::new(0),
            io_bailouts: AtomicU64::new(0),
            mmio_bailouts: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            cow_faults: AtomicU64::new(0),
            crash_reported: AtomicBool::new(false),
        }
    }
}

struct FuzzSharedControl {
    phys_mem_offset: AtomicU64,
    workers_expected: AtomicUsize,
    workers_online: AtomicUsize,
    go_signal: AtomicBool,
    stop_signal: AtomicBool,
    apic_to_worker: [AtomicUsize; 256],
    worker_ptrs: [AtomicU64; MAX_FUZZ_WORKERS],
    telemetry: [WorkerTelemetry; MAX_FUZZ_WORKERS],
}

impl FuzzSharedControl {
    const fn new() -> Self {
        const EMPTY_USIZE: AtomicUsize = AtomicUsize::new(usize::MAX);
        const EMPTY_U64: AtomicU64 = AtomicU64::new(0);
        const EMPTY_TEL: WorkerTelemetry = WorkerTelemetry::new();
        Self {
            phys_mem_offset: AtomicU64::new(0),
            workers_expected: AtomicUsize::new(1),
            workers_online: AtomicUsize::new(0),
            go_signal: AtomicBool::new(false),
            stop_signal: AtomicBool::new(false),
            apic_to_worker: [EMPTY_USIZE; 256],
            worker_ptrs: [EMPTY_U64; MAX_FUZZ_WORKERS],
            telemetry: [EMPTY_TEL; MAX_FUZZ_WORKERS],
        }
    }
}

static FUZZ_SHARED: FuzzSharedControl = FuzzSharedControl::new();

/// Check whether the bootloader ramdisk contains a valid `BLOGSNAP` (`.bhs`)
/// static snapshot for Architecture B bare-metal fuzzing.
pub fn has_static_snapshot(boot_info: &BootInfo) -> bool {
    let Some(addr) = boot_info.ramdisk_addr.into_option() else {
        return false;
    };
    if boot_info.ramdisk_len < 8 {
        return false;
    }
    let slice = unsafe { core::slice::from_raw_parts(addr as *const u8, 8) };
    slice == STATIC_SNAPSHOT_MAGIC
}

fn enable_fpu_sse() {
    unsafe {
        Cr0::update(|f| {
            f.remove(Cr0Flags::EMULATE_COPROCESSOR | Cr0Flags::TASK_SWITCHED);
            f.insert(Cr0Flags::MONITOR_COPROCESSOR);
        });
        Cr4::update(|f| {
            f.insert(Cr4Flags::OSFXSR | Cr4Flags::OSXMMEXCPT_ENABLE);
        });
    }
}

fn busy_wait_cycles(cycles: u64) {
    let start = unsafe { core::arch::x86_64::_rdtsc() };
    while unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start) < cycles {
        core::hint::spin_loop();
    }
}

unsafe fn lapic_send_icr(phys_mem_offset: VirtAddr, lapic_base: u64, dest_apic_id: u32, icr_lo: u32) {
    if host_is_x2apic() {
        let val = ((dest_apic_id as u64) << 32) | (icr_lo as u64);
        unsafe { Msr::new(MSR_X2APIC_ICR).write(val) };
    } else {
        let base_va = phys_mem_offset.as_u64() + lapic_base;
        let hi_ptr = (base_va + LAPIC_ICR_HIGH_OFFSET) as *mut u32;
        let lo_ptr = (base_va + LAPIC_ICR_LOW_OFFSET) as *mut u32;
        unsafe {
            for _ in 0..100_000 {
                if (core::ptr::read_volatile(lo_ptr) & (1 << 12)) == 0 {
                    break;
                }
                core::hint::spin_loop();
            }
            core::ptr::write_volatile(hi_ptr, (dest_apic_id & 0xFF) << 24);
            core::ptr::write_volatile(lo_ptr, icr_lo);
            for _ in 0..100_000 {
                if (core::ptr::read_volatile(lo_ptr) & (1 << 12)) == 0 {
                    break;
                }
                core::hint::spin_loop();
            }
        }
    }
}

/// Build a `<4 GiB` page table root (`ap_boot_cr3`) that combines:
/// - PML4[0]: 1:1 identity mapping of `[0 .. 1 GiB)` via 2 MiB huge pages (so
///   the `<1 MiB` AP trampoline runs cleanly right after enabling paging).
/// - PML4[1..512]: exact copy of the BSP's active kernel page tables (mapping
///   high-half kernel code, stacks, and `phys_mem_offset`).
fn build_ap_boot_cr3(
    frame_allocator: &mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
) -> Option<PhysAddr> {
    let pml4_pa = frame_allocator.allocate_frame_below(0x1_0000_0000)?.start_address();
    let pdpt_pa = frame_allocator.allocate_frame_below(0x1_0000_0000)?.start_address();
    let pd_pa = frame_allocator.allocate_frame_below(0x1_0000_0000)?.start_address();

    let (bsp_cr3_frame, _) = Cr3::read();
    let bsp_pml4_va = (phys_mem_offset + bsp_cr3_frame.start_address().as_u64()).as_ptr::<u8>();
    let ap_pml4_va = (phys_mem_offset + pml4_pa.as_u64()).as_mut_ptr::<u8>();
    let pdpt_va = (phys_mem_offset + pdpt_pa.as_u64()).as_mut_ptr::<RawPageTable>();
    let pd_va = (phys_mem_offset + pd_pa.as_u64()).as_mut_ptr::<RawPageTable>();

    unsafe {
        core::ptr::copy_nonoverlapping(bsp_pml4_va, ap_pml4_va, PAGE_SIZE);
        core::ptr::write_bytes(pdpt_va as *mut u8, 0, PAGE_SIZE);
        core::ptr::write_bytes(pd_va as *mut u8, 0, PAGE_SIZE);

        // Identity-map [0 .. 1 GiB) with 512 x 2 MiB huge pages.
        for i in 0..512usize {
            let phys = (i as u64) * (2 * 1024 * 1024);
            (*pd_va).entries[i] = phys | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
        }
        (*pdpt_va).entries[0] = pd_pa.as_u64() | PTE_PRESENT | PTE_WRITABLE;
        let ap_pml4 = &mut *(ap_pml4_va as *mut RawPageTable);
        ap_pml4.entries[0] = pdpt_pa.as_u64() | PTE_PRESENT | PTE_WRITABLE;
    }

    Some(pml4_pa)
}

/// 64-bit host entry point jumped to by `ap_trampoline.rs` on every bare-metal
/// Application Processor.
pub extern "sysv64" fn ap_fuzz_worker_entry(_shared_ctx: *mut u8, apic_id: u32) -> ! {
    enable_fpu_sse();
    unsafe { enable_svm() };

    let apic_byte = (apic_id & 0xFF) as usize;
    let worker_id = FUZZ_SHARED.apic_to_worker[apic_byte].load(Ordering::Acquire);
    if worker_id >= MAX_FUZZ_WORKERS {
        loop {
            x86_64::instructions::hlt();
        }
    }

    let worker_ptr = FUZZ_SHARED.worker_ptrs[worker_id].load(Ordering::Acquire)
        as *mut FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>;
    if worker_ptr.is_null() {
        loop {
            x86_64::instructions::hlt();
        }
    }

    let worker = unsafe { &mut *worker_ptr };
    unsafe {
        Msr::new(MSR_VM_HSAVE_PA).write(worker.hsave_pa.as_u64());
    }

    FUZZ_SHARED.workers_online.fetch_add(1, Ordering::AcqRel);

    // Wait for BSP release barrier so all cores begin fuzzing simultaneously.
    while !FUZZ_SHARED.go_signal.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let mut mem = OffsetOnlyPhysMemory {
        phys_mem_offset: VirtAddr::new(FUZZ_SHARED.phys_mem_offset.load(Ordering::Acquire)),
    };
    let tel = &FUZZ_SHARED.telemetry[worker_id];

    while !FUZZ_SHARED.stop_signal.load(Ordering::Relaxed) {
        let outcome = unsafe { worker.run_one_iteration(&mut mem) };
        if matches!(outcome, FuzzCaseOutcome::Crash { .. })
            || (worker.counters.executions & 0x3F) == 0
        {
            sync_telemetry(worker, tel);
        }
    }
    sync_telemetry(worker, tel);

    loop {
        x86_64::instructions::hlt();
    }
}

#[inline]
fn sync_telemetry(
    worker: &FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>,
    tel: &WorkerTelemetry,
) {
    tel.executions
        .store(worker.counters.executions, Ordering::Relaxed);
    tel.normal
        .store(worker.counters.normal_completions, Ordering::Relaxed);
    tel.crashes.store(worker.counters.crashes, Ordering::Relaxed);
    tel.io_bailouts
        .store(worker.counters.io_bailouts, Ordering::Relaxed);
    tel.mmio_bailouts
        .store(worker.counters.mmio_bailouts, Ordering::Relaxed);
    tel.timeouts
        .store(worker.counters.timeouts, Ordering::Relaxed);
    tel.cow_faults
        .store(worker.counters.cow_faults, Ordering::Relaxed);
}

fn print_crash_artifact(worker_id: usize, worker: &FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>) {
    let c = &worker.first_crash;
    if !c.valid {
        return;
    }
    fuzz_println!();
    fuzz_println!("========================================================");
    fuzz_println!(
        "  [CRASH] Worker #{} (iter #{}) vec=#{} RIP={:#x} CR2={:#x} ERR={:#x}",
        worker_id,
        c.iteration,
        c.vector,
        c.rip,
        c.cr2,
        c.error_code
    );
    let show = c.input_len.min(32);
    crate::serial_print!("  [CRASH] Input ({} bytes) hex: ", c.input_len);
    for b in &c.input[..show] {
        crate::serial_print!("{:02x} ", b);
    }
    crate::serial_println!();
    crate::serial_print!("  [CRASH] Input ASCII: \"");
    for &b in &c.input[..show] {
        let ch = if (0x20..=0x7E).contains(&b) {
            b as char
        } else {
            '.'
        };
        crate::serial_print!("{}", ch);
    }
    crate::serial_println!("\"");
    fuzz_println!("========================================================");
}

/// Entry point for Architecture B bare-metal dedicated static-snapshot fuzzing.
pub fn run_bare_metal_fuzzer(
    boot_info: &BootInfo,
    frame_allocator: &mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
    tramp_pa: Option<PhysAddr>,
) -> ! {
    fuzz_println!("========================================================");
    fuzz_println!("  blog_hv Architecture B: Bare-Metal Snapshot Fuzzer OS ");
    fuzz_println!("========================================================");

    let ramdisk_addr = boot_info
        .ramdisk_addr
        .into_option()
        .expect("ramdisk_addr missing");
    let ramdisk_len = boot_info.ramdisk_len as usize;
    let ramdisk_bytes = unsafe { core::slice::from_raw_parts(ramdisk_addr as *const u8, ramdisk_len) };

    let snap = match StaticSnapshotView::parse(ramdisk_bytes) {
        Ok(v) => v,
        Err(e) => {
            fuzz_println!("[FUZZ-OS] Failed to parse BLOGSNAP ramdisk: {:?}", e);
            crate::hlt_loop();
        }
    };

    let hdr = snap.header();
    fuzz_println!(
        "[FUZZ-OS] Loaded .bhs snapshot: {} sparse region(s), {} KiB stored RAM (ram_size={:#x})",
        snap.region_count(),
        snap.total_stored_ram_bytes() / 1024,
        hdr.ram_size
    );
    fuzz_println!(
        "[FUZZ-OS] Entry RIP={:#x} RSP={:#x} CR3={:#x} InputGVA={:#x} (max={} B, seed={} B)",
        hdr.rip,
        hdr.rsp,
        hdr.cr3,
        hdr.input_gva,
        hdr.input_max_len,
        hdr.seed_len
    );

    let caps: SvmCapabilities = match check_svm_support() {
        Ok(c) => c,
        Err(e) => {
            fuzz_println!("[FUZZ-OS] AMD-V SVM unavailable on host CPU: {:?}", e);
            crate::hlt_loop();
        }
    };
    fuzz_println!(
        "[FUZZ-OS] AMD-V capabilities: rev={}, NASID={}, NPT={}, NRIPS={}, FlushByAsid={}",
        caps.revision,
        caps.nasid,
        caps.npt,
        caps.nrip_save,
        caps.flush_by_asid
    );
    if !caps.npt {
        fuzz_println!("[FUZZ-OS] Nested Paging (NPT) is required for CoW fuzzing.");
        crate::hlt_loop();
    }

    enable_fpu_sse();
    unsafe { enable_svm() };

    // 1. Discover bare-metal CPU topology from ACPI MADT.
    let topo = discover_cpu_topology(boot_info.rsdp_addr.into_option(), phys_mem_offset);
    let max_workers = topo
        .count
        .min(MAX_FUZZ_WORKERS)
        .min((caps.nasid.saturating_sub(1)) as usize)
        .max(1);
    let smp_possible = max_workers > 1 && tramp_pa.is_some();
    let worker_count = if smp_possible { max_workers } else { 1 };
    fuzz_println!(
        "[FUZZ-OS] ACPI topology: {} CPU(s) discovered (BSP APIC ID={}, LAPIC={:#x}) -> launching {} independent worker(s)",
        topo.count,
        topo.apic_ids[0],
        topo.lapic_base,
        worker_count
    );

    // 2. Load sparse guest physical RAM ONCE into shared immutable physical frames.
    //    Chunk large regions into <= 1 MiB (256-frame) segments so fragmented
    //    bare-metal physical memory maps succeed without huge contiguous runs.
    let mut golden_segments: Vec<GoldenRamSegment> = Vec::new();
    for idx in 0..snap.region_count() {
        let reg = snap.region(idx).unwrap();
        let data = snap.region_bytes(idx).unwrap();
        let mut off = 0usize;
        while off < data.len() {
            let chunk_bytes = (data.len() - off).min(256 * PAGE_SIZE);
            let chunk_pages = chunk_bytes / PAGE_SIZE;
            let frame = frame_allocator
                .allocate_contiguous_frames(chunk_pages)
                .expect("out of physical RAM while loading golden snapshot");
            let dst_pa = frame.start_address();
            let dst_va = (phys_mem_offset + dst_pa.as_u64()).as_mut_ptr::<u8>();
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr().add(off), dst_va, chunk_bytes);
            }
            golden_segments.push(GoldenRamSegment {
                gpa: reg.gpa + off as u64,
                hpa: dst_pa,
                size: chunk_bytes as u64,
            });
            off += chunk_bytes;
        }
    }
    fuzz_println!(
        "[FUZZ-OS] Shared immutable golden RAM ready ({} physical segment(s), zero-copied across all {} core(s)).",
        golden_segments.len(),
        worker_count
    );

    // 3. Allocate private per-core FuzzWorkers, private NPT roots, and private scratch pools.
    FUZZ_SHARED
        .phys_mem_offset
        .store(phys_mem_offset.as_u64(), Ordering::Release);
    FUZZ_SHARED
        .workers_expected
        .store(worker_count, Ordering::Release);

    let worker_pages =
        (core::mem::size_of::<FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>>() + PAGE_SIZE - 1)
            / PAGE_SIZE;
    let mut ap_stacks = [0u64; MAX_FUZZ_WORKERS];

    {
        let mut phys_mem = KernelPhysMemory::new(frame_allocator, phys_mem_offset);
        for w in 0..worker_count {
            let worker_pa = phys_mem
                .allocate_contiguous_zeroed_frames(worker_pages)
                .expect("FuzzWorker alloc failed");
            let worker_va = (phys_mem_offset + worker_pa.as_u64())
                .as_mut_ptr::<FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>>();

            let scratch_base = phys_mem
                .allocate_contiguous_zeroed_frames(WORKER_POOL_CAP)
                .expect("per-worker scratch pool alloc failed");
            let scratch_pool =
                ScratchFramePool::<WORKER_POOL_CAP>::from_contiguous(scratch_base, WORKER_POOL_CAP);

            if w > 0 {
                let stack_pa = phys_mem
                    .allocate_contiguous_zeroed_frames(AP_STACK_PAGES)
                    .expect("AP host stack alloc failed");
                ap_stacks[w] = phys_mem_offset.as_u64()
                    + stack_pa.as_u64()
                    + (AP_STACK_PAGES * PAGE_SIZE) as u64;
            }

            let asid = (w as u32) + 1;
            unsafe {
                FuzzWorker::init_in_place(
                    worker_va,
                    w,
                    asid,
                    caps,
                    hdr,
                    snap.seed_bytes(),
                    &golden_segments,
                    &mut phys_mem,
                    scratch_pool,
                    false,
                )
                .expect("FuzzWorker::init_in_place failed");
            }

            FUZZ_SHARED.worker_ptrs[w].store(worker_va as u64, Ordering::Release);
            let apic_byte = (topo.apic_ids[w] & 0xFF) as usize;
            FUZZ_SHARED.apic_to_worker[apic_byte].store(w, Ordering::Release);
        }
    }

    // 4. Wake bare-metal APs via ap_trampoline.rs + INIT-SIPI-SIPI.
    FUZZ_SHARED.workers_online.store(1, Ordering::Release);
    if worker_count > 1 {
        let tramp = tramp_pa.unwrap();
        let ap_cr3 = build_ap_boot_cr3(frame_allocator, phys_mem_offset)
            .expect("failed to allocate <4 GiB ap_boot_cr3");
        let host_tables_pages =
            (core::mem::size_of::<HostDescriptorTables>() + PAGE_SIZE - 1) / PAGE_SIZE;
        let host_tables_pa = frame_allocator
            .allocate_contiguous_frames(host_tables_pages)
            .expect("HostDescriptorTables alloc failed")
            .start_address();
        let host_tables = unsafe {
            let ptr = (phys_mem_offset + host_tables_pa.as_u64())
                .as_mut_ptr::<HostDescriptorTables>();
            core::ptr::write_bytes(ptr as *mut u8, 0, host_tables_pages * PAGE_SIZE);
            (*ptr).init_in_place();
            &*ptr
        };

        let tramp_va = (phys_mem_offset + tramp.as_u64()).as_mut_ptr::<u8>();
        let tramp_vec = unsafe {
            install_ap_trampoline(
                tramp_va,
                tramp.as_u64(),
                ap_cr3.as_u64(),
                &host_tables.gdtr as *const _ as u64,
                &host_tables.idtr as *const _ as u64,
                ap_fuzz_worker_entry as *const () as usize as u64,
                &FUZZ_SHARED as *const _ as u64,
            )
        };
        for w in 1..worker_count {
            unsafe {
                set_ap_trampoline_stack(tramp_va, (topo.apic_ids[w] & 0xFF) as u8, ap_stacks[w]);
            }
        }

        fuzz_println!(
            "[FUZZ-OS] Booting {} bare-metal AP(s) via INIT-SIPI-SIPI (tramp_pa={:#x}, vec={:#x}, ap_cr3={:#x})...",
            worker_count - 1,
            tramp.as_u64(),
            tramp_vec,
            ap_cr3.as_u64()
        );

        for w in 1..worker_count {
            let apic_id = topo.apic_ids[w];
            unsafe {
                // INIT Level Assert (delivery=5, level=1, trigger=1)
                lapic_send_icr(phys_mem_offset, topo.lapic_base, apic_id, 0x0000_C500);
                busy_wait_cycles(10_000_000);
                // INIT Level De-assert
                lapic_send_icr(phys_mem_offset, topo.lapic_base, apic_id, 0x0000_8500);
                busy_wait_cycles(2_000_000);
                // SIPI #1
                lapic_send_icr(
                    phys_mem_offset,
                    topo.lapic_base,
                    apic_id,
                    0x0000_4600 | (tramp_vec as u32),
                );
                busy_wait_cycles(2_000_000);
            }
        }

        // Wait for APs to enter ap_fuzz_worker_entry.
        for _ in 0..500_000_000u64 {
            if FUZZ_SHARED.workers_online.load(Ordering::Acquire) >= worker_count {
                break;
            }
            core::hint::spin_loop();
        }
    }

    let online = FUZZ_SHARED.workers_online.load(Ordering::Acquire);
    fuzz_println!(
        "[FUZZ-OS] {}/{} bare-metal AMD-V worker(s) online; starting lock-free parallel fuzzing...",
        online,
        worker_count
    );

    // 5. Program BSP VM_HSAVE_PA and release all AP workers simultaneously.
    let bsp_worker = unsafe {
        &mut *(FUZZ_SHARED.worker_ptrs[0].load(Ordering::Acquire)
            as *mut FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>)
    };
    unsafe {
        x86_64::instructions::interrupts::disable();
        Msr::new(MSR_VM_HSAVE_PA).write(bsp_worker.hsave_pa.as_u64());
    }

    let start_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    FUZZ_SHARED.go_signal.store(true, Ordering::Release);

    let mut bsp_mem = OffsetOnlyPhysMemory { phys_mem_offset };
    let bsp_tel = &FUZZ_SHARED.telemetry[0];
    let mut report_idx = 0u64;

    loop {
        for _ in 0..256 {
            let _ = unsafe { bsp_worker.run_one_iteration(&mut bsp_mem) };
        }
        sync_telemetry(bsp_worker, bsp_tel);

        // Print any newly discovered first crash per worker immediately.
        for w in 0..worker_count {
            let t = &FUZZ_SHARED.telemetry[w];
            if t.crashes.load(Ordering::Relaxed) > 0
                && !t.crash_reported.swap(true, Ordering::AcqRel)
            {
                let wp = FUZZ_SHARED.worker_ptrs[w].load(Ordering::Acquire)
                    as *const FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>;
                if !wp.is_null() {
                    print_crash_artifact(w, unsafe { &*wp });
                }
            }
        }

        report_idx += 1;
        if report_idx <= 5 || report_idx % 20 == 0 {
            let mut total_execs = 0u64;
            let mut total_crashes = 0u64;
            let mut total_cow = 0u64;
            let mut total_io = 0u64;
            let mut total_mmio = 0u64;
            let mut total_to = 0u64;

            for w in 0..worker_count {
                let t = &FUZZ_SHARED.telemetry[w];
                total_execs += t.executions.load(Ordering::Relaxed);
                total_crashes += t.crashes.load(Ordering::Relaxed);
                total_cow += t.cow_faults.load(Ordering::Relaxed);
                total_io += t.io_bailouts.load(Ordering::Relaxed);
                total_mmio += t.mmio_bailouts.load(Ordering::Relaxed);
                total_to += t.timeouts.load(Ordering::Relaxed);
            }

            let elapsed_cycles = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start_tsc);
            let cyc_per_exec = if total_execs > 0 {
                elapsed_cycles / total_execs
            } else {
                0
            };

            fuzz_println!(
                "[FUZZ-STATS] workers={}/{} execs={} ({} cyc/exec) crashes={} cow={} io_bail={} mmio_bail={} timeouts={}",
                online,
                worker_count,
                total_execs,
                cyc_per_exec,
                total_crashes,
                total_cow,
                total_io,
                total_mmio,
                total_to
            );

            // Per-core distribution line proving lock-free multicore scaling.
            crate::serial_print!("[FUZZ-CORES]");
            for w in 0..worker_count {
                crate::serial_print!(
                    " c{}={}",
                    w,
                    FUZZ_SHARED.telemetry[w].executions.load(Ordering::Relaxed)
                );
            }
            crate::serial_println!();
        }
    }
}
