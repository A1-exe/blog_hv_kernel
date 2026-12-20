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
//! 6. Gives each core the captured `XCR0` and `TSC_AUX`, plus a LAPIC timer that
//!    stops guests which never exit on their own.
//! 7. Runs lock-free parallel `VMRUN` fuzz loops across every core with live
//!    telemetry and crash artifact reporting over serial + framebuffer.
//! 8. Reports every distinct gap (missing page, unsupported MSR, dirty-page
//!    limit) and periodically proves that shared golden RAM never changed.

use alloc::{collections::VecDeque, format, vec::Vec};
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use bootloader_api::{BootInfo, info::MemoryRegionKind};
use hypervisor::net::{
    report::SNAPSHOT_LABEL,
    uplink::{Addresses, Uplink},
};
use hypervisor::svm::{
    SvmCapabilities,
    ap_trampoline::{install_ap_trampoline, set_ap_trampoline_stack},
    check_svm_support,
    corpus::{COVERAGE_MAP_PAGES, COVERAGE_MAP_SIZE, Corpus, Feedback, MAX_CORPUS},
    enable_svm,
    fatal::{FatalAddress, MAX_FATAL},
    fuzzer::{
        CrashReport, FuzzCaseOutcome, FuzzWorker, GAP_MSR_WRITE, GapKind, GoldenRamSegment, MAX_CRASHES,
        MAX_EXITS, MAX_GAPS, SavedBytes,
    },
    lapic::host_is_x2apic,
    paging::{
        PTE_HUGE, PTE_PRESENT, PTE_WRITABLE, PagingError, RawPageTable, count_writable_leaves,
        translate_gva_to_gpa, translate_gpa_to_hpa,
    },
    passthrough::HostDescriptorTables,
    preload::{PRELOAD_MAGIC, PRELOAD_MANIFEST_TYPE, PreloadManifest},
    records::{RecordKind, Records},
    static_snapshot::{
        SNAP_FLAG_FULL_CPU, SNAP_FLAG_FULL_RAM, STATIC_SNAPSHOT_MAGIC, StaticSnapshotHeader,
        StaticSnapshotError, StaticSnapshotView, sanitize_xsave,
    },
    vmcb::{
        LAPIC_ICR_HIGH_OFFSET, LAPIC_ICR_LOW_OFFSET, MSR_TSC_AUX, MSR_VM_HSAVE_PA, MSR_X2APIC_ICR,
        XSaveArea,
    },
    vmrun::svm_save_fpu_state,
};
use hypervisor::utils::{PAGE_SIZE, PhysMemory, ScratchFramePool};
use x86_64::{
    PhysAddr, VirtAddr,
    registers::{
        control::{Cr0, Cr0Flags, Cr3, Cr4, Cr4Flags, Cr8},
        model_specific::Msr,
    },
};

use crate::acpi::discover_cpu_topology;
use crate::e1000e::E1000e;
use crate::memory::BootInfoFrameAllocator;
use crate::svm::KernelPhysMemory;
use crate::{println, serial_println};

/// Maximum physical AMD cores participating in parallel lock-free fuzzing.
pub const MAX_FUZZ_WORKERS: usize = 16;
/// Per-worker private CoW scratch pool capacity (2048 x 4 KiB = 8 MiB per core).
/// A run that dirties more pages ends early and counts as `dirty_limit`.
pub const WORKER_POOL_CAP: usize = 2048;
pub const WORKER_MAX_DIRTY: usize = 2048;
/// Private host stack size per AP worker (64 KiB = 16 x 4 KiB pages).
const AP_STACK_PAGES: usize = 16;

macro_rules! fuzz_println {
    () => {
        println!();
        serial_println!();
    };
    ($($arg:tt)*) => {{
        println!($($arg)*);
        serial_println!($($arg)*);
    }};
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
    completions: AtomicU64,
    idle: AtomicU64,
    exit_limit: AtomicU64,
    dirty_limit: AtomicU64,
    unsupported: AtomicU64,
    injection_failures: AtomicU64,
    reset_failures: AtomicU64,
    cow_faults: AtomicU64,
    os_faults: AtomicU64,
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
            completions: AtomicU64::new(0),
            idle: AtomicU64::new(0),
            exit_limit: AtomicU64::new(0),
            dirty_limit: AtomicU64::new(0),
            unsupported: AtomicU64::new(0),
            injection_failures: AtomicU64::new(0),
            reset_failures: AtomicU64::new(0),
            cow_faults: AtomicU64::new(0),
            os_faults: AtomicU64::new(0),
        }
    }
}

struct FuzzSharedControl {
    phys_mem_offset: AtomicU64,
    workers_online: AtomicUsize,
    go_signal: AtomicBool,
    stop_signal: AtomicBool,
    /// Captured guest values every core loads before fuzzing.
    guest_xcr0: AtomicU64,
    guest_tsc_aux: AtomicU64,
    /// LAPIC access: virtual base for xAPIC, and timer ticks per watchdog period.
    lapic_va: AtomicU64,
    watchdog_ticks: AtomicU64,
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
            workers_online: AtomicUsize::new(0),
            go_signal: AtomicBool::new(false),
            stop_signal: AtomicBool::new(false),
            guest_xcr0: AtomicU64::new(1),
            guest_tsc_aux: AtomicU64::new(0),
            lapic_va: AtomicU64::new(0),
            watchdog_ticks: AtomicU64::new(0),
            apic_to_worker: [EMPTY_USIZE; 256],
            worker_ptrs: [EMPTY_U64; MAX_FUZZ_WORKERS],
            telemetry: [EMPTY_TEL; MAX_FUZZ_WORKERS],
        }
    }
}

static FUZZ_SHARED: FuzzSharedControl = FuzzSharedControl::new();

/// Where the snapshot image sits in physical memory.
enum SnapshotSource {
    /// `snapshot-loader.efi` spread it over several physical chunks.
    Preloaded(&'static PreloadManifest),
    /// The BIOS bootloader passed it as one ramdisk.
    Ramdisk(&'static [u8]),
}

impl SnapshotSource {
    fn find(boot_info: &BootInfo) -> Option<Self> {
        let offset = boot_info.physical_memory_offset.into_option()?;
        let manifest = boot_info
            .memory_regions
            .iter()
            .find(|r| r.kind == MemoryRegionKind::UnknownUefi(PRELOAD_MANIFEST_TYPE))
            // SAFETY: only `snapshot-loader.efi` uses this memory type, and nothing
            // in the kernel allocates from it.
            .map(|r| unsafe { &*((offset + r.start) as *const PreloadManifest) })
            .filter(|m| m.magic == PRELOAD_MAGIC && m.chunk_count > 0);
        if let Some(manifest) = manifest {
            return Some(Self::Preloaded(manifest));
        }
        let addr = boot_info.ramdisk_addr.into_option()?;
        // SAFETY: the bootloader maps `ramdisk_len` bytes at `ramdisk_addr`.
        let bytes = unsafe {
            core::slice::from_raw_parts(addr as *const u8, boot_info.ramdisk_len as usize)
        };
        bytes
            .starts_with(&STATIC_SNAPSHOT_MAGIC)
            .then_some(Self::Ramdisk(bytes))
    }

    fn parse(&self, phys_mem_offset: VirtAddr) -> Result<StaticSnapshotView<'static>, StaticSnapshotError> {
        match self {
            Self::Ramdisk(bytes) => StaticSnapshotView::parse(bytes),
            Self::Preloaded(m) => {
                let first = m.chunks()[0];
                let va = phys_mem_offset + first.hpa;
                // SAFETY: the loader filled this chunk, and nobody writes to it.
                let prefix =
                    unsafe { core::slice::from_raw_parts(va.as_ptr::<u8>(), first.len as usize) };
                StaticSnapshotView::parse_prefix(prefix, m.total_len)
            }
        }
    }

    /// Instructions for this run. The BIOS bootloader cannot pass any.
    fn run_config(&self, phys_mem_offset: VirtAddr) -> &'static [u8] {
        match self {
            Self::Preloaded(m) if m.config_len > 0 => {
                let va = phys_mem_offset + m.config_hpa;
                // SAFETY: the loader filled this range, and nobody writes to it.
                unsafe { core::slice::from_raw_parts(va.as_ptr::<u8>(), m.config_len as usize) }
            }
            _ => &[],
        }
    }

    /// Physical address of image byte `offset`, and how many bytes follow it
    /// without a break. `None` if the data is not page-aligned in memory.
    fn locate(&self, offset: u64, phys_mem_offset: VirtAddr) -> Option<(PhysAddr, u64)> {
        let (pa, run) = match self {
            Self::Preloaded(m) => m.locate(offset)?,
            Self::Ramdisk(bytes) => {
                // The bootloader loads the ramdisk into one physical run.
                let mem = OffsetOnlyPhysMemory { phys_mem_offset };
                let cr3 = Cr3::read().0.start_address().as_u64();
                let va = bytes.as_ptr() as u64 + offset;
                let pa = translate_gva_to_gpa(&mem, cr3, None, va)?;
                (pa, bytes.len() as u64 - offset)
            }
        };
        (pa % PAGE_SIZE as u64 == 0).then_some((PhysAddr::new(pa), run))
    }
}

/// Check whether the boot media supplied a `BLOGSNAP` (`.bhs`) static snapshot
/// for Architecture B bare-metal fuzzing.
pub fn has_static_snapshot(boot_info: &BootInfo) -> bool {
    SnapshotSource::find(boot_info).is_some()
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

/// Interrupt vector of the per-core watchdog timer.
const WATCHDOG_VECTOR: u32 = 0xE0;
/// Watchdog period in TSC cycles (a few milliseconds).
const WATCHDOG_PERIOD_CYCLES: u64 = 10_000_000;

const LAPIC_EOI: u64 = 0x0B0;
const LAPIC_SVR: u64 = 0x0F0;
const LAPIC_LVT_TIMER: u64 = 0x320;
const LAPIC_LVT_LINT0: u64 = 0x350;
const LAPIC_TIMER_INITIAL: u64 = 0x380;
const LAPIC_TIMER_CURRENT: u64 = 0x390;
const LAPIC_TIMER_DIVIDE: u64 = 0x3E0;
const LAPIC_LVT_MASKED: u32 = 1 << 16;
const LAPIC_TIMER_PERIODIC: u32 = 1 << 17;

/// x2APIC exposes each xAPIC register offset as MSR `0x800 + (offset >> 4)`.
fn lapic_write(offset: u64, value: u32) {
    unsafe {
        if host_is_x2apic() {
            Msr::new(0x800 + (offset >> 4) as u32).write(value as u64);
        } else {
            let base = FUZZ_SHARED.lapic_va.load(Ordering::Relaxed);
            core::ptr::write_volatile((base + offset) as *mut u32, value);
        }
    }
}

fn lapic_read(offset: u64) -> u32 {
    unsafe {
        if host_is_x2apic() {
            Msr::new(0x800 + (offset >> 4) as u32).read() as u32
        } else {
            let base = FUZZ_SHARED.lapic_va.load(Ordering::Relaxed);
            core::ptr::read_volatile((base + offset) as *const u32)
        }
    }
}

/// Take the pending physical interrupt through the host IDT, then dismiss it.
fn ack_host_interrupt() {
    unsafe {
        core::arch::asm!("sti", "nop", "cli", options(nomem, nostack));
    }
    lapic_write(LAPIC_EOI, 0);
}

/// Enable this core's LAPIC and mask the legacy interrupt line.
fn prepare_lapic() {
    lapic_write(LAPIC_SVR, 0x1FF);
    lapic_write(LAPIC_LVT_LINT0, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_TIMER_DIVIDE, 0b1011); // divide by 1
}

/// Measure how many LAPIC timer ticks one watchdog period takes.
fn calibrate_watchdog() -> u32 {
    lapic_write(LAPIC_LVT_TIMER, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_TIMER_INITIAL, u32::MAX);
    busy_wait_cycles(WATCHDOG_PERIOD_CYCLES);
    let elapsed = u32::MAX - lapic_read(LAPIC_TIMER_CURRENT);
    lapic_write(LAPIC_TIMER_INITIAL, 0);
    elapsed.max(1)
}

/// Give the current core the guest state that `VMRUN` does not switch, then
/// start its watchdog. Returns whether the core uses `XSAVE`.
fn prepare_worker_core() -> bool {
    x86_64::instructions::interrupts::disable();
    Cr8::write(None);

    let has_xsave = core::arch::x86_64::__cpuid(1).ecx & (1 << 26) != 0;
    if has_xsave {
        unsafe {
            Cr4::update(|f| f.insert(Cr4Flags::OSXSAVE));
            let xcr0 = FUZZ_SHARED.guest_xcr0.load(Ordering::Acquire);
            core::arch::asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") xcr0 as u32,
                in("edx") (xcr0 >> 32) as u32,
                options(nomem, nostack)
            );
        }
    }
    let has_rdtscp = core::arch::x86_64::__cpuid(0x8000_0001).edx & (1 << 27) != 0;
    if has_rdtscp {
        unsafe {
            Msr::new(MSR_TSC_AUX).write(FUZZ_SHARED.guest_tsc_aux.load(Ordering::Acquire));
        }
    }

    prepare_lapic();
    lapic_write(LAPIC_LVT_TIMER, WATCHDOG_VECTOR | LAPIC_TIMER_PERIODIC);
    lapic_write(
        LAPIC_TIMER_INITIAL,
        FUZZ_SHARED.watchdog_ticks.load(Ordering::Acquire) as u32,
    );
    has_xsave
}

/// Choose the `XCR0` every core runs with: the guest's value, limited to what
/// this CPU supports and what fits in `XSaveArea`.
fn select_xcr0(hdr: &StaticSnapshotHeader) -> u64 {
    if core::arch::x86_64::__cpuid(1).ecx & (1 << 26) == 0 {
        return 1;
    }
    let leaf = core::arch::x86_64::__cpuid_count(0xD, 0);
    let supported = (leaf.eax as u64) | ((leaf.edx as u64) << 32);
    let has_full_cpu = (hdr.flags & SNAP_FLAG_FULL_CPU) != 0;
    let wanted = if has_full_cpu {
        hdr.xcr0 | 1
    } else if hdr.cr4 & Cr4Flags::PROTECTION_KEY_USER.bits() != 0 {
        // Without component 9, a guest write to PKRU would survive every reset.
        0b111 | 1 << 9
    } else {
        0b111
    };
    let mut xcr0 = wanted & supported;
    if leaf.ecx as usize > core::mem::size_of::<XSaveArea>() {
        xcr0 &= 0b111;
    }
    if has_full_cpu && xcr0 != wanted {
        fuzz_println!(
            "[FUZZ-OS] WARNING: guest XCR0={:#x}, but this CPU can only provide {:#x}; vector code may fault",
            wanted,
            xcr0
        );
    }
    xcr0
}

/// `MXCSR` bits this CPU accepts. Loading any other bit raises `#GP`.
fn supported_mxcsr() -> u32 {
    let mut area = XSaveArea::new_initial();
    // SAFETY: the area is aligned and writable, and the caller enabled the FPU.
    unsafe { svm_save_fpu_state(&mut area, 0) };
    match u32::from_le_bytes(area.data[28..32].try_into().unwrap()) {
        0 => 0xFFBF, // the architectural default for CPUs that report no mask
        mask => mask,
    }
}

/// Golden pages to checksum per audit. Larger snapshots use an even sample.
const AUDIT_MAX_PAGES: u64 = 16 * 1024;

/// Checksum shared golden RAM. Returns `(checksum, pages_read)`.
fn checksum_golden(segments: &[GoldenRamSegment], phys_mem_offset: VirtAddr) -> (u64, u64) {
    // Every zero-filled segment shares one frame, so checking the first suffices.
    let first_zero = segments.iter().position(|s| s.zero_filled);
    let pages_of = |i: usize, s: &GoldenRamSegment| match s.zero_filled {
        true => u64::from(first_zero == Some(i)),
        false => s.size / 4096,
    };
    let total: u64 = segments.iter().enumerate().map(|(i, s)| pages_of(i, s)).sum();
    let stride = total.div_ceil(AUDIT_MAX_PAGES).max(1);
    let (mut hash, mut index, mut pages) = (0xCBF2_9CE4_8422_2325u64, 0u64, 0u64);
    for (i, seg) in segments.iter().enumerate() {
        for page in 0..pages_of(i, seg) {
            if seg.zero_filled || index % stride == 0 {
                let va = phys_mem_offset + seg.hpa.as_u64() + page * 4096;
                let words = unsafe { core::slice::from_raw_parts(va.as_ptr::<u64>(), 512) };
                for &w in words {
                    hash = (hash ^ w).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
                }
                pages += 1;
            }
            index += 1;
        }
    }
    (hash, pages)
}

/// Print one gap with the step that closes it, and the input that hit it.
fn write_gap(
    out: &mut impl Write,
    kind: GapKind,
    detail: u64,
    rip: u64,
    full_ram: bool,
) -> fmt::Result {
    match kind {
        GapKind::MissingPage => writeln!(
            out,
            "[GAP] missing page GPA={:#x} first RIP={:#x}: {}",
            detail,
            rip,
            if full_ram {
                "device memory or a RAM hole; move the snapshot point past the device access"
            } else {
                "recapture without --working-set-only, or add its address with --extra-gva"
            }
        ),
        GapKind::Msr => writeln!(
            out,
            "[GAP] unsupported {} MSR={:#x} RIP={:#x}",
            if detail & GAP_MSR_WRITE != 0 { "WRMSR" } else { "RDMSR" },
            detail & !GAP_MSR_WRITE,
            rip
        ),
        GapKind::Port => writeln!(out, "[GAP] device port I/O port={:#x} RIP={:#x}", detail, rip),
        GapKind::Exit => writeln!(
            out,
            "[GAP] unsupported instruction, SVM exit={:#x} RIP={:#x}",
            detail,
            rip
        ),
        GapKind::DirtyLimit => writeln!(
            out,
            "[GAP] memory: the run wrote to more than {} pages, RIP={:#x}; raise WORKER_MAX_DIRTY if the target needs them",
            WORKER_MAX_DIRTY,
            rip
        ),
        GapKind::Injection => writeln!(
            out,
            "[GAP] cannot write input at GVA={:#x}; its page or page tables are missing",
            detail
        ),
        GapKind::Timeout => writeln!(
            out,
            "[GAP] hang: the cycle budget ran out at RIP={:#x}: a loop, a wait for another CPU or device, or a busy host",
            rip
        ),
        GapKind::Idle => writeln!(
            out,
            "[GAP] hang: the guest went idle before FUZZ_DONE, RIP={:#x}; it waits for an interrupt or another CPU",
            rip
        ),
        GapKind::ExitLimit => writeln!(
            out,
            "[GAP] hang: the run caused more than {} VM exits, RIP={:#x}; usually a loop around CPUID or another intercepted instruction",
            MAX_EXITS,
            rip
        ),
        GapKind::Reset => writeln!(
            out,
            "[GAP] snapshot reset FAILED; later results on that worker are unreliable"
        ),
    }
}

fn print_gap(kind: GapKind, detail: u64, rip: u64, input: Option<&SavedBytes>, full_ram: bool) {
    let _ = write_gap(&mut ScreenAndSerial, kind, detail, rip, full_ram);
    // The screen has no room for up to 8192 digits.
    if let Some(input) = input.filter(|input| !input.is_empty()) {
        serial_println!("[GAP] input {}", input);
    }
}

/// Write everything about a crash except its first line.
fn write_crash_details(
    out: &mut impl Write,
    crash: &CrashReport,
    input: &SavedBytes,
    report: &SavedBytes,
) -> fmt::Result {
    writeln!(out, "[CRASH] regs {}", crash.cpu)?;
    if let Some(fatal) = &crash.fatal {
        writeln!(out, "[CRASH] callers {}", fatal.callers)?;
    }
    for line in report.text_lines() {
        writeln!(out, "[CRASH] report | {}", line)?;
    }
    writeln!(out, "[CRASH] input {}", input)
}

struct Serial;

impl Write for Serial {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        crate::serial_print!("{}", text);
        Ok(())
    }
}

struct ScreenAndSerial;

impl Write for ScreenAndSerial {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        crate::print!("{}", text);
        crate::serial_print!("{}", text);
        Ok(())
    }
}

/// A finding on its way to `fuzz-collect`. The finding itself stays in its worker's table or
/// in the corpus, which never lose an entry.
#[derive(Clone, Copy)]
enum Finding {
    Crash { worker: u8, index: u8 },
    Gap { worker: u8, index: u8 },
    Input { index: u16 },
}

/// Sends findings and statistics over the network, if the run configuration asks for it.
/// Only the first core uses it, between two runs. The other cores fill their own tables and
/// never wait.
struct Reporter {
    link: Option<Uplink<E1000e>>,
    snapshot: &'static str,
    waiting: VecDeque<Finding>,
    corpus: &'static Corpus,
    full_ram: bool,
    stats_sent: Option<u64>,
}

impl Reporter {
    /// Cycles after which an unanswered packet goes out again, a fraction of a second.
    const RESEND_AFTER: u64 = 1_000_000_000;
    const STATS_EVERY: u64 = 4_000_000_000;

    fn add(&mut self, finding: Finding) {
        if self.link.is_some() {
            self.waiting.push_back(finding);
        }
    }

    /// Send what is due and take what arrived, without waiting for either.
    fn poll(&mut self, now: u64) {
        let Some(link) = &mut self.link else { return };
        link.poll(now);
        if link.is_idle() {
            if let Some(finding) = self.waiting.pop_front() {
                let (snapshot, corpus, full_ram) = (self.snapshot, self.corpus, self.full_ram);
                link.start_report(|text| {
                    let _ = writeln!(text, "{}{}", SNAPSHOT_LABEL, snapshot)
                        .and_then(|()| finding.write(text, corpus, full_ram));
                });
            }
        }
    }

    fn stats_due(&self, now: u64) -> bool {
        self.link.is_some()
            && self.stats_sent.map_or(true, |sent| now.wrapping_sub(sent) >= Self::STATS_EVERY)
    }

    fn send_stats(&mut self, now: u64, stats: &str) {
        self.stats_sent = Some(now);
        if let Some(link) = &mut self.link {
            let snapshot = self.snapshot;
            link.send_stats(|text| {
                let _ = writeln!(text, "{}{}\n{}", SNAPSHOT_LABEL, snapshot, stats);
            });
        }
    }
}

impl Finding {
    fn write(self, out: &mut impl Write, corpus: &Corpus, full_ram: bool) -> fmt::Result {
        let worker = |w: u8| {
            FUZZ_SHARED.worker_ptrs[w as usize].load(Ordering::Acquire)
                as *const FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>
        };
        match self {
            Self::Crash { worker: w, index } => {
                // SAFETY: both tables live as long as the worker and use only atomics.
                let crashes = unsafe { &*core::ptr::addr_of!((*worker(w)).crashes) };
                let Some((crash, input, report)) = crashes.iter().nth(index as usize) else {
                    return Ok(());
                };
                writeln!(out, "[CRASH] Worker #{} (iter #{}) {}", w, crash.iteration, crash)?;
                write_crash_details(out, &crash, input, report)
            }
            Self::Gap { worker: w, index } => {
                // SAFETY: as above.
                let gaps = unsafe { &*core::ptr::addr_of!((*worker(w)).gaps) };
                let Some((kind, detail, rip, _, input)) = gaps.iter().nth(index as usize) else {
                    return Ok(());
                };
                write_gap(out, kind, detail, rip, full_ram)?;
                if input.is_empty() {
                    return Ok(());
                }
                writeln!(out, "[GAP] input {}", input)
            }
            Self::Input { index } => match corpus.get(index as usize) {
                Some(input) => writeln!(out, "[CORPUS] input {}", input),
                None => Ok(()),
            },
        }
    }
}

/// Connect to the collector that the run configuration names. Any problem leaves the serial
/// port as the only output.
fn start_uplink(
    config: &Records,
    own_address: [u8; 4],
    frame_allocator: &mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
) -> Option<Uplink<E1000e>> {
    let mut addresses = Addresses::decode(config.get(RecordKind::Network)?)?;
    if addresses.own == [0; 4] {
        addresses.own = own_address;
    }
    if addresses.own == [0; 4] {
        fuzz_println!("[NET] This machine has no network address, so it reports on the serial port only.");
        return None;
    }
    // These frames belong to the network card alone.
    let memory = frame_allocator.allocate_contiguous_frames(E1000e::FRAMES)?.start_address();
    let Some(card) = E1000e::start(memory, phys_mem_offset) else {
        fuzz_println!("[NET] Found no Intel 82574L network card (e1000e), so reports go to the serial port only.");
        return None;
    };
    let ([a, b, c, d], [e, f, g, h]) = (addresses.own, addresses.collector);
    fuzz_println!(
        "[NET] Reporting to {}.{}.{}.{}:{} as {}.{}.{}.{}",
        e, f, g, h, addresses.port, a, b, c, d
    );
    // The time tells two boots of the same machine apart.
    let session = unsafe { core::arch::x86_64::_rdtsc() };
    Some(Uplink::new(card, addresses, session, Reporter::RESEND_AFTER))
}

/// Say how a run without a crash ended.
fn describe_end(outcome: &FuzzCaseOutcome) -> &'static str {
    match outcome {
        FuzzCaseOutcome::NormalCompletion => "completed",
        FuzzCaseOutcome::Idle => "gap: idle",
        FuzzCaseOutcome::Crash(_) => "crash",
        FuzzCaseOutcome::Unsupported { .. } => "gap: unsupported",
        FuzzCaseOutcome::IoBailout { .. } => "gap: io_bail",
        FuzzCaseOutcome::MmioBailout { .. } => "gap: mmio_bail",
        FuzzCaseOutcome::Timeout { .. } => "gap: timeout",
        FuzzCaseOutcome::ExitLimitExceeded => "gap: exit_limit",
        FuzzCaseOutcome::DirtyLimitExceeded => "gap: dirty_limit",
        FuzzCaseOutcome::InjectionFailed { .. } => "gap: inject_fail",
    }
}

/// Run one input several times, report each run, and halt.
fn replay(
    worker: &mut FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>,
    mem: &mut OffsetOnlyPhysMemory,
    input: &[u8],
    runs: u32,
    full_ram: bool,
) -> ! {
    if input.is_empty() || input.len() > worker.input_limit() {
        fuzz_println!(
            "[REPLAY] rejected: the input has {} bytes, and this snapshot takes 1 to {}",
            input.len(),
            worker.input_limit()
        );
        crate::hlt_loop();
    }
    for run in 1..=runs {
        // SAFETY: the caller prepared this core, and the input fits.
        match unsafe { worker.run_input(mem, input) } {
            FuzzCaseOutcome::Crash(crash) => {
                fuzz_println!("[REPLAY] run {}/{}: crash {}", run, runs, crash);
                fuzz_println!("[REPLAY] regs {}", crash.cpu);
                if let Some(fatal) = &crash.fatal {
                    fuzz_println!("[REPLAY] callers {}", fatal.callers);
                }
                let known = worker.crashes.iter().find(|(known, _, _)| known.key() == crash.key());
                if let Some((_, _, report)) = known.filter(|_| run == 1) {
                    for line in report.text_lines() {
                        serial_println!("[REPLAY] report | {}", line);
                    }
                }
            }
            other => fuzz_println!("[REPLAY] run {}/{}: {}", run, runs, describe_end(&other)),
        }
        if run == 1 {
            // They show how far the guest OS got.
            for fault in worker.faults.newest_first() {
                serial_println!(
                    "[REPLAY] the guest OS received #{} RIP={:#x} CR2={:#x} ERR={:#x} MODE={}",
                    fault.vector,
                    fault.rip,
                    fault.cr2,
                    fault.error_code,
                    fault.cpu.mode()
                );
            }
        }
    }
    for (kind, detail, rip, _, _) in worker.gaps.iter() {
        print_gap(kind, detail, rip, None, full_ram);
    }
    fuzz_println!("[REPLAY] finished");
    crate::hlt_loop();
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
    // Both GDTs place a 64-bit code segment at selector 0x08, which the kernel
    // IDT's gates use, so this core can share the bootstrap core's IDT.
    crate::interrupts::init_idt();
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
    worker.use_xsave = prepare_worker_core();
    worker.ack_host_interrupt = Some(ack_host_interrupt);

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
    tel.os_faults
        .store(worker.counters.os_faults, Ordering::Relaxed);
    tel.io_bailouts
        .store(worker.counters.io_bailouts, Ordering::Relaxed);
    tel.mmio_bailouts
        .store(worker.counters.mmio_bailouts, Ordering::Relaxed);
    tel.timeouts
        .store(worker.counters.timeouts, Ordering::Relaxed);
    tel.completions
        .store(worker.counters.normal_completions, Ordering::Relaxed);
    tel.idle.store(worker.counters.idle, Ordering::Relaxed);
    tel.exit_limit
        .store(worker.counters.exit_limit_hits, Ordering::Relaxed);
    tel.dirty_limit
        .store(worker.counters.dirty_limit_hits, Ordering::Relaxed);
    tel.unsupported
        .store(worker.counters.unsupported, Ordering::Relaxed);
    tel.injection_failures
        .store(worker.counters.injection_failures, Ordering::Relaxed);
    tel.reset_failures
        .store(worker.counters.reset_failures, Ordering::Relaxed);
    tel.cow_faults
        .store(worker.counters.cow_faults, Ordering::Relaxed);
}

/// Nested page tables of worker 0. Every worker maps golden RAM the same way.
fn bsp_npt_root() -> PhysAddr {
    let worker = FUZZ_SHARED.worker_ptrs[0].load(Ordering::Acquire)
        as *const FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>;
    // SAFETY: the caller has built worker 0, and this field never changes.
    unsafe { (*worker).npt_root }
}

/// Find the guest physical pages of the coverage map that `record` describes.
fn find_coverage_map(
    record: &[u8],
    npt_root: PhysAddr,
    cr3: u64,
    phys_mem_offset: VirtAddr,
) -> Option<[u64; COVERAGE_MAP_PAGES]> {
    let (va, size) = record.split_first_chunk::<8>()?;
    let va = u64::from_le_bytes(*va);
    if va % PAGE_SIZE as u64 != 0 || size != (COVERAGE_MAP_SIZE as u64).to_le_bytes() {
        return None;
    }
    let mem = OffsetOnlyPhysMemory { phys_mem_offset };
    let mut pages = [0; COVERAGE_MAP_PAGES];
    for (page, va) in pages.iter_mut().zip((va..).step_by(PAGE_SIZE)) {
        *page = translate_gva_to_gpa(&mem, cr3, Some(npt_root), va)?;
        translate_gpa_to_hpa(&mem, Some(npt_root), *page)?;
    }
    Some(pages)
}

/// Set up worker `w`: its scratch pool, host stack, and nested page tables.
/// Returns its address and the top of its stack. The boot core keeps its own stack.
fn build_worker(
    w: usize,
    caps: SvmCapabilities,
    hdr: &StaticSnapshotHeader,
    feedback: &'static Feedback,
    golden_segments: &[GoldenRamSegment],
    phys_mem: &mut KernelPhysMemory,
) -> Result<(u64, u64), PagingError> {
    let worker_pages =
        core::mem::size_of::<FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>>().div_ceil(PAGE_SIZE);
    let mut alloc = |pages: usize| {
        phys_mem
            .allocate_contiguous_zeroed_frames(pages)
            .ok_or(PagingError::OutOfMemory)
    };
    let worker_pa = alloc(worker_pages)?;
    let scratch_base = alloc(WORKER_POOL_CAP)?;
    let stack_top = if w > 0 {
        let stack_pa = alloc(AP_STACK_PAGES)?;
        phys_mem.phys_to_virt(stack_pa).as_u64() + (AP_STACK_PAGES * PAGE_SIZE) as u64
    } else {
        0
    };
    let worker_va = phys_mem.phys_to_virt(worker_pa);
    // SAFETY: this function just allocated the zeroed frames, and nothing else uses them.
    unsafe {
        FuzzWorker::init_in_place(
            worker_va.as_mut_ptr::<FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>>(),
            w,
            w as u32 + 1,
            caps,
            hdr,
            feedback,
            golden_segments,
            phys_mem,
            ScratchFramePool::from_contiguous(scratch_base, WORKER_POOL_CAP),
            false,
        )?;
    }
    Ok((worker_va.as_u64(), stack_top))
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

    let source = SnapshotSource::find(boot_info).expect("no snapshot on the boot media");
    let snap = match source.parse(phys_mem_offset) {
        Ok(v) => v,
        Err(e) => {
            fuzz_println!("[FUZZ-OS] Failed to parse BLOGSNAP image: {:?}", e);
            crate::hlt_loop();
        }
    };
    if let SnapshotSource::Preloaded(m) = &source {
        fuzz_println!(
            "[FUZZ-OS] snapshot-loader placed {} MiB in {} memory chunk(s)",
            m.total_len >> 20,
            m.chunks().len()
        );
    }

    let config = match source.run_config(phys_mem_offset) {
        [] => Records::default(),
        bytes => match Records::parse(bytes) {
            Ok(config) => config,
            Err(e) => {
                fuzz_println!("[FUZZ-OS] Cannot use the run configuration: {:?}", e);
                crate::hlt_loop();
            }
        },
    };

    let mut hdr = *snap.header();
    fuzz_println!(
        "[FUZZ-OS] Loaded .bhs snapshot: {} sparse region(s), {} KiB stored RAM, {} KiB zero-filled (ram_size={:#x})",
        snap.region_count(),
        snap.total_stored_ram_bytes() / 1024,
        snap.total_zero_ram_bytes() / 1024,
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

    let full_ram = (hdr.flags & SNAP_FLAG_FULL_RAM) != 0;
    let pass_exceptions =
        [&config, &snap.extra()].iter().any(|r| r.get(RecordKind::PassExceptions).is_some());
    if pass_exceptions && !full_ram {
        fuzz_println!(
            "[FUZZ-OS] Cannot pass exceptions to the guest OS: this snapshot holds a working set, which lacks the OS's own pages. Capture all guest RAM with --full."
        );
        crate::hlt_loop();
    }
    if (hdr.flags & SNAP_FLAG_FULL_CPU) == 0 {
        fuzz_println!(
            "[FUZZ-OS] WARNING: snapshot lacks system-call MSRs, KERNEL_GS_BASE, CR8, and live FPU state; recapture it for real targets"
        );
    }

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

    let (cr4, efer) = hdr.unsupported_control_bits(core::arch::x86_64::__cpuid);
    if (cr4, efer) != (0, 0) {
        fuzz_println!(
            "[FUZZ-OS] Cannot run this snapshot: its guest enabled features that this CPU lacks (CR4 bits {:#x}, EFER bits {:#x}). Capture it again with those features turned off in QEMU's `-cpu` option, or fuzz on a CPU that has them.",
            cr4,
            efer
        );
        crate::hlt_loop();
    }
    let xcr0 = select_xcr0(&hdr);
    sanitize_xsave(&mut hdr.xsave, xcr0, supported_mxcsr());

    // 1. Discover bare-metal CPU topology from ACPI MADT.
    let topo = discover_cpu_topology(boot_info.rsdp_addr.into_option(), phys_mem_offset);
    let max_workers = topo
        .count
        .min(MAX_FUZZ_WORKERS)
        .min((caps.nasid.saturating_sub(1)) as usize)
        .max(1);
    let replay_input = config.get(RecordKind::ReplayInput);
    let smp_possible = max_workers > 1 && tramp_pa.is_some() && replay_input.is_none();
    let mut worker_count = if smp_possible { max_workers } else { 1 };
    fuzz_println!(
        "[FUZZ-OS] ACPI topology: {} CPU(s) discovered (BSP APIC ID={}, LAPIC={:#x}) -> launching {} independent worker(s)",
        topo.count,
        topo.apic_ids[0],
        topo.lapic_base,
        worker_count
    );

    // 2. Describe guest RAM as shared immutable segments. Page-aligned regions stay
    //    where the loader put them, so a multi-gigabyte snapshot needs no
    //    second copy. Other regions get copied in <= 1 MiB chunks.
    let zero_frame = {
        let mut mem = KernelPhysMemory::new(frame_allocator, phys_mem_offset);
        mem.allocate_zeroed_frame().expect("zero frame alloc failed")
    };
    // The kernel heap holds 100 KiB; a fragmented full capture needs more.
    let max_segments: usize = (0..snap.region_count())
        .map(|i| 1 + snap.region(i).unwrap().size as usize / (256 * PAGE_SIZE))
        .sum();
    let seg_bytes = max_segments.max(1) * core::mem::size_of::<GoldenRamSegment>();
    let seg_table = frame_allocator
        .allocate_contiguous_frames(seg_bytes.div_ceil(PAGE_SIZE))
        .expect("segment table alloc failed")
        .start_address();
    let seg_ptr = (phys_mem_offset + seg_table.as_u64()).as_mut_ptr::<GoldenRamSegment>();
    let mut seg_count = 0usize;
    let mut push_segment = |segment: GoldenRamSegment| {
        assert!(seg_count < max_segments);
        // SAFETY: `seg_count < max_segments`, and the table holds `max_segments` entries.
        unsafe { seg_ptr.add(seg_count).write(segment) };
        seg_count += 1;
    };
    let mut copied_bytes = 0usize;
    for idx in 0..snap.region_count() {
        let reg = snap.region(idx).unwrap();
        if reg.is_zero_filled() {
            push_segment(GoldenRamSegment {
                gpa: reg.gpa,
                hpa: zero_frame,
                size: reg.size,
                zero_filled: true,
            });
            continue;
        }
        let mut placed = 0u64;
        while placed < reg.size {
            let Some((hpa, run)) = source.locate(reg.data_offset + placed, phys_mem_offset) else {
                break;
            };
            let size = run.min(reg.size - placed);
            push_segment(GoldenRamSegment {
                gpa: reg.gpa + placed,
                hpa,
                size,
                zero_filled: false,
            });
            placed += size;
        }
        if placed == reg.size {
            continue;
        }
        // Only an unaligned BIOS ramdisk gets here, and it fails on the first page.
        assert!(placed == 0, "snapshot image has a gap");
        let data = snap.region_bytes(idx).expect("ramdisk region out of bounds");
        let mut off = 0usize;
        while off < data.len() {
            let chunk_bytes = (data.len() - off).min(256 * PAGE_SIZE);
            let dst_pa = frame_allocator
                .allocate_contiguous_frames(chunk_bytes / PAGE_SIZE)
                .expect("out of physical RAM while loading golden snapshot")
                .start_address();
            let dst_va = (phys_mem_offset + dst_pa.as_u64()).as_mut_ptr::<u8>();
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr().add(off), dst_va, chunk_bytes);
            }
            push_segment(GoldenRamSegment {
                gpa: reg.gpa + off as u64,
                hpa: dst_pa,
                size: chunk_bytes as u64,
                zero_filled: false,
            });
            copied_bytes += chunk_bytes;
            off += chunk_bytes;
        }
    }
    // SAFETY: the loop above initialized the first `seg_count` entries.
    let golden_segments: &[GoldenRamSegment] =
        unsafe { core::slice::from_raw_parts(seg_ptr, seg_count) };
    fuzz_println!(
        "[FUZZ-OS] Shared immutable golden RAM ready ({} physical segment(s), {} KiB copied, shared by all {} core(s)).",
        golden_segments.len(),
        copied_bytes / 1024,
        worker_count
    );

    // 3. Allocate private per-core FuzzWorkers, private NPT roots, and private scratch pools.
    FUZZ_SHARED
        .phys_mem_offset
        .store(phys_mem_offset.as_u64(), Ordering::Release);

    // Take what starting the other cores needs first, because a worker that does not
    // fit may use up the remaining RAM.
    let ap_boot = (worker_count > 1).then(|| {
        let ap_cr3 = build_ap_boot_cr3(frame_allocator, phys_mem_offset)
            .expect("failed to allocate <4 GiB ap_boot_cr3");
        let host_tables_pages = core::mem::size_of::<HostDescriptorTables>().div_ceil(PAGE_SIZE);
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
        (ap_cr3, host_tables)
    });

    let feedback: &'static Feedback = {
        let pages = core::mem::size_of::<Feedback>().div_ceil(PAGE_SIZE);
        let frames = frame_allocator
            .allocate_contiguous_frames(pages)
            .expect("no RAM for the corpus")
            .start_address();
        let va = phys_mem_offset + frames.as_u64();
        // SAFETY: nothing else uses these frames, and zeroed memory is an empty `Feedback`.
        unsafe {
            core::ptr::write_bytes(va.as_mut_ptr::<u8>(), 0, pages * PAGE_SIZE);
            &*va.as_ptr::<Feedback>()
        }
    };
    let corpus = &feedback.corpus;
    for seed in config.all(RecordKind::Seed) {
        corpus.add(seed);
    }
    if corpus.is_empty() {
        corpus.add(snap.seed_bytes());
    }
    let seeds = corpus.len();
    let tokens: Vec<&'static [u8]> =
        config.all(RecordKind::Token).filter(|token| !token.is_empty()).collect();
    let tokens: &'static [&'static [u8]] = tokens.leak();

    let mut ap_stacks = [0u64; MAX_FUZZ_WORKERS];
    let mut phys_mem = KernelPhysMemory::new(frame_allocator, phys_mem_offset);
    for w in 0..worker_count {
        match build_worker(w, caps, &hdr, feedback, golden_segments, &mut phys_mem) {
            Ok((worker, stack_top)) => {
                ap_stacks[w] = stack_top;
                FUZZ_SHARED.worker_ptrs[w].store(worker, Ordering::Release);
                let apic_byte = (topo.apic_ids[w] & 0xFF) as usize;
                FUZZ_SHARED.apic_to_worker[apic_byte].store(w, Ordering::Release);
            }
            Err(e) if w == 0 => panic!("cannot set up even one worker: {:?}", e),
            Err(e) => {
                fuzz_println!(
                    "[FUZZ-OS] WARNING: cannot set up worker #{} ({:?}); continuing with {} of {} worker(s)",
                    w,
                    e,
                    w,
                    worker_count
                );
                worker_count = w;
                break;
            }
        }
    }

    // Publish the CPU state and watchdog settings every core needs.
    FUZZ_SHARED.guest_xcr0.store(xcr0, Ordering::Release);
    FUZZ_SHARED.guest_tsc_aux.store(hdr.tsc_aux, Ordering::Release);
    FUZZ_SHARED
        .lapic_va
        .store(phys_mem_offset.as_u64() + topo.lapic_base, Ordering::Release);
    unsafe {
        // Firmware may leave the legacy PIC unmasked. Nothing here uses it.
        x86_64::instructions::port::Port::<u8>::new(0x21).write(0xFF);
        x86_64::instructions::port::Port::<u8>::new(0xA1).write(0xFF);
    }
    prepare_lapic();
    FUZZ_SHARED
        .watchdog_ticks
        .store(calibrate_watchdog() as u64, Ordering::Release);

    // Execution stops at an address only if something there causes an exit, so plant
    // an `int3` in golden RAM before any core runs.
    let plant = |rip: u64| {
        let npt_root = bsp_npt_root();
        let mem = OffsetOnlyPhysMemory { phys_mem_offset };
        let hpa = translate_gva_to_gpa(&mem, hdr.cr3, Some(npt_root), rip)
            .and_then(|gpa| translate_gpa_to_hpa(&mem, Some(npt_root), gpa))
            .filter(|hpa| hpa.as_u64() & !0xFFF != zero_frame.as_u64() && rip != hdr.rip);
        if let Some(hpa) = hpa {
            // SAFETY: no guest runs yet, so nothing else uses this frame of golden RAM.
            unsafe { mem.phys_to_virt(hpa).as_mut_ptr::<u8>().write_volatile(0xCC) };
        }
        hpa.is_some()
    };
    if hdr.stop_rip != 0 && !plant(hdr.stop_rip) {
        fuzz_println!(
            "[FUZZ-OS] stop_rip {:#x} is not in the snapshot or equals the entry RIP; cannot fuzz",
            hdr.stop_rip
        );
        crate::hlt_loop();
    }
    let fatal_table = snap.extra().get(RecordKind::FatalAddresses).unwrap_or_default();
    let mut fatal = [None; MAX_FATAL];
    for (slot, address) in fatal.iter_mut().zip(FatalAddress::decode(fatal_table)) {
        if plant(address.rip) {
            *slot = Some(address);
        } else {
            fuzz_println!(
                "[FUZZ-OS] WARNING: the snapshot lacks {}@{:#x}, so the fuzzer cannot see that failure",
                address.kind.name(),
                address.rip
            );
        }
    }
    let report_buffer = snap.extra().get(RecordKind::ReportBuffer).and_then(|data| {
        let (va, size) = data.split_first_chunk::<8>()?;
        let size = u64::from_le_bytes(size.try_into().ok()?);
        Some((u64::from_le_bytes(*va), size as usize))
    });
    crate::serial_print!("[FUZZ-OS] Fatal addresses:");
    for address in fatal.iter().flatten() {
        crate::serial_print!(" {}@{:#x}", address.kind.name(), address.rip);
    }
    serial_println!("{}", if fatal[0].is_none() { " none" } else { "" });
    fuzz_println!(
        "[FUZZ-OS] Exceptions {}",
        if pass_exceptions { "go to the guest OS" } else { "count as crashes" }
    );
    let coverage = if config.get(RecordKind::NoCoverage).is_some() {
        Err("you turned it off")
    } else if let Some(map) = snap.extra().get(RecordKind::CoverageMap) {
        find_coverage_map(map, bsp_npt_root(), hdr.cr3, phys_mem_offset)
            .ok_or("the snapshot lacks a page of the target's coverage map")
    } else {
        Err("the target has no coverage map")
    };
    fuzz_println!(
        "[FUZZ-OS] Corpus: {} input(s), {} dictionary token(s). Coverage feedback: {}",
        seeds,
        tokens.len(),
        coverage.err().unwrap_or("on")
    );
    for w in 0..worker_count {
        // SAFETY: `w` has a worker, and no other core runs yet.
        unsafe {
            let worker = &mut *(FUZZ_SHARED.worker_ptrs[w].load(Ordering::Acquire)
                as *mut FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>);
            worker.fatal = fatal;
            worker.report_buffer = report_buffer;
            worker.pass_exceptions = pass_exceptions;
            (worker.seeds, worker.tokens, worker.coverage) = (seeds, tokens, coverage.ok());
            worker.mutator.share_seeds(w, worker_count);
        }
    }
    let (golden_hash, _) = checksum_golden(golden_segments, phys_mem_offset);

    // 4. Wake bare-metal APs via ap_trampoline.rs + INIT-SIPI-SIPI.
    FUZZ_SHARED.workers_online.store(1, Ordering::Release);
    if let Some((ap_cr3, host_tables)) = ap_boot.filter(|_| worker_count > 1) {
        let tramp = tramp_pa.unwrap();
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
    bsp_worker.use_xsave = prepare_worker_core();
    bsp_worker.ack_host_interrupt = Some(ack_host_interrupt);

    let mut bsp_mem = OffsetOnlyPhysMemory { phys_mem_offset };
    if let Some(input) = replay_input {
        let runs = config.get_u32(RecordKind::ReplayRuns).unwrap_or(1);
        replay(bsp_worker, &mut bsp_mem, input, runs, full_ram);
    }

    let start_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    FUZZ_SHARED.go_signal.store(true, Ordering::Release);

    let bsp_tel = &FUZZ_SHARED.telemetry[0];
    let mut report_idx = 0u64;
    let mut corpus_shown = seeds;
    let snapshot = config.get(RecordKind::SnapshotName).unwrap_or_default();
    let own_address = match &source {
        SnapshotSource::Preloaded(manifest) => manifest.own_address,
        SnapshotSource::Ramdisk(_) => [0; 4],
    };
    let mut reporter = Reporter {
        link: start_uplink(&config, own_address, frame_allocator, phys_mem_offset),
        snapshot: core::str::from_utf8(snapshot).unwrap_or_default(),
        waiting: VecDeque::new(),
        corpus,
        full_ram,
        stats_sent: None,
    };
    let mut gaps_seen: Vec<(GapKind, u64)> = Vec::with_capacity(MAX_GAPS);
    let mut crashes_seen: Vec<(Option<u8>, u64)> = Vec::with_capacity(MAX_CRASHES * worker_count);
    let mut crash_table_full = false;

    loop {
        // Bound each batch by time too, so slow targets still produce reports.
        let batch_start = unsafe { core::arch::x86_64::_rdtsc() };
        for _ in 0..256 {
            let _ = unsafe { bsp_worker.run_one_iteration(&mut bsp_mem) };
            let now = unsafe { core::arch::x86_64::_rdtsc() };
            reporter.poll(now);
            if now.wrapping_sub(batch_start) > 4_000_000_000 {
                break;
            }
        }
        sync_telemetry(bsp_worker, bsp_tel);

        // Report each distinct crash and gap once, whichever core finds it first.
        for w in 0..worker_count {
            let wp = FUZZ_SHARED.worker_ptrs[w].load(Ordering::Acquire)
                as *const FuzzWorker<WORKER_MAX_DIRTY, WORKER_POOL_CAP>;
            // SAFETY: both tables live as long as the worker and use only atomics.
            let (crashes, gaps) = unsafe {
                (
                    &*core::ptr::addr_of!((*wp).crashes),
                    &*core::ptr::addr_of!((*wp).gaps),
                )
            };
            for (i, (c, input, report)) in crashes.iter().enumerate() {
                if !crashes_seen.contains(&c.key()) {
                    crashes_seen.push(c.key());
                    fuzz_println!(
                        "[CRASH] Worker #{} (iter #{}) {}",
                        w,
                        c.iteration,
                        c
                    );
                    // The screen has no room for these.
                    let _ = write_crash_details(&mut Serial, &c, input, report);
                    reporter.add(Finding::Crash { worker: w as u8, index: i as u8 });
                }
                if i + 1 == MAX_CRASHES && !crash_table_full {
                    crash_table_full = true;
                    fuzz_println!(
                        "[CRASH] worker #{} remembers {} distinct crashes and no more; new ones count in the totals only",
                        w,
                        MAX_CRASHES
                    );
                }
            }
            for (i, (kind, detail, rip, _, input)) in gaps.iter().enumerate() {
                if gaps_seen.len() < MAX_GAPS && !gaps_seen.contains(&(kind, detail)) {
                    gaps_seen.push((kind, detail));
                    print_gap(kind, detail, rip, Some(input), full_ram);
                    reporter.add(Finding::Gap { worker: w as u8, index: i as u8 });
                    if gaps_seen.len() == MAX_GAPS {
                        fuzz_println!("[GAP] further gaps count in the totals only");
                    }
                }
            }
        }

        // The host keeps these for later sessions. The screen has no room for them.
        while let Some(input) = corpus.get(corpus_shown) {
            serial_println!("[CORPUS] input {}", input);
            reporter.add(Finding::Input { index: corpus_shown as u16 });
            corpus_shown += 1;
            if corpus_shown == MAX_CORPUS {
                fuzz_println!("[CORPUS] {} inputs, the most that fit; new code still counts", MAX_CORPUS);
            }
        }

        report_idx += 1;
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let print_stats = report_idx <= 5 || report_idx % 20 == 0;
        let send_stats = reporter.stats_due(now);
        if print_stats || send_stats {
            let mut total_execs = 0u64;
            let mut total_crashes = 0u64;
            let mut crash_cores = 0usize;
            let mut total_cow = 0u64;
            let mut total_os_faults = 0u64;
            let mut total_io = 0u64;
            let mut total_mmio = 0u64;
            let mut total_to = 0u64;
            let mut total_dirty = 0u64;
            let mut total_done = 0u64;
            let mut total_idle = 0u64;
            let mut total_exit_limit = 0u64;
            let mut total_unsupported = 0u64;
            let mut total_inject = 0u64;
            let mut total_reset = 0u64;

            for w in 0..worker_count {
                let t = &FUZZ_SHARED.telemetry[w];
                total_execs += t.executions.load(Ordering::Relaxed);
                let crashes = t.crashes.load(Ordering::Relaxed);
                total_crashes += crashes;
                crash_cores += usize::from(crashes > 0);
                total_cow += t.cow_faults.load(Ordering::Relaxed);
                total_os_faults += t.os_faults.load(Ordering::Relaxed);
                total_io += t.io_bailouts.load(Ordering::Relaxed);
                total_mmio += t.mmio_bailouts.load(Ordering::Relaxed);
                total_to += t.timeouts.load(Ordering::Relaxed);
                total_done += t.completions.load(Ordering::Relaxed);
                total_idle += t.idle.load(Ordering::Relaxed);
                total_exit_limit += t.exit_limit.load(Ordering::Relaxed);
                total_dirty += t.dirty_limit.load(Ordering::Relaxed);
                total_unsupported += t.unsupported.load(Ordering::Relaxed);
                total_inject += t.injection_failures.load(Ordering::Relaxed);
                total_reset += t.reset_failures.load(Ordering::Relaxed);
            }

            let elapsed_cycles = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start_tsc);
            let cyc_per_exec = if total_execs > 0 {
                elapsed_cycles / total_execs
            } else {
                0
            };

            let stats = format!(
                "[FUZZ-STATS] workers={}/{} execs={} ({} cyc/exec) crashes={} cow={} io_bail={} mmio_bail={} timeouts={} dirty_limit={} unsupported={} inject_fail={} reset_fail={} completed={} crash_cores={}/{} idle={} exit_limit={} os_faults={} covered={} corpus={}",
                online,
                worker_count,
                total_execs,
                cyc_per_exec,
                total_crashes,
                total_cow,
                total_io,
                total_mmio,
                total_to,
                total_dirty,
                total_unsupported,
                total_inject,
                total_reset,
                total_done,
                crash_cores,
                worker_count,
                total_idle,
                total_exit_limit,
                total_os_faults,
                feedback.covered(),
                corpus.len()
            );
            if send_stats {
                reporter.send_stats(now, &stats);
            }
            if !print_stats {
                continue;
            }
            fuzz_println!("{}", stats);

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

            if report_idx == 5 || report_idx % 100 == 0 {
                let (hash, pages) = checksum_golden(golden_segments, phys_mem_offset);
                // The reset keeps busy pages writable on purpose, but with golden content.
                let engine = &bsp_worker.snapshot;
                let writable = count_writable_leaves(&bsp_mem, bsp_worker.npt_root)
                    - engine.dirty_count()
                    + engine.stale_pages(&bsp_mem);
                fuzz_println!(
                    "[FUZZ-AUDIT] golden RAM {} ({} pages checked), writable pages after reset={}",
                    if hash == golden_hash { "intact" } else { "CORRUPTED" },
                    pages,
                    writable
                );
            }
        }
    }
}
