//! Kernel integration for the AMD-V hypervisor and guest demonstration.

use core::arch::global_asm;
use core::mem::offset_of;

use hypervisor::svm::{
    Hypervisor, SvmError, Vm, VmExitAction, VmExitInfo, VmRunSummary,
    passthrough::{
        CpuidFilter, MsrExitResult, handle_efer_msr_exit, handle_passthrough_cpuid,
        init_efer_shadow_msrpm,
    },
    snapshot::{
        HYPERCALL_MAGIC, HYPERCALL_PING_REPLY, SnapshotEngine, SnapshotStats, decode_hypercall,
        hypercall,
    },
    vmcb::{Iopm, MSR_EFER, Msrpm, exit_code, intercept1},
};
use hypervisor::utils::{PhysMemory, ScratchFramePool, phys_as_mut};
use x86_64::{
    PhysAddr, VirtAddr,
    structures::paging::{FrameAllocator, PhysFrame, Size4KiB},
};

use crate::memory::BootInfoFrameAllocator;
use crate::{println, serial_println};

/// Print a formatted line to both the framebuffer and the serial console.
macro_rules! both_println {
    () => {
        println!();
        serial_println!();
    };
    ($($arg:tt)*) => {
        println!($($arg)*);
        serial_println!($($arg)*);
    };
}

/// Bridges the kernel's free-capable `BootInfoFrameAllocator` and direct
/// physical memory mapping into `hypervisor::utils::PhysMemory`.
pub struct KernelPhysMemory<'a> {
    frame_allocator: &'a mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
}

impl<'a> KernelPhysMemory<'a> {
    pub fn new(frame_allocator: &'a mut BootInfoFrameAllocator, phys_mem_offset: VirtAddr) -> Self {
        Self {
            frame_allocator,
            phys_mem_offset,
        }
    }
}

impl PhysMemory for KernelPhysMemory<'_> {
    fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr> {
        let frame = self.frame_allocator.allocate_frame()?;
        let phys = frame.start_address();
        let virt = self.phys_to_virt(phys);
        // SAFETY: `allocate_frame` returned an unused frame, and `phys_mem_offset` maps all physical memory.
        unsafe {
            core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, 4096);
        }
        Some(phys)
    }

    fn deallocate_frame(&mut self, phys: PhysAddr) {
        let frame = PhysFrame::<Size4KiB>::containing_address(phys);
        unsafe {
            self.frame_allocator.free_frame(frame);
        }
    }

    fn allocate_contiguous_zeroed_frames(&mut self, count: usize) -> Option<PhysAddr> {
        let base_frame = self.frame_allocator.allocate_contiguous_frames(count)?;
        let phys = base_frame.start_address();
        let virt = self.phys_to_virt(phys);
        unsafe {
            core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, count * 4096);
        }
        Some(phys)
    }

    fn phys_to_virt(&self, phys: PhysAddr) -> VirtAddr {
        self.phys_mem_offset + phys.as_u64()
    }
}

/// Hypervisor CPUID vendor leaf intercepted from the guest.
const HYPERVISOR_CPUID_LEAF: u32 = 0x4000_0000;
/// Expected 12-byte vendor signature returned by our CPUID handler.
const HYPERVISOR_VENDOR_BYTES: [u8; 12] = *b"BlogHvVMAMD!";
/// Hypercall number for adding two 64-bit guest registers (`rdi + rsi`).
const HYPERCALL_ADD: u64 = 1;

const EXPECTED_PRE_EXIT_CHECKPOINT: u64 = 0x1111_2222_3333_4444;
const EXPECTED_HYPERCALL_RESULT: u64 = 42;
const EXPECTED_FINAL_RESULT: u64 = 142;
const EXPECTED_COMPLETION_MAGIC: u64 = 0xCAFE_BABE_DEAD_BEEF;

/// Shared guest data page layout mapped at `GUEST_DATA_VADDR` (`0x2000`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GuestData {
    pub pre_exit_checkpoint: u64, // 0x00
    pub cpuid_leaf: u32,          // 0x08
    pub cpuid_vendor: [u8; 12],   // 0x0C
    pub hypercall_result: u64,    // 0x18
    pub final_result: u64,        // 0x20
    pub completion_magic: u64,    // 0x28
}

const _: () = {
    assert!(offset_of!(GuestData, pre_exit_checkpoint) == 0x00);
    assert!(offset_of!(GuestData, cpuid_leaf) == 0x08);
    assert!(offset_of!(GuestData, cpuid_vendor) == 0x0C);
    assert!(offset_of!(GuestData, hypercall_result) == 0x18);
    assert!(offset_of!(GuestData, final_result) == 0x20);
    assert!(offset_of!(GuestData, completion_magic) == 0x28);
};

// Position-independent 64-bit guest program that the kernel copies into the
// isolated guest code page at virtual address `0x1000`.
global_asm!(
    r#"
.global guest_demo_code_start
.global guest_demo_code_end
guest_demo_code_start:
    // r12 points to the guest data page at GUEST_DATA_VADDR (0x2000).
    mov r12, 0x2000

    // 1. Pre-exit work: verify guest stack and write an initial checkpoint.
    mov rax, 0x1111222233334444
    push rax
    pop rbx
    mov [r12 + 0x00], rbx

    // 2. Trigger VM-Exit #1: CPUID on hypervisor leaf 0x40000000.
    mov eax, 0x40000000
    xor ecx, ecx
    cpuid

    // Back in the guest after CPUID handling: record hypervisor-provided registers.
    mov [r12 + 0x08], eax
    mov [r12 + 0x0C], ebx
    mov [r12 + 0x10], ecx
    mov [r12 + 0x14], edx

    // 3. Trigger VM-Exit #2: VMMCALL hypercall #1 (rdi + rsi -> rax).
    mov rax, 1
    mov rdi, 17
    mov rsi, 25
    vmmcall

    // Back in the guest after VMMCALL handling: store result, continue executing,
    // compute final value, and record completion magic.
    mov [r12 + 0x18], rax
    add rax, 100
    mov [r12 + 0x20], rax
    mov rcx, 0xCAFEBABEDEADBEEF
    mov [r12 + 0x28], rcx

    // 4. Signal guest completion via HLT (triggers final VM-Exit).
    hlt
guest_demo_code_end:
"#
);

extern "C" {
    static guest_demo_code_start: u8;
    static guest_demo_code_end: u8;
}

/// Return the assembled machine code bytes for the demo guest.
fn guest_demo_code() -> &'static [u8] {
    unsafe {
        let start = &guest_demo_code_start as *const u8;
        let end = &guest_demo_code_end as *const u8;
        let len = end.offset_from(start) as usize;
        core::slice::from_raw_parts(start, len)
    }
}

/// Handle a single guest VM-Exit for the demo guest.
fn handle_vm_exit<M: PhysMemory>(
    vm: &mut Vm,
    hv: &Hypervisor,
    mem: &M,
    exit: VmExitInfo,
) -> Result<VmExitAction, SvmError> {
    match exit.exit_code {
        exit_code::CPUID => {
            let leaf = exit.rax as u32;
            let subleaf = vm.regs().rcx as u32;
            both_println!(
                "  [VM-Exit] CPUID at RIP={:#x} (leaf={:#x}, subleaf={:#x})",
                exit.rip,
                leaf,
                subleaf
            );

            if leaf == HYPERVISOR_CPUID_LEAF {
                let ebx = u32::from_le_bytes(HYPERVISOR_VENDOR_BYTES[0..4].try_into().unwrap());
                let ecx = u32::from_le_bytes(HYPERVISOR_VENDOR_BYTES[4..8].try_into().unwrap());
                let edx = u32::from_le_bytes(HYPERVISOR_VENDOR_BYTES[8..12].try_into().unwrap());

                vm.vmcb_mut(mem).save.rax = HYPERVISOR_CPUID_LEAF as u64;
                let regs = vm.regs_mut();
                regs.rbx = ebx as u64;
                regs.rcx = ecx as u64;
                regs.rdx = edx as u64;
                both_println!(
                    "            Handled CPUID: returning vendor \"BlogHvVMAMD!\" and resuming guest."
                );
            } else {
                let res = core::arch::x86_64::__cpuid_count(leaf, subleaf);
                vm.vmcb_mut(mem).save.rax = res.eax as u64;
                let regs = vm.regs_mut();
                regs.rbx = res.ebx as u64;
                regs.rcx = res.ecx as u64;
                regs.rdx = res.edx as u64;
            }

            // `CPUID` (`0F A2`) is 2 bytes long.
            vm.advance_rip(hv, mem, 2);
            Ok(VmExitAction::Continue)
        }

        exit_code::VMMCALL => {
            let call_num = exit.rax;
            let arg0 = vm.regs().rdi;
            let arg1 = vm.regs().rsi;
            both_println!(
                "  [VM-Exit] VMMCALL at RIP={:#x} (call={}, arg0={}, arg1={})",
                exit.rip,
                call_num,
                arg0,
                arg1
            );

            let result = match call_num {
                HYPERCALL_ADD => arg0.wrapping_add(arg1),
                _ => u64::MAX,
            };

            vm.vmcb_mut(mem).save.rax = result;
            both_println!(
                "            Handled VMMCALL: returning RAX={} and resuming guest.",
                result
            );

            // `VMMCALL` (`0F 01 D9`) is 3 bytes long.
            vm.advance_rip(hv, mem, 3);
            Ok(VmExitAction::Continue)
        }

        exit_code::HLT => {
            both_println!(
                "  [VM-Exit] HLT at RIP={:#x} (guest reached completion)",
                exit.rip
            );
            // `HLT` (`F4`) is 1 byte long.
            vm.advance_rip(hv, mem, 1);
            Ok(VmExitAction::Halt)
        }

        other => {
            both_println!(
                "  [VM-Exit] UNEXPECTED code={:#x} info1={:#x} info2={:#x} rip={:#x}",
                other,
                exit.exit_info_1,
                exit.exit_info_2,
                exit.rip
            );
            Err(SvmError::UnexpectedVmExit {
                exit_code: other,
                exit_info_1: exit.exit_info_1,
                exit_info_2: exit.exit_info_2,
                rip: exit.rip,
            })
        }
    }
}

/// Initialize AMD-V, create a VM, load the target guest instructions, run the
/// guest through its VM-Exits until completion, and verify all guest results.
pub fn run_guest_demo(
    frame_allocator: &mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
) -> Result<VmRunSummary, SvmError> {
    let mut mem = KernelPhysMemory::new(frame_allocator, phys_mem_offset);

    both_println!("== AMD-V HYPERVISOR INITIALIZATION ==");
    let mut hv = Hypervisor::new(&mut mem)?;
    let caps = hv.capabilities();
    both_println!(
        "SVM enabled: rev={}, NASID={}, NPT={}, NRIPS={}",
        caps.revision,
        caps.nasid,
        caps.npt,
        caps.nrip_save
    );
    both_println!(
        "HSAVE PA={:#x}, Host VMCB PA={:#x}",
        hv.hsave_pa().as_u64(),
        hv.host_vmcb_pa().as_u64()
    );

    both_println!("Creating VM and guest memory...");
    let mut vm = hv.create_vm(&mut mem)?;
    both_println!(
        "VM created: ASID={}, VMCB PA={:#x}, Guest CR3={:#x}, NPT CR3={:#x?}",
        vm.asid(),
        vm.guest_vmcb_pa().as_u64(),
        vm.guest_pml4_pa().as_u64(),
        vm.npt_pml4_pa().map(|p| p.as_u64())
    );

    let code = guest_demo_code();
    vm.load_code(&mem, code)?;
    both_println!(
        "Loaded {} bytes of guest code at PA={:#x} (guest VA={:#x}).",
        code.len(),
        vm.code_pa().as_u64(),
        hypervisor::svm::GUEST_CODE_VADDR
    );

    both_println!("Launching guest via VMRUN...");
    let summary = vm.run(&hv, &mem, 64, handle_vm_exit)?;

    // Inspect the guest data page to verify execution before, between, and after VM-Exits.
    let guest_data = unsafe { *(vm.data_page(&mem).as_ptr() as *const GuestData) };
    let vendor_str = core::str::from_utf8(&guest_data.cpuid_vendor).unwrap_or("<invalid utf8>");

    both_println!("== GUEST EXECUTION COMPLETE ==");
    both_println!(
        "Summary: handled_exits={}, host_intr_exits={}, final_RIP={:#x}, final_RAX={}",
        summary.handled_exits,
        summary.host_intr_exits,
        summary.final_rip,
        summary.final_rax
    );
    both_println!(
        "GuestData: checkpoint={:#x}, cpuid_leaf={:#x}, vendor=\"{}\", hypercall={}, final={}, magic={:#x}",
        guest_data.pre_exit_checkpoint,
        guest_data.cpuid_leaf,
        vendor_str,
        guest_data.hypercall_result,
        guest_data.final_result,
        guest_data.completion_magic
    );

    assert_eq!(
        guest_data.pre_exit_checkpoint, EXPECTED_PRE_EXIT_CHECKPOINT,
        "Guest failed to write pre-exit checkpoint"
    );
    assert_eq!(
        guest_data.cpuid_leaf, HYPERVISOR_CPUID_LEAF,
        "Guest did not observe handled CPUID leaf"
    );
    assert_eq!(
        guest_data.cpuid_vendor, HYPERVISOR_VENDOR_BYTES,
        "Guest did not observe handled CPUID vendor string"
    );
    assert_eq!(
        guest_data.hypercall_result, EXPECTED_HYPERCALL_RESULT,
        "Guest did not observe handled VMMCALL return value"
    );
    assert_eq!(
        guest_data.final_result, EXPECTED_FINAL_RESULT,
        "Guest did not compute expected post-exit result"
    );
    assert_eq!(
        guest_data.completion_magic, EXPECTED_COMPLETION_MAGIC,
        "Guest did not reach completion before HLT"
    );
    assert_eq!(
        summary.handled_exits, 3,
        "Expected 3 guest VM-Exits (CPUID, VMMCALL, HLT)"
    );

    both_println!("ALL GUEST VERIFICATION CHECKS PASSED!");
    Ok(summary)
}

const SNAPSHOT_GOLDEN_LO: u64 = 0x1122_3344_5566_7788;
const SNAPSHOT_GOLDEN_HI: u64 = 0x99AA_BBCC_DDEE_FF00;
const SNAPSHOT_FUZZ_TARGET_GVA: u64 = hypervisor::svm::GUEST_DATA_VADDR + 0x100;
const SNAPSHOT_ITERATIONS: u64 = 5;

global_asm!(
    r#"
.global guest_snapshot_code_start
.global guest_snapshot_code_end
guest_snapshot_code_start:
    mov r12, 0x2000

    // 1. Test MSRPM RDMSR IA32_EFER (0xC0000080): SVME (bit 12) must be hidden.
    mov ecx, 0xC0000080
    rdmsr
    shl rdx, 32
    or rax, rdx
    mov [r12 + 0x20], rax

    // 2. Test MSRPM WRMSR IA32_EFER with SVME=0 (SCE|LME|LMA|NXE = 0xD01).
    mov ecx, 0xC0000080
    mov eax, 0x00000D01
    xor edx, edx
    wrmsr

    // 3. Test filtered CPUID Fn8000_0001: ECX[2] (SVM) must be masked to 0.
    mov eax, 0x80000001
    xor ecx, ecx
    cpuid
    mov [r12 + 0x28], ecx

    // 4. Write golden memory pattern + load 128-bit golden vector into XMM0.
    mov rax, 0x1122334455667788
    mov rbx, 0x99AABBCCDDEEFF00
    mov [r12 + 0x00], rax
    mov [r12 + 0x08], rbx
    movdqu xmm0, [r12 + 0x00]

    // 5. Trigger HC_SNAPSHOT_CAPTURE (RAX = 0x424C4F4748560002).
    //    Returns RAX = 0 on initial capture, RAX = 1..5 on each restore.
    mov rax, 0x424C4F4748560002
    vmmcall

    // --- SNAPSHOT RESUME POINT ---
    // Verify golden RAM and XMM0 match original values before mutating.
    mov r8, [r12 + 0x00]
    mov r9, 0x1122334455667788
    cmp r8, r9
    jne .Lsnap_corrupt
    movq r10, xmm0
    cmp r10, r9
    jne .Lsnap_corrupt

    // Read mutated fuzz input byte injected at GUEST_DATA_VADDR + 0x100.
    movzx rdi, byte ptr [r12 + 0x100]
    mov rsi, rax

    // If this is the final restore (RAX == 5), stop cleanly via HLT.
    cmp rax, 5
    jae .Lsnap_done

    // Intentionally corrupt golden data page (triggers hardware #NPF CoW) and XMM0.
    mov r11, 0xDEADDEADDEADDEAD
    mov [r12 + 0x00], r11
    pxor xmm0, xmm0

    // On iteration 3, attempt forbidden port I/O to prove IOIO_PROT fuzz bailout!
    cmp rax, 3
    je .Lsnap_io_bailout

    // Otherwise request HC_SNAPSHOT_RESTORE (RAX = 0x424C4F4748560003).
    mov rax, 0x424C4F4748560003
    vmmcall

.Lsnap_io_bailout:
    mov dx, 0x0080
    mov al, 0x55
    out dx, al
    hlt

.Lsnap_corrupt:
    mov rax, 0xBAD0BAD0BAD0BAD0
    hlt

.Lsnap_done:
    mov rax, 0x5AA55AA55AA55AA5
    hlt
guest_snapshot_code_end:
"#
);

extern "C" {
    static guest_snapshot_code_start: u8;
    static guest_snapshot_code_end: u8;
}

fn guest_snapshot_code() -> &'static [u8] {
    unsafe {
        let start = &guest_snapshot_code_start as *const u8;
        let end = &guest_snapshot_code_end as *const u8;
        let len = end.offset_from(start) as usize;
        core::slice::from_raw_parts(start, len)
    }
}

/// Enable host `CR4.OSFXSR` and clear `CR0.EM`/`CR0.TS` so `fxsave64`/`fxrstor64`
/// operate safely during AMD-V world switches.
fn ensure_host_fxsr_enabled() {
    use x86_64::registers::control::{Cr0, Cr0Flags, Cr4, Cr4Flags};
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

/// Prove live AMD-V NPT Copy-on-Write snapshotting, `MSRPM` `EFER.SVME`
/// shadowing, filtered `CPUID`, `FXSAVE` `XMM0` restoration, fuzz input
/// injection, and `IOIO_PROT` hardware I/O bailout under real VMRUN execution.
pub fn run_snapshot_fuzz_demo(
    frame_allocator: &mut BootInfoFrameAllocator,
    phys_mem_offset: VirtAddr,
) -> Result<SnapshotStats, SvmError> {
    let mut mem = KernelPhysMemory::new(frame_allocator, phys_mem_offset);

    both_println!("== AMD-V LIVE SNAPSHOT & FUZZING VERIFICATION ==");
    ensure_host_fxsr_enabled();

    let mut hv = Hypervisor::new(&mut mem)?;
    let caps = hv.capabilities();
    if !caps.npt {
        both_println!("Skipping live NPT snapshot demo: CPU does not advertise NPT (pass -cpu qemu64,+npt).");
        return Ok(SnapshotStats::default());
    }

    let mut vm = hv.create_vm_with_npt(&mut mem, true)?;
    let npt_root = vm.npt_pml4_pa().expect("NPT enabled");

    // Allocate 8 KiB contiguous MSRPM (shadow IA32_EFER) and 12 KiB contiguous IOPM (all-intercept).
    let msrpm_pa = mem
        .allocate_contiguous_zeroed_frames(2)
        .ok_or(SvmError::OutOfMemory)?;
    let iopm_pa = mem
        .allocate_contiguous_zeroed_frames(3)
        .ok_or(SvmError::OutOfMemory)?;
    unsafe {
        init_efer_shadow_msrpm(phys_as_mut::<Msrpm>(&mem, msrpm_pa));
        phys_as_mut::<Iopm>(&mem, iopm_pa).intercept_all();
    }

    // Configure VMCB for MSRPM shadowing + SSE enabled in guest CR4/CR0.
    {
        let vmcb = vm.vmcb_mut(&mem);
        vmcb.control.msrpm_base_pa = msrpm_pa.as_u64();
        vmcb.control.iopm_base_pa = iopm_pa.as_u64();
        vmcb.control.intercept_misc1 |= intercept1::MSR_PROT;
        vmcb.save.cr4 |= (1 << 9) | (1 << 10); // OSFXSR | OSXMMEXCPT
        vmcb.save.cr0 &= !((1 << 2) | (1 << 3)); // clear EM, TS
    }

    vm.load_code(&mem, guest_snapshot_code())?;

    // Pre-allocate 32 scratch frames for CoW snapshotting.
    let pool = ScratchFramePool::<32>::preallocate(&mut mem, 32).ok_or(SvmError::OutOfMemory)?;
    let mut snap = SnapshotEngine::<64, 32>::new(pool);

    let mut observed_inputs = [0u8; 8];
    let mut observed_count = 0usize;
    let flush_by_asid = caps.flush_by_asid;
    let cpuid_filter = CpuidFilter::default();

    let summary = vm.run_with_fpu(&hv, &mut mem, false, 256, |vm, hv, mem, exit| {
        match exit.exit_code {
            exit_code::CPUID => {
                let vmcb_ptr = vm.vmcb_mut(mem) as *mut _;
                let regs = vm.regs_mut();
                unsafe { handle_passthrough_cpuid(&mut *vmcb_ptr, regs, cpuid_filter) };
                vm.advance_rip(hv, mem, 2);
                Ok(VmExitAction::Continue)
            }

            exit_code::MSR => {
                let is_write = exit.exit_info_1 != 0;
                let vmcb_ptr = vm.vmcb_mut(mem) as *mut _;
                let regs = vm.regs_mut();
                let res = unsafe { handle_efer_msr_exit(&mut *vmcb_ptr, regs, is_write) };
                match res {
                    MsrExitResult::Handled => {
                        vm.advance_rip(hv, mem, 2);
                        Ok(VmExitAction::Continue)
                    }
                    MsrExitResult::InjectedGp => Ok(VmExitAction::Continue),
                    MsrExitResult::Unhandled(msr) => {
                        both_println!("  [Snapshot Demo] Unhandled MSR {:#x}", msr);
                        Err(SvmError::UnexpectedVmExit {
                            exit_code: exit.exit_code,
                            exit_info_1: exit.exit_info_1,
                            exit_info_2: exit.exit_info_2,
                            rip: exit.rip,
                        })
                    }
                }
            }

            exit_code::VMMCALL => {
                let op = decode_hypercall(exit.rax);
                vm.advance_rip(hv, mem, 3);
                match op {
                    Some(hypercall::PING) => {
                        vm.vmcb_mut(mem).save.rax = HYPERCALL_PING_REPLY;
                        Ok(VmExitAction::Continue)
                    }
                    Some(hypercall::SNAPSHOT_CAPTURE) => {
                        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
                        vm.vmcb_mut(mem).save.rax = 0;
                        let regs = *vm.regs();
                        let xsave_ptr = vm.guest_xsave(mem) as *const _;
                        let protected = unsafe {
                            snap.capture(
                                vm.vmcb_mut(mem),
                                &regs,
                                &*xsave_ptr,
                                npt_root,
                                mem,
                                tsc,
                                flush_by_asid,
                            )
                            .expect("snapshot capture failed")
                        };
                        snap.enable_fuzz_isolation(vm.vmcb_mut(mem), iopm_pa);
                        // Inject initial fuzz input byte 'A' (0x41)
                        let guest_cr3 = vm.vmcb(mem).save.cr3;
                        snap.inject_guest_bytes(
                            mem,
                            guest_cr3,
                            npt_root,
                            SNAPSHOT_FUZZ_TARGET_GVA,
                            &[b'A'],
                        )
                        .expect("initial fuzz injection failed");
                        both_println!(
                            "  [Snapshot] Captured live snapshot ({} NPT leaves write-protected, fuzz IOIO_PROT active)",
                            protected
                        );
                        Ok(VmExitAction::Continue)
                    }
                    Some(hypercall::SNAPSHOT_RESTORE) => {
                        let seen_byte = vm.regs().rdi as u8;
                        if observed_count < observed_inputs.len() {
                            observed_inputs[observed_count] = seen_byte;
                            observed_count += 1;
                        }
                        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
                        let vmcb_ptr = vm.vmcb_mut(mem) as *mut _;
                        let regs_ptr = vm.regs_mut() as *mut _;
                        let xsave_ptr = vm.guest_xsave_mut(mem) as *mut _;
                        let reset_num = unsafe {
                            snap.restore(
                                &mut *vmcb_ptr,
                                &mut *regs_ptr,
                                &mut *xsave_ptr,
                                npt_root,
                                mem,
                                tsc,
                                flush_by_asid,
                            )
                            .expect("snapshot restore failed")
                        };
                        let guest_cr3 = vm.vmcb(mem).save.cr3;
                        let next_byte = b'A' + (reset_num as u8);
                        snap.inject_guest_bytes(
                            mem,
                            guest_cr3,
                            npt_root,
                            SNAPSHOT_FUZZ_TARGET_GVA,
                            &[next_byte],
                        )
                        .expect("fuzz input injection failed");
                        Ok(VmExitAction::Continue)
                    }
                    _ => Err(SvmError::UnexpectedVmExit {
                        exit_code: exit.exit_code,
                        exit_info_1: exit.exit_info_1,
                        exit_info_2: exit.exit_info_2,
                        rip: exit.rip,
                    }),
                }
            }

            exit_code::NPF => {
                snap.handle_npf_cow(mem, npt_root, exit.exit_info_1, exit.exit_info_2)
                    .expect("NPT CoW fault handling failed");
                // Do NOT advance RIP: hardware retries the faulting memory write.
                Ok(VmExitAction::Continue)
            }

            exit_code::IOIO => {
                // Fuzz isolation caught forbidden guest port I/O -> record bailout and restore!
                let seen_byte = vm.regs().rdi as u8;
                if observed_count < observed_inputs.len() {
                    observed_inputs[observed_count] = seen_byte;
                    observed_count += 1;
                }
                let tsc = unsafe { core::arch::x86_64::_rdtsc() };
                let vmcb_ptr = vm.vmcb_mut(mem) as *mut _;
                let regs_ptr = vm.regs_mut() as *mut _;
                let xsave_ptr = vm.guest_xsave_mut(mem) as *mut _;
                let reset_num = unsafe {
                    snap.handle_io_bailout(
                        &mut *vmcb_ptr,
                        &mut *regs_ptr,
                        &mut *xsave_ptr,
                        npt_root,
                        mem,
                        tsc,
                        flush_by_asid,
                    )
                    .expect("IOIO bailout restore failed")
                };
                let guest_cr3 = vm.vmcb(mem).save.cr3;
                let next_byte = b'A' + (reset_num as u8);
                snap.inject_guest_bytes(
                    mem,
                    guest_cr3,
                    npt_root,
                    SNAPSHOT_FUZZ_TARGET_GVA,
                    &[next_byte],
                )
                .expect("post-bailout fuzz injection failed");
                both_println!(
                    "  [Snapshot] Caught forbidden IOIO (info1={:#x}) -> rolled back cleanly (reset #{})",
                    exit.exit_info_1,
                    reset_num
                );
                Ok(VmExitAction::Continue)
            }

            exit_code::HLT => {
                let seen_byte = vm.regs().rdi as u8;
                if observed_count < observed_inputs.len() {
                    observed_inputs[observed_count] = seen_byte;
                    observed_count += 1;
                }
                vm.advance_rip(hv, mem, 1);
                Ok(VmExitAction::Halt)
            }

            other => Err(SvmError::UnexpectedVmExit {
                exit_code: other,
                exit_info_1: exit.exit_info_1,
                exit_info_2: exit.exit_info_2,
                rip: exit.rip,
            }),
        }
    })?;

    // Inspect original golden RAM frame directly: must remain 100% UNMODIFIED!
    let golden_page = vm.data_page(&mem);
    let golden_lo = u64::from_le_bytes(golden_page[0..8].try_into().unwrap());
    let golden_hi = u64::from_le_bytes(golden_page[8..16].try_into().unwrap());
    let guest_seen_efer = u64::from_le_bytes(golden_page[0x20..0x28].try_into().unwrap());
    let guest_seen_cpuid_ecx = u32::from_le_bytes(golden_page[0x28..0x2C].try_into().unwrap());

    // Release snapshot cleanly so all scratch frames return to the pool.
    snap.release(vm.vmcb_mut(&mem), npt_root, &mem, flush_by_asid)
        .expect("snapshot release failed");

    let stats = snap.stats();
    both_println!(
        "  [Snapshot] Golden RAM: lo={:#x}, hi={:#x}, EFER(seen)={:#x}, CPUID_80000001_ECX={:#x}",
        golden_lo,
        golden_hi,
        guest_seen_efer,
        guest_seen_cpuid_ecx
    );
    both_println!(
        "  [Snapshot] Stats: resets={}, cow_faults={}, io_bailouts={}, peak_dirty={}, scratch_free={}/32, final_rax={:#x}",
        stats.resets,
        stats.cow_faults,
        stats.io_bailouts,
        stats.peak_dirty_pages,
        snap.scratch_available(),
        summary.final_rax
    );

    assert_eq!(summary.final_rax, 0x5AA5_5AA5_5AA5_5AA5, "Guest detected corrupted RAM or XMM0");
    assert_eq!(golden_lo, SNAPSHOT_GOLDEN_LO, "Golden snapshot RAM was corrupted!");
    assert_eq!(golden_hi, SNAPSHOT_GOLDEN_HI, "Golden snapshot RAM hi was corrupted!");
    assert_eq!(guest_seen_efer & (1 << 12), 0, "EFER.SVME leaked to guest RDMSR!");
    assert_eq!(guest_seen_cpuid_ecx & (1 << 2), 0, "CPUID SVM bit leaked to guest!");
    assert_eq!(stats.resets, SNAPSHOT_ITERATIONS, "Unexpected snapshot reset count");
    assert_eq!(stats.io_bailouts, 1, "Expected 1 hardware IOIO_PROT bailout");
    assert!(stats.cow_faults >= SNAPSHOT_ITERATIONS, "Expected NPT CoW faults");
    assert_eq!(snap.scratch_available(), 32, "Scratch frame pool leaked frames!");
    assert_eq!(&observed_inputs[..6], b"ABCDEF", "Mutated fuzz inputs did not reach guest in order!");

    both_println!("ALL LIVE SNAPSHOT + COW + EFER + XSAVE + IOIO BAILOUT CHECKS PASSED!");
    let _ = (HYPERCALL_MAGIC, MSR_EFER);
    Ok(stats)
}
