//! Kernel integration for the AMD-V hypervisor and guest demonstration.

use core::arch::global_asm;
use core::mem::offset_of;

use hypervisor::svm::{
    Hypervisor, SvmError, Vm, VmExitAction, VmExitInfo, VmRunSummary,
    vmcb::exit_code,
};
use hypervisor::utils::PhysMemory;
use x86_64::{
    PhysAddr, VirtAddr,
    structures::paging::{FrameAllocator, Size4KiB},
};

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

/// Bridges the kernel's `BootInfoFrameAllocator` and direct physical memory
/// mapping into the `hypervisor::utils::PhysMemory` trait.
pub struct KernelPhysMemory<'a, F: FrameAllocator<Size4KiB>> {
    frame_allocator: &'a mut F,
    phys_mem_offset: VirtAddr,
}

impl<'a, F: FrameAllocator<Size4KiB>> KernelPhysMemory<'a, F> {
    pub fn new(frame_allocator: &'a mut F, phys_mem_offset: VirtAddr) -> Self {
        Self {
            frame_allocator,
            phys_mem_offset,
        }
    }
}

impl<F: FrameAllocator<Size4KiB>> PhysMemory for KernelPhysMemory<'_, F> {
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
                // SAFETY: `CPUID` is supported on all x86-64 processors.
                let res = unsafe { core::arch::x86_64::__cpuid_count(leaf, subleaf) };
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
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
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
