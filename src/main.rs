#![no_std]
#![no_main]
#![allow(static_mut_refs)]

extern crate alloc;

use kernel::{println, serial_println as sprintln};
use bootloader_api::{entry_point, 
    info::BootInfo, 
    config::{ BootloaderConfig, Mapping }
};
use core::panic::PanicInfo;

use kernel::BOOT_INFO;

use x86_64::VirtAddr;

use alloc::vec;
use kernel::task::executor::Executor;
use kernel::task::keyboard;
use kernel::task::Task;

pub static BOOTLOADER_CONFIG: BootloaderConfig = {
    let mut config = BootloaderConfig::new_default();
    config.kernel_stack_size = 512 * 1024;
    config.mappings.physical_memory = Some(Mapping::FixedAddress(0x180_0000_0000));
    config
};

entry_point!(kernel_main, config = &BOOTLOADER_CONFIG);

fn kernel_main(boot_info: &'static mut BootInfo) -> ! {
    use kernel::allocator;
    use kernel::memory::{self, BootInfoFrameAllocator};

    let is_fuzz_mode = kernel::fuzz_os::has_static_snapshot(boot_info);
    unsafe { BOOT_INFO = Some(boot_info) };

    if is_fuzz_mode {
        // Architecture B: dedicated bare-metal static-snapshot fuzzing OS.
        // Skip legacy 8259 PIC/PIT/PS2 setup so zero external host IRQs fire.
        kernel::init_hypervisor_only();
    } else {
        sprintln!("!!!!!!!!! KERNEL STARTED !!!!!!!!");
        sprintln!(
            "Memory starts at: {:#x?}",
            unsafe { BOOT_INFO.as_deref_mut().unwrap() }
                .memory_regions
                .as_ref()
        );
        kernel::init();
    }

    let boot_info = unsafe { BOOT_INFO.as_deref_mut().unwrap() };
    let phys_mem_offset = VirtAddr::new(
        *boot_info
            .physical_memory_offset
            .as_ref()
            .expect("physical_memory_offset not provided"),
    );

    let mut mapper = unsafe { memory::init(phys_mem_offset) };
    let mut frame_allocator = unsafe { BootInfoFrameAllocator::init(&boot_info.memory_regions) };

    // Reserve one <1 MiB frame before heap init for bare-metal AP SIPI bring-up.
    let tramp_pa = if is_fuzz_mode {
        frame_allocator
            .allocate_frame_below(0x0009_F000)
            .map(|f| f.start_address())
    } else {
        None
    };

    allocator::init_heap(&mut mapper, &mut frame_allocator).expect("heap initialization failed");

    if is_fuzz_mode {
        kernel::fuzz_os::run_bare_metal_fuzzer(
            boot_info,
            &mut frame_allocator,
            phys_mem_offset,
            tramp_pa,
        );
    }

    println!("Physical memory offset: {:#x}", phys_mem_offset);
    println!("Kernel address: {:#x}", boot_info.kernel_addr);
    println!(
        "Kernel end address: {:#x}",
        boot_info.kernel_addr + boot_info.kernel_len
    );
    println!("Kernel image offset: {:#x}", boot_info.kernel_image_offset);

    let v = vec![1, 2, 3];
    println!("vec at {:p}", v.as_ptr());
    for n in v {
        println!("vec value: {}", n);
    }

    // == TRANSITION TO RUNNING GUEST VIA AMD-V ==
    match kernel::svm::run_guest_demo(&mut frame_allocator, phys_mem_offset) {
        Ok(_summary) => {
            println!("Hypervisor guest demo finished successfully.");
            sprintln!("Hypervisor guest demo finished successfully.");
        }
        Err(err) => {
            println!("Hypervisor guest demo failed: {:?}", err);
            sprintln!("Hypervisor guest demo failed: {:?}", err);
        }
    }

    match kernel::svm::run_snapshot_fuzz_demo(&mut frame_allocator, phys_mem_offset) {
        Ok(_stats) => {
            println!("Hypervisor snapshot fuzzing demo finished successfully.");
            sprintln!("Hypervisor snapshot fuzzing demo finished successfully.");
        }
        Err(err) => {
            println!("Hypervisor snapshot fuzzing demo failed: {:?}", err);
            sprintln!("Hypervisor snapshot fuzzing demo failed: {:?}", err);
        }
    }

    let mut executor = Executor::new();
    executor.spawn(Task::new(example_task()));
    executor.spawn(Task::new(keyboard::print_keypresses()));
    executor.run();

    #[allow(unused)]
    loop {}
}

/// Approximate CPU frequency in Hz.
/// ⚠️ Replace this with the actual frequency of your target machine or calibrate dynamically.
const CPU_FREQUENCY_HZ: u64 = 3_000_000_000; // 3.0 GHz

/// Sleep for `ms` milliseconds using a busy loop on the TSC.
pub fn sleep_ms(ms: u64) {
    use core::arch::x86_64::_rdtsc;

    // Convert ms to CPU cycles
    let cycles_to_wait = (CPU_FREQUENCY_HZ / 1_000) * ms;
    let start = unsafe { _rdtsc() };

    while unsafe { _rdtsc() } - start < cycles_to_wait {
        // Hint to CPU to reduce power usage while spinning
        core::hint::spin_loop();
    }
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    kernel::serial_println!("{}", _info);
    kernel::hlt_loop()
}

#[cfg(test)]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    kernel::test_panic_handler(_info)
}

async fn async_number() -> u32 {
    42
}

async fn example_task() {
    let number = async_number().await;
    println!("async number: {}", number);
}