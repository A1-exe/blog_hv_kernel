use crate::gdt;
use crate::hlt_loop;
use crate::print;
use crate::println;
use crate::serial_println;
use lazy_static::lazy_static;
use x86_64::structures::idt::{InterruptDescriptorTable, InterruptStackFrame};

use pic8259::ChainedPics;
use spin;

pub const PIC_1_OFFSET: u8 = 32;
pub const PIC_2_OFFSET: u8 = PIC_1_OFFSET + 8;

pub static PICS: spin::Mutex<ChainedPics> =
    spin::Mutex::new(unsafe { ChainedPics::new(PIC_1_OFFSET, PIC_2_OFFSET) });

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum InterruptIndex {
    Timer = PIC_1_OFFSET,
    Keyboard,
}

impl InterruptIndex {
    fn as_u8(self) -> u8 {
        self as u8
    }
}

lazy_static! {
    static ref IDT: InterruptDescriptorTable = {
        let mut idt = InterruptDescriptorTable::new();
        // An exception without a handler would reset the machine without a message.
        x86_64::set_general_handler!(&mut idt, fatal_exception, 0..32);
        idt.breakpoint.set_handler_fn(breakpoint_handler);

        unsafe {
            idt.double_fault
                .set_handler_fn(double_fault_handler)
                .set_stack_index(gdt::DOUBLE_FAULT_IST_INDEX);
        }

        idt[InterruptIndex::Timer.as_u8()].set_handler_fn(timer_interrupt_handler);
        idt[InterruptIndex::Keyboard.as_u8()].set_handler_fn(keyboard_interrupt_handler);

        // The fuzzing OS lets its LAPIC watchdog and any stray interrupt arrive
        // only inside `fuzz_os::ack_host_interrupt`, which sends the EOI.
        idt.non_maskable_interrupt.set_handler_fn(ignored_interrupt_handler);
        for vector in (InterruptIndex::Keyboard.as_u8() + 1)..=255 {
            idt[vector].set_handler_fn(ignored_interrupt_handler);
        }

        idt
    };
}

pub fn init_idt() {
    IDT.load();
}

/// Report a CPU exception in the host and stop this core. Serial comes first: if the
/// exception hit while this core was drawing, the screen stays locked.
fn fatal_exception(stack_frame: InterruptStackFrame, vector: u8, error_code: Option<u64>) {
    let report = format_args!(
        "FATAL: host CPU exception #{} error={:#x} RIP={:#x} RSP={:#x} CR2={:#x}",
        vector,
        error_code.unwrap_or(0),
        stack_frame.instruction_pointer.as_u64(),
        stack_frame.stack_pointer.as_u64(),
        x86_64::registers::control::Cr2::read_raw()
    );
    serial_println!("{}", report);
    println!("{}", report);
    hlt_loop();
}

extern "x86-interrupt" fn keyboard_interrupt_handler(_stack_frame: InterruptStackFrame) {
    // Must poll the keyboard controller
    // Read the data port of the PS/2 controller (I/O port 0x60)
    // Otherwise we won't recieve more keypresses
    use x86_64::instructions::port::Port;

    let mut port = Port::new(0x60);
    let scancode: u8 = unsafe { port.read() };
    crate::task::keyboard::add_scancode(scancode);

    unsafe {
        PICS.lock()
            .notify_end_of_interrupt(InterruptIndex::Keyboard.as_u8());
    }
}

extern "x86-interrupt" fn timer_interrupt_handler(_stack_frame: InterruptStackFrame) {
    print!(".");

    unsafe {
        // We need to be careful to use the correct interrupt vector number,
        // otherwise we could accidentally delete an important unsent interrupt
        // or cause our system to hang.

        PICS.lock()
            .notify_end_of_interrupt(InterruptIndex::Timer.as_u8());
    }
}

extern "x86-interrupt" fn ignored_interrupt_handler(_stack_frame: InterruptStackFrame) {}

extern "x86-interrupt" fn double_fault_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) -> ! {
    fatal_exception(stack_frame, 8, Some(error_code));
    hlt_loop();
}

extern "x86-interrupt" fn breakpoint_handler(stack_frame: InterruptStackFrame) {
    println!("EXCEPTION: BREAKPOINT\n{:#?}", stack_frame);
}

#[test_case]
fn test_breakpoint_exception() {
    x86_64::instructions::interrupts::int3();
}
