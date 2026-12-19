use core::sync::atomic::{AtomicBool, Ordering};
use lazy_static::lazy_static;
use spin::Mutex;
use uart_16550::SerialPort;
use x86_64::instructions::port::Port;

static SERIAL_PRESENT: AtomicBool = AtomicBool::new(false);

lazy_static! {
    pub static ref SERIAL1: Mutex<SerialPort> = {
        // Probe COM1 Line Status Register (0x3FD). On bare-metal boards lacking
        // a legacy 16550 UART, floating bus reads return 0xFF; skip COM1 I/O so
        // logging never hangs waiting for THRE.
        let lsr: u8 = unsafe { Port::new(0x3F8 + 5).read() };
        let mut serial_port = unsafe { SerialPort::new(0x3F8) };
        if lsr != 0xFF {
            serial_port.init();
            SERIAL_PRESENT.store(true, Ordering::Release);
        }
        Mutex::new(serial_port)
    };
}

#[doc(hidden)]
pub fn _print(args: ::core::fmt::Arguments) {
    use core::fmt::Write;
    use x86_64::instructions::interrupts;

    // Remove serial print deadlock
    interrupts::without_interrupts(|| {
        let mut port = SERIAL1.lock();
        if SERIAL_PRESENT.load(Ordering::Acquire) {
            let _ = port.write_fmt(args);
        }
    });
}

/// Prints to the host through the serial interace.
#[macro_export]
macro_rules! serial_print {
    ($($arg:tt)*) => {
        $crate::serial::_print(format_args!($($arg)*));
    };
}

/// Prints to the host through the serial interface
#[macro_export]
macro_rules! serial_println {
    () => ($crate::serial_print!("\n"));
    ($fmt:expr) => ($crate::serial_print!(concat!($fmt, "\n")));
    ($fmt:expr, $($arg:tt)*) => ($crate::serial_print!(
        concat!($fmt, "\n"), $($arg)*
    ));
}
