//! Driver for the Intel 82574L network card, which QEMU emulates as `e1000e`.
//!
//! It uses no interrupts: the caller polls it. All memory that the card reads or writes
//! belongs to this driver alone, so a packet can never land in golden RAM or in a
//! worker's memory.

use core::{
    ptr,
    sync::atomic::{compiler_fence, Ordering},
};

use hypervisor::net::uplink::{NetworkCard, MAX_FRAME};
use x86_64::{instructions::port::Port, PhysAddr, VirtAddr};

const INTEL: u16 = 0x8086;
/// The 82574L.
const DEVICES: [u16; 2] = [0x10D3, 0x10F6];

// Registers, from the 82574 datasheet, chapter 10.
const CTRL: usize = 0x0000;
const CTRL_SET_LINK_UP: u32 = 1 << 6;
const CTRL_RESET: u32 = 1 << 26;
const STATUS: usize = 0x0008;
const STATUS_LINK_UP: u32 = 1 << 1;
const IMC: usize = 0x00D8;
const RCTL: usize = 0x0100;
const RCTL_ENABLE: u32 = 1 << 1;
const RCTL_ACCEPT_BROADCAST: u32 = 1 << 15;
const RCTL_STRIP_CHECKSUM: u32 = 1 << 26;
const TCTL: usize = 0x0400;
/// Enabled, short packets padded, 15 retries, and the collision distance of full duplex.
const TCTL_VALUE: u32 = 1 << 1 | 1 << 3 | 0xF << 4 | 0x3F << 12;
const RDBAL: usize = 0x2800;
const TDBAL: usize = 0x3800;
/// Offsets from a queue's first register.
const RING_HIGH: usize = 0x04;
const RING_LEN: usize = 0x08;
const RING_HEAD: usize = 0x10;
const RING_TAIL: usize = 0x18;
const MULTICAST_TABLE: usize = 0x5200;
const RAL0: usize = 0x5400;
const RAH0: usize = 0x5404;

const RX_COUNT: usize = 64;
const TX_COUNT: usize = 32;
const BUFFER: usize = 2048;
const _: () = assert!(BUFFER >= MAX_FRAME);

/// A receive or transmit descriptor of the original format.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Descriptor {
    buffer: u64,
    len: u16,
    /// Receive: checksum. Transmit: checksum offset, then the command in the high byte.
    command: u16,
    /// Bit 0: the card is done with this descriptor.
    status: u8,
    errors: u8,
    special: u16,
}

const DONE: u8 = 1;
const END_OF_PACKET: u8 = 1 << 1;
/// End of packet, add the checksum, and report when done.
const TRANSMIT: u16 = (1 | 1 << 1 | 1 << 3) << 8;

/// Everything that the card accesses.
#[repr(C, align(4096))]
struct Shared {
    rx: [Descriptor; RX_COUNT],
    tx: [Descriptor; TX_COUNT],
    rx_buffers: [[u8; BUFFER]; RX_COUNT],
    tx_buffers: [[u8; BUFFER]; TX_COUNT],
}

pub struct E1000e {
    regs: *mut u8,
    shared: *mut Shared,
    mac: [u8; 6],
    rx_next: usize,
    tx_next: usize,
}

fn pci_address(bus: u32, device: u32, function: u32, offset: u32) -> u32 {
    1 << 31 | bus << 16 | device << 11 | function << 8 | offset
}

fn pci_read(address: u32) -> u32 {
    // SAFETY: the configuration ports exist on every PC, and only the first core runs
    // this code.
    unsafe {
        Port::<u32>::new(0xCF8).write(address);
        Port::<u32>::new(0xCFC).read()
    }
}

fn pci_write(address: u32, value: u32) {
    // SAFETY: as for `pci_read`. The caller owns the device.
    unsafe {
        Port::<u32>::new(0xCF8).write(address);
        Port::<u32>::new(0xCFC).write(value);
    }
}

/// Find the first supported card. Returns its configuration address.
fn find_card() -> Option<u32> {
    for bus in 0..256 {
        for device in 0..32 {
            for function in 0..8 {
                let id = pci_read(pci_address(bus, device, function, 0));
                if id as u16 == INTEL && DEVICES.contains(&((id >> 16) as u16)) {
                    return Some(pci_address(bus, device, function, 0));
                }
                let single = pci_read(pci_address(bus, device, 0, 0x0C)) & 1 << 23 == 0;
                if function == 0 && (id as u16 == 0xFFFF || single) {
                    break;
                }
            }
        }
    }
    None
}

impl E1000e {
    /// Frames of physically contiguous memory that `start` needs.
    pub const FRAMES: usize = core::mem::size_of::<Shared>().div_ceil(4096);

    /// Find and start the card. `memory` points to `FRAMES` frames that nothing else uses.
    pub fn start(memory: PhysAddr, phys_mem_offset: VirtAddr) -> Option<Self> {
        let pci = find_card()?;
        let bar = pci_read(pci | 0x10);
        // Bit 0 marks an I/O range, and bits 1 to 2 the size of the address.
        let high = if bar & 0b110 == 0b100 { pci_read(pci | 0x14) as u64 } else { 0 };
        let base = high << 32 | (bar & !0xF) as u64;
        if bar & 1 != 0 || base == 0 {
            return None;
        }
        // Let the device answer memory accesses and access memory. Bit 10 turns its
        // interrupt line off.
        pci_write(pci | 0x04, pci_read(pci | 0x04) & 0xFFFF | 1 << 1 | 1 << 2 | 1 << 10);

        let shared = (phys_mem_offset + memory.as_u64()).as_mut_ptr::<Shared>();
        let mut card = Self {
            regs: (phys_mem_offset + base).as_mut_ptr(),
            shared,
            mac: [0; 6],
            rx_next: 0,
            tx_next: 0,
        };
        card.write(IMC, u32::MAX);
        card.write(CTRL, card.read(CTRL) | CTRL_RESET);
        // The reset takes a microsecond, during which no register may be read.
        for _ in 0..10_000 {
            core::hint::spin_loop();
        }
        for _ in 0..10_000_000 {
            if card.read(CTRL) & CTRL_RESET == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        card.write(IMC, u32::MAX);
        let (low, high) = (card.read(RAL0).to_le_bytes(), card.read(RAH0).to_le_bytes());
        card.mac = [low[0], low[1], low[2], low[3], high[0], high[1]];
        for i in 0..128 {
            card.write(MULTICAST_TABLE + i * 4, 0);
        }

        let at = |offset: usize| memory.as_u64() + offset as u64;
        // SAFETY: the caller hands over this memory, and the card does not know it yet.
        unsafe {
            ptr::write_bytes(shared, 0, 1);
            for i in 0..RX_COUNT {
                (*shared).rx[i].buffer = at(core::mem::offset_of!(Shared, rx_buffers) + i * BUFFER);
            }
            for i in 0..TX_COUNT {
                (*shared).tx[i].buffer = at(core::mem::offset_of!(Shared, tx_buffers) + i * BUFFER);
            }
        }
        card.set_ring(RDBAL, at(core::mem::offset_of!(Shared, rx)), RX_COUNT);
        card.set_ring(TDBAL, at(core::mem::offset_of!(Shared, tx)), TX_COUNT);
        card.write(RCTL, RCTL_ENABLE | RCTL_ACCEPT_BROADCAST | RCTL_STRIP_CHECKSUM);
        // The card owns the descriptors from the head up to the tail, so one stays unused.
        card.write(RDBAL + RING_TAIL, RX_COUNT as u32 - 1);
        card.write(TCTL, TCTL_VALUE);
        card.write(CTRL, card.read(CTRL) | CTRL_SET_LINK_UP);
        Some(card)
    }

    fn set_ring(&mut self, queue: usize, start: u64, count: usize) {
        self.write(queue, start as u32);
        self.write(queue + RING_HIGH, (start >> 32) as u32);
        self.write(queue + RING_LEN, (count * core::mem::size_of::<Descriptor>()) as u32);
        self.write(queue + RING_HEAD, 0);
        self.write(queue + RING_TAIL, 0);
    }

    fn read(&self, register: usize) -> u32 {
        // SAFETY: `regs` maps the card's 128 KiB of registers.
        unsafe { self.regs.add(register).cast::<u32>().read_volatile() }
    }

    fn write(&mut self, register: usize, value: u32) {
        // Everything written to memory before must be visible to the card.
        compiler_fence(Ordering::SeqCst);
        // SAFETY: as for `read`.
        unsafe { self.regs.add(register).cast::<u32>().write_volatile(value) };
    }
}

impl NetworkCard for E1000e {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn send(&mut self, frame: &[u8]) -> bool {
        let i = self.tx_next;
        // SAFETY: the pointers stay inside `Shared`. The card writes only to a descriptor
        // that it owns, and this reads the status before it touches the rest.
        unsafe {
            let descriptor = &raw mut (*self.shared).tx[i];
            let used = (*descriptor).command != 0;
            let done = (&raw const (*descriptor).status).read_volatile() & DONE != 0;
            if used && !done || self.read(STATUS) & STATUS_LINK_UP == 0 {
                return false;
            }
            let buffer = (&raw mut (*self.shared).tx_buffers[i]).cast::<u8>();
            let len = frame.len().min(MAX_FRAME);
            ptr::copy_nonoverlapping(frame.as_ptr(), buffer, len);
            (&raw mut (*descriptor).len).write_volatile(len as u16);
            (&raw mut (*descriptor).status).write_volatile(0);
            (&raw mut (*descriptor).command).write_volatile(TRANSMIT);
        }
        self.tx_next = (i + 1) % TX_COUNT;
        self.write(TDBAL + RING_TAIL, self.tx_next as u32);
        true
    }

    fn receive(&mut self, frame: &mut [u8; MAX_FRAME]) -> Option<usize> {
        loop {
            let i = self.rx_next;
            // SAFETY: as for `send`. The card has finished with a descriptor once it sets
            // `DONE`, and gets it back through the tail register below.
            let (status, errors, len) = unsafe {
                let descriptor = &raw mut (*self.shared).rx[i];
                let status = (&raw const (*descriptor).status).read_volatile();
                if status & DONE == 0 {
                    return None;
                }
                compiler_fence(Ordering::SeqCst);
                let len = (&raw const (*descriptor).len).read_volatile() as usize;
                let errors = (&raw const (*descriptor).errors).read_volatile();
                let buffer = (&raw const (*self.shared).rx_buffers[i]).cast::<u8>();
                ptr::copy_nonoverlapping(buffer, frame.as_mut_ptr(), len.min(MAX_FRAME));
                (&raw mut (*descriptor).status).write_volatile(0);
                (status, errors, len)
            };
            self.rx_next = (i + 1) % RX_COUNT;
            self.write(RDBAL + RING_TAIL, i as u32);
            if status & END_OF_PACKET != 0 && errors == 0 && len <= MAX_FRAME {
                return Some(len);
            }
        }
    }
}
