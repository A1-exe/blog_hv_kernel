//! Minimal `no_std` ACPI RSDP -> RSDT/XSDT -> MADT (`"APIC"`) parser for
//! bare-metal AMD CPU topology discovery in Architecture B.

use x86_64::VirtAddr;

/// Maximum bare-metal logical CPUs enumerated from ACPI MADT.
pub const MAX_MADT_CPUS: usize = 32;

/// Discovered bare-metal CPU topology from ACPI MADT (or BSP-only fallback).
#[derive(Debug, Clone, Copy)]
pub struct CpuTopology {
    pub lapic_base: u64,
    pub count: usize,
    /// Initial APIC IDs with the BSP always placed at index `0`.
    pub apic_ids: [u32; MAX_MADT_CPUS],
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
struct RsdpV1 {
    signature: [u8; 8],
    checksum: u8,
    oem_id: [u8; 6],
    revision: u8,
    rsdt_address: u32,
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
struct RsdpV2 {
    v1: RsdpV1,
    length: u32,
    xsdt_address: u64,
    extended_checksum: u8,
    reserved: [u8; 3],
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
struct SdtHeader {
    signature: [u8; 4],
    length: u32,
    revision: u8,
    checksum: u8,
    oem_id: [u8; 6],
    oem_table_id: [u8; 8],
    oem_revision: u32,
    creator_id: u32,
    creator_revision: u32,
}

#[inline]
unsafe fn read_unaligned<T: Copy>(va: u64) -> T {
    unsafe { core::ptr::read_unaligned(va as *const T) }
}

/// Discover all enabled logical CPUs and the Local APIC MMIO base address from
/// the bootloader-provided ACPI `rsdp_addr`.
pub fn discover_cpu_topology(rsdp_pa: Option<u64>, phys_mem_offset: VirtAddr) -> CpuTopology {
    let bsp_apic_id = (core::arch::x86_64::__cpuid_count(1, 0).ebx >> 24) & 0xFF;
    let mut topo = CpuTopology {
        lapic_base: 0xFEE0_0000,
        count: 1,
        apic_ids: [0; MAX_MADT_CPUS],
    };
    topo.apic_ids[0] = bsp_apic_id;

    let Some(rsdp_pa) = rsdp_pa else {
        return topo;
    };

    let rsdp_va = phys_mem_offset.as_u64().wrapping_add(rsdp_pa);
    let v1: RsdpV1 = unsafe { read_unaligned(rsdp_va) };
    if &v1.signature != b"RSD PTR " {
        return topo;
    }

    let madt_pa = if v1.revision >= 2 {
        let v2: RsdpV2 = unsafe { read_unaligned(rsdp_va) };
        if v2.xsdt_address != 0 {
            find_sdt_in_xsdt(v2.xsdt_address, b"APIC", phys_mem_offset)
        } else {
            find_sdt_in_rsdt(v1.rsdt_address as u64, b"APIC", phys_mem_offset)
        }
    } else {
        find_sdt_in_rsdt(v1.rsdt_address as u64, b"APIC", phys_mem_offset)
    };

    let Some(madt_pa) = madt_pa else {
        return topo;
    };

    parse_madt(madt_pa, phys_mem_offset, bsp_apic_id, &mut topo);
    topo
}

fn find_sdt_in_rsdt(rsdt_pa: u64, target: &[u8; 4], phys_mem_offset: VirtAddr) -> Option<u64> {
    if rsdt_pa == 0 {
        return None;
    }
    let va = phys_mem_offset.as_u64().wrapping_add(rsdt_pa);
    let hdr: SdtHeader = unsafe { read_unaligned(va) };
    let hdr_len = core::mem::size_of::<SdtHeader>();
    let total_len = hdr.length as usize;
    if total_len < hdr_len {
        return None;
    }
    let entries = (total_len - hdr_len) / 4;
    for i in 0..entries {
        let entry_pa: u32 = unsafe { read_unaligned(va + (hdr_len + i * 4) as u64) };
        if entry_pa == 0 {
            continue;
        }
        let sub_hdr: SdtHeader =
            unsafe { read_unaligned(phys_mem_offset.as_u64().wrapping_add(entry_pa as u64)) };
        if &sub_hdr.signature == target {
            return Some(entry_pa as u64);
        }
    }
    None
}

fn find_sdt_in_xsdt(xsdt_pa: u64, target: &[u8; 4], phys_mem_offset: VirtAddr) -> Option<u64> {
    if xsdt_pa == 0 {
        return None;
    }
    let va = phys_mem_offset.as_u64().wrapping_add(xsdt_pa);
    let hdr: SdtHeader = unsafe { read_unaligned(va) };
    let hdr_len = core::mem::size_of::<SdtHeader>();
    let total_len = hdr.length as usize;
    if total_len < hdr_len {
        return None;
    }
    let entries = (total_len - hdr_len) / 8;
    for i in 0..entries {
        let entry_pa: u64 = unsafe { read_unaligned(va + (hdr_len + i * 8) as u64) };
        if entry_pa == 0 {
            continue;
        }
        let sub_hdr: SdtHeader =
            unsafe { read_unaligned(phys_mem_offset.as_u64().wrapping_add(entry_pa)) };
        if &sub_hdr.signature == target {
            return Some(entry_pa);
        }
    }
    None
}

fn parse_madt(
    madt_pa: u64,
    phys_mem_offset: VirtAddr,
    bsp_apic_id: u32,
    topo: &mut CpuTopology,
) {
    let va = phys_mem_offset.as_u64().wrapping_add(madt_pa);
    let hdr: SdtHeader = unsafe { read_unaligned(va) };
    let total_len = hdr.length as usize;
    if total_len < 44 {
        return;
    }

    let lapic32: u32 = unsafe { read_unaligned(va + 36) };
    if lapic32 != 0 {
        topo.lapic_base = lapic32 as u64;
    }

    let mut off = 44usize;
    while off + 2 <= total_len {
        let rec_type: u8 = unsafe { read_unaligned(va + off as u64) };
        let rec_len: u8 = unsafe { read_unaligned(va + (off + 1) as u64) };
        if rec_len < 2 || off + (rec_len as usize) > total_len {
            break;
        }

        match rec_type {
            // Processor Local APIC
            0 if rec_len >= 8 => {
                let apic_id: u8 = unsafe { read_unaligned(va + (off + 3) as u64) };
                let flags: u32 = unsafe { read_unaligned(va + (off + 4) as u64) };
                // Bit 0 = Processor Enabled, Bit 1 = Online Capable
                if (flags & 0x3) != 0 {
                    add_apic_id(topo, bsp_apic_id, apic_id as u32);
                }
            }
            // Local APIC Address Override
            5 if rec_len >= 12 => {
                let addr64: u64 = unsafe { read_unaligned(va + (off + 4) as u64) };
                if addr64 != 0 {
                    topo.lapic_base = addr64;
                }
            }
            // Processor Local x2APIC
            9 if rec_len >= 16 => {
                let x2apic_id: u32 = unsafe { read_unaligned(va + (off + 4) as u64) };
                let flags: u32 = unsafe { read_unaligned(va + (off + 8) as u64) };
                if (flags & 0x3) != 0 {
                    add_apic_id(topo, bsp_apic_id, x2apic_id);
                }
            }
            _ => {}
        }

        off += rec_len as usize;
    }
}

fn add_apic_id(topo: &mut CpuTopology, bsp_apic_id: u32, apic_id: u32) {
    if apic_id == bsp_apic_id {
        return;
    }
    for i in 0..topo.count {
        if topo.apic_ids[i] == apic_id {
            return;
        }
    }
    if topo.count < MAX_MADT_CPUS {
        topo.apic_ids[topo.count] = apic_id;
        topo.count += 1;
    }
}
