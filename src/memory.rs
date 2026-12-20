use bootloader_api::info::{MemoryRegionKind, MemoryRegions};
use x86_64::{
    PhysAddr, VirtAddr,
    structures::paging::{
        FrameAllocator, FrameDeallocator, OffsetPageTable, PageTable, PhysFrame, Size4KiB,
    },
};

/// Initialize a new OffsetPageTable.
///
/// # Safety
/// The caller must guarantee that all physical memory is mapped to virtual
/// memory at `physical_memory_offset`, and call this function only once to
/// avoid aliasing `&mut` references.
pub unsafe fn init(physical_memory_offset: VirtAddr) -> OffsetPageTable<'static> {
    let l4_table = active_level_4_table(physical_memory_offset);
    OffsetPageTable::new(l4_table, physical_memory_offset)
}

unsafe fn active_level_4_table(physical_memory_offset: VirtAddr) -> &'static mut PageTable {
    use x86_64::registers::control::Cr3;

    let (level_4_table_frame, _) = Cr3::read();

    let phys = level_4_table_frame.start_address();
    let virt = physical_memory_offset + phys.as_u64();
    let page_table_ptr: *mut PageTable = virt.as_mut_ptr();

    &mut *page_table_ptr
}

/// A FrameAllocator that always returns `None`.
pub struct EmptyFrameAllocator;

unsafe impl FrameAllocator<Size4KiB> for EmptyFrameAllocator {
    fn allocate_frame(&mut self) -> Option<PhysFrame> {
        None
    }
}

/// Capacity of the reclaimed 4 KiB frame free stack inside `BootInfoFrameAllocator`.
const FREE_STACK_CAPACITY: usize = 2048;

/// Free extents the allocator tracks. Firmware maps usually need far fewer.
const MAX_EXTENTS: usize = 256;

/// Single-frame allocations leave RAM below this address alone while any other
/// RAM remains, because AP startup code must live there.
const LOW_RESERVE: u64 = 0x10_0000;

/// Physical frame allocator over the bootloader's usable memory map.
///
/// Keeps every free extent, so a large contiguous request never discards the
/// smaller extents it skips. A LIFO stack holds single frames that callers return.
pub struct BootInfoFrameAllocator {
    /// Free `[start, end)` ranges in ascending order. Empty ranges stay in place.
    extents: [(u64, u64); MAX_EXTENTS],
    extent_count: usize,
    free_stack: [u64; FREE_STACK_CAPACITY],
    free_len: usize,
    allocated_frames: usize,
    reclaimed_frames: usize,
}

impl BootInfoFrameAllocator {
    /// Create a free-capable frame allocator from the bootloader memory map.
    ///
    /// # Safety
    /// The caller must guarantee that all regions marked `Usable` in
    /// `memory_map` are genuinely unused physical RAM.
    pub unsafe fn init(memory_map: &'static MemoryRegions) -> Self {
        let mut alloc = Self {
            extents: [(0, 0); MAX_EXTENTS],
            extent_count: 0,
            free_stack: [0; FREE_STACK_CAPACITY],
            free_len: 0,
            allocated_frames: 0,
            reclaimed_frames: 0,
        };
        for r in memory_map.iter() {
            if r.kind == MemoryRegionKind::Usable {
                // Never hand out frame 0.
                alloc.add_extent(((r.start + 4095) & !4095).max(4096), r.end & !4095);
            }
        }
        alloc
    }

    fn add_extent(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        if let Some(last) = self.extents[..self.extent_count].last_mut() {
            if last.1 == start {
                last.1 = end;
                return;
            }
        }
        if self.extent_count < MAX_EXTENTS {
            self.extents[self.extent_count] = (start, end);
            self.extent_count += 1;
            return;
        }
        // The table is full: give up the smallest extent, not the newest.
        if let Some(smallest) = self.extents.iter_mut().min_by_key(|e| e.1 - e.0) {
            if smallest.1 - smallest.0 < end - start {
                *smallest = (start, end);
            }
        }
    }

    /// Take `bytes` from the first extent that fits between `min` and `max`.
    fn take(&mut self, bytes: u64, min: u64, max: u64) -> Option<PhysFrame<Size4KiB>> {
        for extent in &mut self.extents[..self.extent_count] {
            let Some(end) = extent.0.checked_add(bytes) else {
                continue;
            };
            if extent.0 >= min && end <= extent.1.min(max) {
                let base = extent.0;
                extent.0 = end;
                self.allocated_frames += (bytes / 4096) as usize;
                return Some(PhysFrame::containing_address(PhysAddr::new(base)));
            }
        }
        None
    }

    /// Return a previously allocated 4 KiB frame for future reuse.
    ///
    /// # Safety
    /// The caller must ensure the frame is no longer referenced anywhere.
    pub unsafe fn free_frame(&mut self, frame: PhysFrame<Size4KiB>) {
        if self.free_len < FREE_STACK_CAPACITY {
            self.free_stack[self.free_len] = frame.start_address().as_u64();
            self.free_len += 1;
            self.reclaimed_frames += 1;
        }
    }

    /// Allocate `count` physically contiguous 4 KiB frames.
    pub fn allocate_contiguous_frames(&mut self, count: usize) -> Option<PhysFrame<Size4KiB>> {
        match count {
            0 => None,
            1 => self.allocate_frame(),
            _ => {
                let bytes = (count as u64).checked_mul(4096)?;
                self.take(bytes, LOW_RESERVE, u64::MAX)
                    .or_else(|| self.take(bytes, 0, u64::MAX))
            }
        }
    }

    /// Return the total number of frames currently sitting in the reclaimed pool.
    pub fn free_stack_len(&self) -> usize {
        self.free_len
    }

    /// Return total frame allocations served.
    pub fn allocated_frames(&self) -> usize {
        self.allocated_frames
    }

    /// Return total frames returned via `free_frame` / `deallocate_frame`.
    pub fn reclaimed_frames(&self) -> usize {
        self.reclaimed_frames
    }

    /// Allocate a single 4 KiB frame whose physical address is strictly below
    /// `max_addr` (useful for `<1 MiB` AP SIPI trampolines and `<4 GiB` `ap_boot_cr3`).
    pub fn allocate_frame_below(&mut self, max_addr: u64) -> Option<PhysFrame<Size4KiB>> {
        for i in (0..self.free_len).rev() {
            let pa = self.free_stack[i];
            if pa > 0 && pa + 4096 <= max_addr {
                self.free_len -= 1;
                self.free_stack[i] = self.free_stack[self.free_len];
                self.allocated_frames += 1;
                return Some(PhysFrame::containing_address(PhysAddr::new(pa)));
            }
        }
        self.take(4096, 0, max_addr)
    }
}

unsafe impl FrameAllocator<Size4KiB> for BootInfoFrameAllocator {
    fn allocate_frame(&mut self) -> Option<PhysFrame> {
        if self.free_len > 0 {
            self.free_len -= 1;
            let addr = self.free_stack[self.free_len];
            self.allocated_frames += 1;
            return Some(PhysFrame::containing_address(PhysAddr::new(addr)));
        }
        self.take(4096, LOW_RESERVE, u64::MAX)
            .or_else(|| self.take(4096, 0, u64::MAX))
    }
}

impl FrameDeallocator<Size4KiB> for BootInfoFrameAllocator {
    unsafe fn deallocate_frame(&mut self, frame: PhysFrame<Size4KiB>) {
        unsafe { self.free_frame(frame) };
    }
}
