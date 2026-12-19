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

/// Free-capable physical frame allocator backed by the bootloader's usable
/// memory map plus a fixed-capacity LIFO free stack for returned frames.
///
/// Advances an O(1) region cursor across `MemoryRegionKind::Usable` regions,
/// supports single-frame reclamation (`deallocate_frame`), and supports
/// physically contiguous multi-frame allocations (`allocate_contiguous_frames`)
/// needed for AMD-V `MSRPM`, `IOPM`, and scratch frame pools.
pub struct BootInfoFrameAllocator {
    memory_map: &'static MemoryRegions,
    region_idx: usize,
    cursor_addr: u64,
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
            memory_map,
            region_idx: 0,
            cursor_addr: 0,
            free_stack: [0; FREE_STACK_CAPACITY],
            free_len: 0,
            allocated_frames: 0,
            reclaimed_frames: 0,
        };
        alloc.advance_to_next_usable_region();
        alloc
    }

    fn advance_to_next_usable_region(&mut self) {
        let regions = self.memory_map.as_ref();
        while self.region_idx < regions.len() {
            let r = &regions[self.region_idx];
            if r.kind == MemoryRegionKind::Usable {
                let start = ((r.start + 4095) & !4095).max(4096);
                let end = r.end & !4095;
                if start < end {
                    self.cursor_addr = start;
                    return;
                }
            }
            self.region_idx += 1;
        }
        self.cursor_addr = 0;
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

    /// Allocate `count` physically contiguous 4 KiB frames directly from the
    /// next usable memory region that has enough contiguous room.
    pub fn allocate_contiguous_frames(&mut self, count: usize) -> Option<PhysFrame<Size4KiB>> {
        if count == 0 {
            return None;
        }
        if count == 1 {
            return self.allocate_frame();
        }

        let needed_bytes = (count as u64).checked_mul(4096)?;
        let regions = self.memory_map.as_ref();

        while self.region_idx < regions.len() {
            let r = &regions[self.region_idx];
            let region_end = r.end & !4095;
            if self.cursor_addr != 0 && self.cursor_addr.saturating_add(needed_bytes) <= region_end
            {
                let base = self.cursor_addr;
                self.cursor_addr += needed_bytes;
                self.allocated_frames += count;
                if self.cursor_addr >= region_end {
                    self.region_idx += 1;
                    self.advance_to_next_usable_region();
                }
                return Some(PhysFrame::containing_address(PhysAddr::new(base)));
            }

            // Salvage any skipped tail frames into the free stack before moving on.
            while self.cursor_addr != 0
                && self.cursor_addr + 4096 <= region_end
                && self.free_len < FREE_STACK_CAPACITY
            {
                self.free_stack[self.free_len] = self.cursor_addr;
                self.free_len += 1;
                self.cursor_addr += 4096;
            }
            self.region_idx += 1;
            self.advance_to_next_usable_region();
        }

        None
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
        // Check reclaimed free stack first.
        for i in (0..self.free_len).rev() {
            let pa = self.free_stack[i];
            if pa > 0 && pa + 4096 <= max_addr {
                self.free_len -= 1;
                self.free_stack[i] = self.free_stack[self.free_len];
                self.allocated_frames += 1;
                return Some(PhysFrame::containing_address(PhysAddr::new(pa)));
            }
        }
        // Otherwise allocate from the main cursor if it is still below `max_addr`.
        if self.cursor_addr != 0 && self.cursor_addr + 4096 <= max_addr {
            return self.allocate_frame();
        }
        None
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

        let regions = self.memory_map.as_ref();
        while self.region_idx < regions.len() {
            let r = &regions[self.region_idx];
            let region_end = r.end & !4095;
            if self.cursor_addr != 0 && self.cursor_addr + 4096 <= region_end {
                let addr = self.cursor_addr;
                self.cursor_addr += 4096;
                self.allocated_frames += 1;
                if self.cursor_addr >= region_end {
                    self.region_idx += 1;
                    self.advance_to_next_usable_region();
                }
                return Some(PhysFrame::containing_address(PhysAddr::new(addr)));
            }
            self.region_idx += 1;
            self.advance_to_next_usable_region();
        }

        None
    }
}

impl FrameDeallocator<Size4KiB> for BootInfoFrameAllocator {
    unsafe fn deallocate_frame(&mut self, frame: PhysFrame<Size4KiB>) {
        unsafe { self.free_frame(frame) };
    }
}
