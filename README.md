# blog_hv_kernel

`blog_hv_kernel` (`kernel/`) is the bare-metal x86-64 host kernel for [blog_hv](https://github.com/A1-exe/blog_hv), built on top of the kernel foundation from [blog_os](https://os.phil-opp.com/).

## Boot Modes

The kernel runs in one of two modes depending on whether a `.bhs` (`BLOGSNAP`) snapshot accompanies the boot image:

- **Fuzzing mode (`src/fuzz_os.rs`)**: When a snapshot is present, the kernel acts as a dedicated bare-metal fuzzing OS. It parses ACPI `MADT` tables (`src/acpi.rs`) to discover physical cores, maps golden guest RAM once as read-only shared frames, wakes every Application Processor, and runs independent lock-free NPT Copy-on-Write fuzz loops across all cores. It reports crashes and statistics over the serial port and, when it detects an Intel 82574L (`e1000e`) network card (`src/e1000e.rs`), sends them over UDP to a collector.
- **Verification demo mode (`src/svm.rs`)**: Without a snapshot, the kernel runs a single-core AMD-V demonstration covering `CPUID`, `VMMCALL`, `HLT`, and live NPT Copy-on-Write snapshotting.

## Building and Running

The AMD-V library lives in [blog_hv_vmm](https://github.com/A1-exe/blog_hv_vmm). Build and launch both through the root [blog_hv](https://github.com/A1-exe/blog_hv) repository, which provides the disk builders, snapshot capture tools, and QEMU runners.
