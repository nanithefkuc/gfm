# `gfm` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` (`src/lib.rs`); all
architecture-specific SIMD kernels live in `fgf`. There is zero `unsafe` code
in `src/` or `benches/`.

The sole surviving `unsafe` residue in the repository is the test-only
`GlobalAlloc` adapter used to prove steady-state zero-allocation guarantees
(`RULES.md` `A4`, `K1`). Every `unsafe` item carries a per-item
`#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety proof.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc::alloc`, `GlobalAlloc::dealloc`) | Test-only allocation counter for zero-allocation integration tests; forwards unchanged pointers and layouts to `std::alloc::System`, using a const-initialized `thread_local!` `Cell`, fallible `try_with`, and wrapping arithmetic to avoid re-entrancy or unwinding. |
