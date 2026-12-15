//! Isolated memory benchmark for the 5,041-DOF BIEGrid case.
//!
//! The implementation depends on the optional `hdf5-store` feature. Keeping a
//! small fallback `main` means Cargo can still compile all examples during the
//! default (non-HDF5) workspace test job.

#[cfg(not(feature = "hdf5-store"))]
fn main() {
    eprintln!("biegrid_memory_5041 requires the hdf5-store feature");
}

#[cfg(feature = "hdf5-store")]
include!("biegrid_memory_5041_impl.inc");
