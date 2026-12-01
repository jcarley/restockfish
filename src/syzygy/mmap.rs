// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Read-only memory mapping of tablebase files (from C++ `TBFile::map/unmap`).
//!
//! The standard library has no memory mapping and the crate has no dependencies, so
//! the few OS functions needed are declared directly: `mmap`/`munmap`/`madvise` on
//! Unix (from the C library that `std` links anyway) and the file-mapping API of
//! `kernel32` on Windows.

use std::fs::File;
use std::path::Path;
use std::ptr::NonNull;

/// A whole file mapped read-only into memory. Unmapped on drop.
pub struct Mmap {
    ptr: NonNull<u8>,
    len: usize,
    #[cfg(windows)]
    mapping: *mut std::ffi::c_void,
}

// SAFETY: the mapping is read-only and owned; sharing `&[u8]` views across threads
// is like sharing any immutable byte slice.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for the lifetime of `self`. The
        // file could change on disk under the mapping; like C++, tablebase files are
        // assumed not to be modified while the engine runs.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_SHARED: c_int = 1;
    pub const MADV_RANDOM: c_int = 1;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            file: *mut c_void,
            attributes: *mut c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(address: *const c_void) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

/// Errors that C++ treats as fatal (it prints a message and exits).
pub enum MapError {
    /// The file can't be opened (C++ then treats the table as missing).
    Open,
    /// The size isn't 16 more than a multiple of 64, as every tablebase file's is.
    Corrupt,
    /// The OS refused to map the file.
    Failed(String),
}

/// Maps `path` read-only. Tablebase files always have a size of 64k + 16 bytes, so a
/// valid one is never empty.
pub fn map(path: &Path) -> Result<Mmap, MapError> {
    let file = File::open(path).map_err(|_| MapError::Open)?;
    let len = file.metadata().map_err(|_| MapError::Open)?.len();
    if len % 64 != 16 {
        return Err(MapError::Corrupt);
    }
    let len = usize::try_from(len).map_err(|_| MapError::Failed("file too large".into()))?;
    map_file(&file, len)
}

#[cfg(unix)]
fn map_file(file: &File, len: usize) -> Result<Mmap, MapError> {
    use std::os::fd::AsRawFd;

    // SAFETY: a fresh read-only shared mapping of an open file descriptor; the
    // mapping stays valid after the descriptor is closed (when `file` drops).
    let addr = unsafe {
        sys::mmap(
            std::ptr::null_mut(),
            len,
            sys::PROT_READ,
            sys::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    // MAP_FAILED is (void*)-1.
    if addr as isize == -1 || addr.is_null() {
        return Err(MapError::Failed("mmap() failed".into()));
    }
    // SAFETY: `addr` is the mapping just created; the advice is only a hint.
    unsafe {
        sys::madvise(addr, len, sys::MADV_RANDOM);
    }
    Ok(Mmap {
        ptr: NonNull::new(addr.cast()).expect("checked above"),
        len,
    })
}

#[cfg(windows)]
fn map_file(file: &File, len: usize) -> Result<Mmap, MapError> {
    use std::os::windows::io::AsRawHandle;

    let size = len as u64;
    // SAFETY: a read-only mapping object for an open file handle; the handle may be
    // closed (when `file` drops) once the mapping object exists.
    let mapping = unsafe {
        sys::CreateFileMappingW(
            file.as_raw_handle(),
            std::ptr::null_mut(),
            sys::PAGE_READONLY,
            (size >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if mapping.is_null() {
        return Err(MapError::Failed("CreateFileMapping() failed".into()));
    }
    // SAFETY: maps a view of the whole file from the mapping object just created.
    let addr = unsafe { sys::MapViewOfFile(mapping, sys::FILE_MAP_READ, 0, 0, 0) };
    if addr.is_null() {
        // SAFETY: `mapping` is a valid handle owned here.
        unsafe { sys::CloseHandle(mapping) };
        return Err(MapError::Failed("MapViewOfFile() failed".into()));
    }
    Ok(Mmap {
        ptr: NonNull::new(addr.cast()).expect("checked above"),
        len,
        mapping,
    })
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly the region (and handle) created in `map_file`;
        // no borrows of `bytes()` outlive `self`.
        unsafe {
            #[cfg(unix)]
            sys::munmap(self.ptr.as_ptr().cast(), self.len);
            #[cfg(windows)]
            {
                sys::UnmapViewOfFile(self.ptr.as_ptr().cast());
                sys::CloseHandle(self.mapping);
            }
        }
    }
}
