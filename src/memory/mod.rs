//! Cache-line aligned memory buffers, double-buffering, scratch arenas, and budget tracking.

use crate::error::{QResult, QmorphError};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub const CACHE_LINE_SIZE: usize = 64;

#[derive(Debug)]
pub struct MemoryTracker {
    current_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
    budget_bytes: AtomicUsize,
}

impl MemoryTracker {
    pub fn new(budget_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            current_bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
            budget_bytes: AtomicUsize::new(budget_bytes),
        })
    }

    pub fn try_reserve(&self, bytes: usize) -> QResult<()> {
        let budget = self.budget_bytes.load(Ordering::Relaxed);
        let prev = self.current_bytes.fetch_add(bytes, Ordering::SeqCst);
        let next = prev.saturating_add(bytes);
        if budget > 0 && next > budget {
            self.current_bytes.fetch_sub(bytes, Ordering::SeqCst);
            return Err(QmorphError::OutOfMemory {
                requested: next,
                budget,
            });
        }
        let mut peak = self.peak_bytes.load(Ordering::Relaxed);
        while next > peak {
            match self.peak_bytes.compare_exchange_weak(
                peak,
                next,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => peak = cur,
            }
        }
        Ok(())
    }

    pub fn release(&self, bytes: usize) {
        self.current_bytes.fetch_sub(bytes, Ordering::SeqCst);
    }

    pub fn current_bytes(&self) -> usize {
        self.current_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes.load(Ordering::Relaxed)
    }
}

/// 64-byte cache-line aligned contiguous buffer for SIMD and SoA numerical layouts.
pub struct AlignedBuffer<T: Copy + Default> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
    tracker: Option<Arc<MemoryTracker>>,
}

unsafe impl<T: Copy + Default + Send> Send for AlignedBuffer<T> {}
unsafe impl<T: Copy + Default + Sync> Sync for AlignedBuffer<T> {}

impl<T: Copy + Default> AlignedBuffer<T> {
    pub fn new_zeroed(len: usize, tracker: Option<Arc<MemoryTracker>>) -> QResult<Self> {
        let align = CACHE_LINE_SIZE.max(std::mem::align_of::<T>());
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 || len == 0 {
            let layout = Layout::from_size_align(align, align)
                .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw as *mut T).ok_or(QmorphError::OutOfMemory {
                requested: align,
                budget: 0,
            })?;
            return Ok(Self {
                ptr,
                len: 0,
                layout,
                tracker: None,
            });
        }

        let raw_bytes = len
            .checked_mul(elem_size)
            .ok_or_else(|| QmorphError::InvalidArgument("buffer size overflow".into()))?;
        let padded_bytes = (raw_bytes + align - 1) & !(align - 1);
        let layout = Layout::from_size_align(padded_bytes, align)
            .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;

        if let Some(ref t) = tracker {
            t.try_reserve(padded_bytes)?;
        }

        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw as *mut T) else {
            if let Some(ref t) = tracker {
                t.release(padded_bytes);
            }
            return Err(QmorphError::OutOfMemory {
                requested: padded_bytes,
                budget: tracker.as_ref().map(|t| t.budget_bytes()).unwrap_or(0),
            });
        };

        Ok(Self {
            ptr,
            len,
            layout,
            tracker,
        })
    }

    pub fn from_val(len: usize, val: T, tracker: Option<Arc<MemoryTracker>>) -> QResult<Self> {
        let mut buf = Self::new_zeroed(len, tracker)?;
        buf.as_mut_slice().fill(val);
        Ok(buf)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.layout.size()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn clear_zero(&mut self) {
        if self.len > 0 {
            unsafe {
                std::ptr::write_bytes(self.ptr.as_ptr() as *mut u8, 0, self.len * std::mem::size_of::<T>());
            }
        }
    }

    pub fn clone_buffer(&self) -> QResult<Self> {
        let mut out = Self::new_zeroed(self.len, self.tracker.clone())?;
        out.as_mut_slice().copy_from_slice(self.as_slice());
        Ok(out)
    }
}

impl<T: Copy + Default> Deref for AlignedBuffer<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default> DerefMut for AlignedBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Default> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr() as *mut u8, self.layout);
        }
        if let Some(ref t) = self.tracker {
            t.release(self.layout.size());
        }
    }
}

/// Cache-aligned front/back double buffer for zero-allocation stencil updates.
pub struct DoubleBuffer<T: Copy + Default> {
    front: AlignedBuffer<T>,
    back: AlignedBuffer<T>,
}

impl<T: Copy + Default> DoubleBuffer<T> {
    pub fn new_zeroed(len: usize, tracker: Option<Arc<MemoryTracker>>) -> QResult<Self> {
        let front = AlignedBuffer::new_zeroed(len, tracker.clone())?;
        let back = AlignedBuffer::new_zeroed(len, tracker)?;
        Ok(Self { front, back })
    }

    pub fn from_val(len: usize, val: T, tracker: Option<Arc<MemoryTracker>>) -> QResult<Self> {
        let front = AlignedBuffer::from_val(len, val, tracker.clone())?;
        let back = AlignedBuffer::from_val(len, val, tracker)?;
        Ok(Self { front, back })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.front.len()
    }

    #[inline]
    pub fn front(&self) -> &[T] {
        self.front.as_slice()
    }

    #[inline]
    pub fn front_mut(&mut self) -> &mut [T] {
        self.front.as_mut_slice()
    }

    #[inline]
    pub fn back(&self) -> &[T] {
        self.back.as_slice()
    }

    #[inline]
    pub fn back_mut(&mut self) -> &mut [T] {
        self.back.as_mut_slice()
    }

    #[inline]
    pub fn split_mut(&mut self) -> (&[T], &mut [T]) {
        (self.front.as_slice(), self.back.as_mut_slice())
    }

    #[inline]
    pub fn swap(&mut self) {
        std::mem::swap(&mut self.front, &mut self.back);
    }
}

/// Fixed-capacity bump-allocated 64-byte-aligned scratch arena.
pub struct ScratchArena {
    storage: AlignedBuffer<u8>,
    offset: usize,
}

impl ScratchArena {
    pub fn new(capacity_bytes: usize, tracker: Option<Arc<MemoryTracker>>) -> QResult<Self> {
        let cap = capacity_bytes.max(CACHE_LINE_SIZE);
        Ok(Self {
            storage: AlignedBuffer::new_zeroed(cap, tracker)?,
            offset: 0,
        })
    }

    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.storage.len()
    }

    pub fn alloc_zeroed_slice<T: Copy + Default>(&mut self, count: usize) -> QResult<&mut [T]> {
        let align = CACHE_LINE_SIZE.max(std::mem::align_of::<T>());
        let aligned_off = (self.offset + align - 1) & !(align - 1);
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| QmorphError::InvalidArgument("arena slice overflow".into()))?;
        let end = aligned_off
            .checked_add(bytes)
            .ok_or_else(|| QmorphError::InvalidArgument("arena offset overflow".into()))?;
        if end > self.storage.len() {
            return Err(QmorphError::OutOfMemory {
                requested: end,
                budget: self.storage.len(),
            });
        }
        let ptr = unsafe { self.storage.as_mut_ptr().add(aligned_off) };
        unsafe {
            std::ptr::write_bytes(ptr, 0, bytes);
            self.offset = end;
            Ok(std::slice::from_raw_parts_mut(ptr as *mut T, count))
        }
    }
}
