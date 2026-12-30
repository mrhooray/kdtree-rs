//! # kdtree
//!
//! K-dimensional tree for Rust (bucket point-region implementation)
//!
//! ## Usage
//!
//! ```
//! use kdtree::KdTree;
//! use kdtree::ErrorKind;
//! use kdtree::distance::squared_euclidean;
//!
//! let a: ([f64; 2], usize) = ([0f64, 0f64], 0);
//! let b: ([f64; 2], usize) = ([1f64, 1f64], 1);
//! let c: ([f64; 2], usize) = ([2f64, 2f64], 2);
//! let d: ([f64; 2], usize) = ([3f64, 3f64], 3);
//!
//! let dimensions = 2;
//! let mut kdtree = KdTree::new(dimensions);
//!
//! kdtree.add(&a.0, a.1).unwrap();
//! kdtree.add(&b.0, b.1).unwrap();
//! kdtree.add(&c.0, c.1).unwrap();
//! kdtree.add(&d.0, d.1).unwrap();
//!
//! assert_eq!(kdtree.size(), 4);
//! assert_eq!(
//!     kdtree.nearest(&a.0, 0, &squared_euclidean).unwrap(),
//!     vec![]
//! );
//! assert_eq!(
//!     kdtree.nearest(&a.0, 1, &squared_euclidean).unwrap(),
//!     vec![(0f64, &0)]
//! );
//! assert_eq!(
//!     kdtree.nearest(&a.0, 2, &squared_euclidean).unwrap(),
//!     vec![(0f64, &0), (2f64, &1)]
//! );
//! assert_eq!(
//!     kdtree.nearest(&a.0, 3, &squared_euclidean).unwrap(),
//!     vec![(0f64, &0), (2f64, &1), (8f64, &2)]
//! );
//! assert_eq!(
//!     kdtree.nearest(&a.0, 4, &squared_euclidean).unwrap(),
//!     vec![(0f64, &0), (2f64, &1), (8f64, &2), (18f64, &3)]
//! );
//! assert_eq!(
//!     kdtree.nearest(&a.0, 5, &squared_euclidean).unwrap(),
//!     vec![(0f64, &0), (2f64, &1), (8f64, &2), (18f64, &3)]
//! );
//! assert_eq!(
//!     kdtree.nearest(&b.0, 4, &squared_euclidean).unwrap(),
//!     vec![(0f64, &1), (2f64, &0), (2f64, &2), (8f64, &3)]
//! );
//! assert_eq!(
//!     kdtree
//!         .nearest_within_radius(&a.0, 4, 5f64, &squared_euclidean)
//!         .unwrap(),
//!     vec![(0f64, &0), (2f64, &1)]
//! );
//! ```
//!
//! `nearest_within_radius`, `iter_nearest_within_radius`, and `iter_nearest_within_radius_mut`
//! take an inclusive radius in the units returned by the distance function. For
//! `squared_euclidean`, pass the squared radius. Mutable iterators let you update
//! values without moving points.
//!
//! `within` (and `within_count`) produce unordered batches that include every point
//! inside the requested radius—sort the returned vector manually if you need a
//! deterministic order. Use `bounding_box` for axis-aligned range queries when you
//! only need raw `&T` references without ordering guarantees.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("enable the `libm` feature when disabling `std`");

#[cfg(any(feature = "std", feature = "libm"))]
pub mod distance;
#[cfg(any(feature = "std", feature = "libm"))]
mod heap_element;
#[cfg(any(feature = "std", feature = "libm"))]
pub mod kdtree;
#[cfg(any(feature = "std", feature = "libm"))]
pub use crate::kdtree::{ErrorKind, KdTree};
