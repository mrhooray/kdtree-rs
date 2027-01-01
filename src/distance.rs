//! Defines different distance metrics, in simplest case it defines the
//! euclidean distance which is no more than the square root of the sum of the
//! squares of the distances in each dimension.

use num_traits::float::FloatCore;

/// Returns the squared euclidean distance between two points. When you only
/// need to compare distances, rather than having the exact distance between
/// the points, this metric is benefitial because it avoids the expensive square
/// root computation.
///
/// # Examples
///
/// ```rust
/// use kdtree::distance::squared_euclidean;
///
/// assert!(0.0 == squared_euclidean(&[0.0, 0.0], &[0.0, 0.0]));
/// assert!(2.0 == squared_euclidean(&[0.0, 0.0], &[1.0, 1.0]));
/// assert!(1.0 == squared_euclidean(&[0.0, 0.0], &[1.0, 0.0]));
/// ```
///
/// # Panics
///
/// Panics if the slices have different lengths and debug assertions are enabled.
#[inline]
pub fn squared_euclidean<T: FloatCore>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    match (a, b) {
        ([a0], [b0]) => {
            let d0 = *a0 - *b0;
            d0 * d0
        }
        ([a0, a1], [b0, b1]) => {
            let d0 = *a0 - *b0;
            let d1 = *a1 - *b1;
            d0 * d0 + d1 * d1
        }
        ([a0, a1, a2], [b0, b1, b2]) => {
            let d0 = *a0 - *b0;
            let d1 = *a1 - *b1;
            let d2 = *a2 - *b2;
            d0 * d0 + d1 * d1 + d2 * d2
        }
        ([a0, a1, a2, a3], [b0, b1, b2, b3]) => {
            let d0 = *a0 - *b0;
            let d1 = *a1 - *b1;
            let d2 = *a2 - *b2;
            let d3 = *a3 - *b3;
            (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)
        }
        _ => {
            let n = a.len().min(b.len());
            let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
            let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
            let mut s0 = T::zero();
            let mut s1 = T::zero();
            let mut s2 = T::zero();
            let mut s3 = T::zero();
            for (ac, bc) in a_chunks.iter().zip(b_chunks) {
                let d0 = ac[0] - bc[0];
                let d1 = ac[1] - bc[1];
                let d2 = ac[2] - bc[2];
                let d3 = ac[3] - bc[3];
                s0 = s0 + d0 * d0;
                s1 = s1 + d1 * d1;
                s2 = s2 + d2 * d2;
                s3 = s3 + d3 * d3;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for (&x, &y) in a_rem.iter().zip(b_rem) {
                let d = x - y;
                sum = sum + d * d;
            }
            sum
        }
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic]
fn squared_euclidean_rejects_mismatched_dimensions() {
    squared_euclidean(&[0.0, 0.0], &[1.0, 0.0, 0.0]);
}
