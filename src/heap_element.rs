use core::cmp::Ordering;
use num_traits::float::FloatCore;

pub struct HeapElement<A, T> {
    pub distance: A,
    pub element: T,
}

impl<A: FloatCore, T> Ord for HeapElement<A, T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.partial_cmp(&other.distance).unwrap_or(Ordering::Equal)
    }
}

impl<A: FloatCore, T> PartialOrd for HeapElement<A, T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        self.distance < other.distance
    }

    #[inline]
    fn le(&self, other: &Self) -> bool {
        self.distance <= other.distance
    }

    #[inline]
    fn gt(&self, other: &Self) -> bool {
        self.distance > other.distance
    }

    #[inline]
    fn ge(&self, other: &Self) -> bool {
        self.distance >= other.distance
    }
}

impl<A: FloatCore, T> Eq for HeapElement<A, T> {}

impl<A: FloatCore, T> PartialEq for HeapElement<A, T> {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl<A: FloatCore, T> From<HeapElement<A, T>> for (A, T) {
    fn from(e: HeapElement<A, T>) -> Self {
        (e.distance, e.element)
    }
}
