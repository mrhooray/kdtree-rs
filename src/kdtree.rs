use alloc::{boxed::Box, collections::BinaryHeap, vec, vec::Vec};
use core::fmt;

use num_traits::float::FloatCore;
#[cfg(feature = "serialize")]
use serde::{Deserialize, Serialize};

use crate::heap_element::HeapElement;

#[cfg_attr(feature = "serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Debug)]
pub struct KdTree<A, T, U: AsRef<[A]>> {
    capacity: usize,
    size: usize,
    bounds: Box<[(A, A)]>,
    node: Node<A, T, U>,
}

#[cfg_attr(feature = "serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Debug)]
enum Node<A, T, U: AsRef<[A]>> {
    Leaf(Vec<(U, T)>),
    Stem {
        split: Split<A>,
        children: Box<[KdTree<A, T, U>; 2]>,
    },
}

#[cfg_attr(feature = "serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Debug)]
struct Split<A> {
    axis: usize,
    value: A,
}

impl<A: FloatCore> Split<A> {
    fn side(&self, point: &[A]) -> usize {
        usize::from(point[self.axis] >= self.value)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ErrorKind {
    WrongDimension,
    NonFiniteCoordinate,
    ZeroCapacity,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::WrongDimension => "wrong dimension",
            Self::NonFiniteCoordinate => "non-finite coordinate",
            Self::ZeroCapacity => "zero capacity",
        })
    }
}

impl core::error::Error for ErrorKind {}

impl<A: FloatCore, T, U: AsRef<[A]>> KdTree<A, T, U> {
    /// Create a tree with the given number of dimensions and a leaf capacity of 16.
    pub fn new(dims: usize) -> Self {
        Self::with_capacity(dims, 16)
    }

    /// Create a tree with a custom leaf capacity. Identical points can share a larger leaf.
    pub fn with_capacity(dimensions: usize, capacity: usize) -> Self {
        Self {
            capacity,
            size: 0,
            bounds: vec![(A::max_value(), A::min_value()); dimensions].into_boxed_slice(),
            node: Node::Leaf(Vec::new()),
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn add(&mut self, point: U, data: T) -> Result<(), ErrorKind> {
        if self.capacity == 0 {
            return Err(ErrorKind::ZeroCapacity);
        }
        self.check_point(point.as_ref())?;
        self.insert(point, data);
        Ok(())
    }

    fn insert(&mut self, point: U, data: T) {
        for ((min, max), &x) in self.bounds.iter_mut().zip(point.as_ref()) {
            if x < *min {
                *min = x;
            }
            if x > *max {
                *max = x;
            }
        }
        self.size += 1;
        match &mut self.node {
            Node::Stem { split, children } => {
                children[split.side(point.as_ref())].insert(point, data);
            }
            Node::Leaf(entries) => {
                entries.push((point, data));
                if entries.len() > self.capacity {
                    self.split();
                }
            }
        }
    }

    fn split(&mut self) {
        let mut widest = A::zero();
        let mut axis = 0;
        for (i, &(min, max)) in self.bounds.iter().enumerate() {
            let width = max - min;
            if width > widest {
                widest = width;
                axis = i;
            }
        }
        if widest == A::zero() {
            return;
        }

        let (min, max) = self.bounds[axis];
        let two = A::one() + A::one();
        let midpoint = if widest.is_infinite() {
            min / two + max / two
        } else {
            min + widest / two
        };
        // Keep the partition strictly `< split` even when the midpoint rounds down to min.
        let split = Split {
            axis,
            value: if midpoint > min { midpoint } else { max },
        };
        let mut children = Box::new(core::array::from_fn(|_| {
            Self::with_capacity(self.bounds.len(), self.capacity)
        }));
        let Node::Leaf(entries) = &mut self.node else {
            unreachable!()
        };
        for (point, data) in core::mem::take(entries) {
            children[split.side(point.as_ref())].insert(point, data);
        }
        self.node = Node::Stem { split, children };
    }

    /// Remove every occurrence of this point and value.
    pub fn remove(&mut self, point: &U, data: &T) -> Result<usize, ErrorKind>
    where
        T: PartialEq,
        U: PartialEq,
    {
        self.check_point(point.as_ref())?;
        Ok(self.remove_unchecked(point, data))
    }

    fn remove_unchecked(&mut self, point: &U, data: &T) -> usize
    where
        T: PartialEq,
        U: PartialEq,
    {
        let removed = match &mut self.node {
            Node::Stem { split, children } => children[split.side(point.as_ref())].remove_unchecked(point, data),
            Node::Leaf(entries) => {
                entries.retain(|(p, d)| p != point || d != data);
                self.size - entries.len()
            }
        };
        self.size -= removed;
        removed
    }

    // === Distance queries ===

    /// Return up to `num` nearest neighbors in increasing distance order.
    pub fn nearest<F>(&self, point: &[A], num: usize, distance: &F) -> Result<Vec<(A, &T)>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.nearest_within_radius(point, num, A::infinity(), distance)
    }

    /// Return the nearest `num` matches whose distance is at most `radius`, closest first.
    pub fn nearest_within_radius<F>(
        &self,
        point: &[A],
        num: usize,
        radius: A,
        distance: &F,
    ) -> Result<Vec<(A, &T)>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        let num = num.min(self.size);
        if num == 0 {
            return Ok(Vec::new());
        }
        let mut best = BinaryHeap::with_capacity(num);
        self.visit(point, distance, radius, |dist, value, limit| {
            let item = HeapElement {
                distance: dist,
                element: value,
            };
            if best.len() < num {
                best.push(item);
            } else if item < *best.peek().unwrap() {
                best.pop();
                best.push(item);
            }
            if best.len() == num {
                *limit = best.peek().unwrap().distance;
            }
        });
        Ok(best.into_sorted_vec().into_iter().map(Into::into).collect())
    }

    /// Return all matches in arbitrary order, including points at `radius`.
    pub fn within<F>(&self, point: &[A], radius: A, distance: &F) -> Result<Vec<(A, &T)>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        let mut matches = Vec::new();
        self.visit(point, distance, radius, |dist, value, _| matches.push((dist, value)));
        Ok(matches)
    }

    /// Count matches without collecting them.
    pub fn within_count<F>(&self, point: &[A], radius: A, distance: &F) -> Result<usize, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        let mut count = 0;
        self.visit(point, distance, radius, |_, _, _| count += 1);
        Ok(count)
    }

    fn visit<'a, F>(&'a self, point: &[A], distance: &F, mut limit: A, mut visit: impl FnMut(A, &'a T, &mut A))
    where
        F: Fn(&[A], &[A]) -> A,
    {
        let mut scratch = Scratch::new();
        let mut pending: StackVec<(A, &'a Self), 64> = StackVec::new((A::zero(), self));
        let mut curr = self;
        loop {
            match &curr.node {
                Node::Stem { split, children } => {
                    let near = split.side(point);
                    let far = &children[1 - near];
                    let lower = distance_to_space(point, &far.bounds, distance, &mut scratch);
                    if lower <= limit {
                        pending.push((lower, far));
                    }
                    curr = &children[near];
                }
                Node::Leaf(entries) => {
                    for (p, value) in entries {
                        let dist = distance(point, p.as_ref());
                        if dist <= limit {
                            visit(dist, value, &mut limit);
                        }
                    }
                    // A nearer leaf may have tightened the cutoff since this subtree was queued.
                    loop {
                        let Some((lower, next)) = pending.pop() else { return };
                        if lower <= limit {
                            curr = next;
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Iterate in increasing distance order.
    pub fn iter_nearest<'a, F>(
        &'a self,
        point: &'a [A],
        distance: &'a F,
    ) -> Result<NearestIter<'a, A, T, U, F>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.iter_nearest_within_radius(point, A::infinity(), distance)
    }

    /// Iterate in increasing distance order up to and including `radius`.
    pub fn iter_nearest_within_radius<'a, F>(
        &'a self,
        point: &'a [A],
        radius: A,
        distance: &'a F,
    ) -> Result<NearestIter<'a, A, T, U, F>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        Ok(NearestIter {
            point,
            distance,
            radius,
            pending: BinaryHeap::from([HeapElement {
                distance: A::zero(),
                element: self,
            }]),
            evaluated: BinaryHeap::new(),
            scratch: Vec::new(),
        })
    }

    /// Iterate over mutable values in increasing distance order.
    pub fn iter_nearest_mut<'a, F>(
        &'a mut self,
        point: &'a [A],
        distance: &'a F,
    ) -> Result<NearestIterMut<'a, A, T, U, F>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.iter_nearest_within_radius_mut(point, A::infinity(), distance)
    }

    /// Iterate over mutable values in increasing distance order up to and including `radius`.
    pub fn iter_nearest_within_radius_mut<'a, F>(
        &'a mut self,
        point: &'a [A],
        radius: A,
        distance: &'a F,
    ) -> Result<NearestIterMut<'a, A, T, U, F>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        Ok(NearestIterMut {
            point,
            distance,
            radius,
            pending: BinaryHeap::from([HeapElement {
                distance: A::zero(),
                element: self,
            }]),
            evaluated: BinaryHeap::new(),
            scratch: Vec::new(),
        })
    }

    /// Return values inside the closed, axis-aligned box in arbitrary order.
    pub fn bounding_box(&self, min: &[A], max: &[A]) -> Result<Vec<&T>, ErrorKind> {
        self.check_point(min)?;
        self.check_point(max)?;
        let mut matches = Vec::new();
        let mut pending: StackVec<&Self, 64> = StackVec::new(self);
        pending.push(self);
        while let Some(curr) = pending.pop() {
            match &curr.node {
                Node::Leaf(entries) => {
                    for (point, value) in entries {
                        if point
                            .as_ref()
                            .iter()
                            .enumerate()
                            .all(|(i, &x)| min[i] <= x && x <= max[i])
                        {
                            matches.push(value);
                        }
                    }
                }
                Node::Stem { split, children } => {
                    let axis = split.axis;
                    let [left, right] = children.as_ref();
                    if min[axis] <= left.bounds[axis].1 {
                        pending.push(left);
                    }
                    if max[axis] >= right.bounds[axis].0 {
                        pending.push(right);
                    }
                }
            }
        }
        Ok(matches)
    }

    fn check_point(&self, point: &[A]) -> Result<(), ErrorKind> {
        if self.bounds.len() != point.len() {
            return Err(ErrorKind::WrongDimension);
        }
        if point.iter().any(|x| !x.is_finite()) {
            return Err(ErrorKind::NonFiniteCoordinate);
        }
        Ok(())
    }
}

/// Stack-backed LIFO stack with a heap overflow, preserving push/pop order exactly.
struct StackVec<T: Copy, const N: usize> {
    items: [T; N],
    len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> StackVec<T, N> {
    /// Create an empty stack; `fill` initializes the backing slots.
    fn new(fill: T) -> Self {
        Self {
            items: [fill; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, item: T) {
        if self.len < N {
            self.items[self.len] = item;
            self.len += 1;
        } else {
            self.overflow.push(item);
        }
    }

    fn pop(&mut self) -> Option<T> {
        if let Some(item) = self.overflow.pop() {
            Some(item)
        } else {
            self.len = self.len.checked_sub(1)?;
            Some(self.items[self.len])
        }
    }
}

/// Stack buffer for clamped query points, spilling to the heap past 16 dimensions.
struct Scratch<A: FloatCore> {
    stack: [A; 16],
    heap: Vec<A>,
}

impl<A: FloatCore> Scratch<A> {
    fn new() -> Self {
        Self {
            stack: [A::zero(); 16],
            heap: Vec::new(),
        }
    }
}

trait ScratchBuffer<A: FloatCore> {
    /// Return a buffer of exactly `dims` elements for clamping.
    fn buffer(&mut self, dims: usize) -> &mut [A];
}

impl<A: FloatCore> ScratchBuffer<A> for Vec<A> {
    fn buffer(&mut self, dims: usize) -> &mut [A] {
        self.clear();
        self.resize(dims, A::zero());
        self
    }
}

impl<A: FloatCore> ScratchBuffer<A> for Scratch<A> {
    fn buffer(&mut self, dims: usize) -> &mut [A] {
        if dims <= self.stack.len() {
            &mut self.stack[..dims]
        } else {
            self.heap.clear();
            self.heap.resize(dims, A::zero());
            &mut self.heap
        }
    }
}

fn distance_to_space<A: FloatCore, S: ScratchBuffer<A>>(
    point: &[A],
    bounds: &[(A, A)],
    distance: &impl Fn(&[A], &[A]) -> A,
    scratch: &mut S,
) -> A {
    let dims = point.len().min(bounds.len());
    let buffer = scratch.buffer(dims);
    for ((slot, &x), &(min, max)) in buffer.iter_mut().zip(point).zip(bounds) {
        *slot = x.max(min).min(max);
    }
    distance(point, buffer)
}

// === Lazy nearest queries ===

// Both iterators descend through disjoint children. Only the borrow of each node and value differs.
macro_rules! nearest_iter {
    ($name:ident $(, $mutable:tt)?) => {
        pub struct $name<'a, A: FloatCore, T, U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A> {
            point: &'a [A],
            distance: &'a F,
            radius: A,
            pending: BinaryHeap<HeapElement<A, &'a $($mutable)? KdTree<A, T, U>>>,
            evaluated: BinaryHeap<HeapElement<A, &'a $($mutable)? T>>,
            scratch: Vec<A>,
        }

        impl<'a, A: FloatCore, T, U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A> Iterator for $name<'a, A, T, U, F> {
            type Item = (A, &'a $($mutable)? T);

            fn next(&mut self) -> Option<Self::Item> {
                // Negated distances make both heaps pop the closest item first.
                while let Some(next) = self.pending.peek() {
                    if -next.distance > self.radius || self.evaluated.peek().is_some_and(|e| e.distance > next.distance) {
                        break;
                    }
                    let mut curr = self.pending.pop().unwrap().element;
                    loop {
                        match & $($mutable)? curr.node {
                            Node::Stem { split, children } => {
                                let [left, right] = & $($mutable)? **children;
                                let (near, far) = if split.side(self.point) == 0 { (left, right) } else { (right, left) };
                                let lower = distance_to_space(self.point, &far.bounds, self.distance, &mut self.scratch);
                                if lower <= self.radius {
                                    self.pending.push(HeapElement { distance: -lower, element: far });
                                }
                                curr = near;
                            }
                            Node::Leaf(entries) => {
                                for (point, value) in entries {
                                    let dist = (self.distance)(self.point, point.as_ref());
                                    if dist <= self.radius {
                                        self.evaluated.push(HeapElement { distance: -dist, element: value });
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                self.evaluated.pop().map(|item| (-item.distance, item.element))
            }
        }
    };
}

nearest_iter!(NearestIter);
nearest_iter!(NearestIterMut, mut);

#[cfg(test)]
mod tests {
    use super::{KdTree, Node, Vec, distance_to_space};

    #[test]
    fn stack_vec_preserves_lifo_order_across_overflow() {
        let mut stack: super::StackVec<usize, 64> = super::StackVec::new(0);
        let mut expected = Vec::new();
        for round in 0..3 {
            for i in 0..(100 + round * 20) {
                let item = round * 1000 + i;
                stack.push(item);
                expected.push(item);
            }
            while let Some(item) = expected.pop() {
                assert_eq!(stack.pop(), Some(item));
            }
        }
        assert_eq!(stack.pop(), None);
        assert_eq!(stack.pop(), None);
    }

    #[test]
    fn it_holds_onto_capacity_before_splitting() {
        let mut tree = KdTree::with_capacity(1, 2);
        tree.add([0.0], 0).unwrap();
        tree.add([1.0], 1).unwrap();
        assert_eq!(tree.size(), 2);
        assert!(matches!(tree.node, Node::Leaf(_)));

        tree.add([2.0], 2).unwrap();
        assert_eq!(tree.size(), 3);
        assert!(matches!(tree.node, Node::Stem { .. }));
    }

    #[test]
    fn test_normal_distance_to_space() {
        use crate::distance::squared_euclidean;
        let dis = distance_to_space(&[0.0, 0.0], &[(1.0, 2.0); 2], &squared_euclidean, &mut Vec::new());
        assert_eq!(dis, 2.0);
    }

    #[test]
    fn test_distance_outside_inf() {
        use crate::distance::squared_euclidean;
        let dis = distance_to_space(
            &[0.0, 0.0],
            &[(1.0, f64::INFINITY); 2],
            &squared_euclidean,
            &mut Vec::new(),
        );
        assert_eq!(dis, 2.0);
    }

    #[test]
    fn test_distance_inside_inf() {
        use crate::distance::squared_euclidean;
        let dis = distance_to_space(
            &[2.0, 2.0],
            &[(f64::NEG_INFINITY, f64::INFINITY); 2],
            &squared_euclidean,
            &mut Vec::new(),
        );
        assert_eq!(dis, 0.0);
    }

    #[test]
    fn test_distance_inside_normal() {
        use crate::distance::squared_euclidean;
        let dis = distance_to_space(&[2.0, 2.0], &[(0.0, 3.0); 2], &squared_euclidean, &mut Vec::new());
        assert_eq!(dis, 0.0);
    }

    #[test]
    fn distance_to_half_space() {
        use crate::distance::squared_euclidean;
        let dis = distance_to_space(
            &[-2.0, 0.0],
            &[(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
            &squared_euclidean,
            &mut Vec::new(),
        );
        assert_eq!(dis, 4.0);
    }

    #[test]
    fn test_in_bounding_box_via_bounding_box() {
        let mut tree: KdTree<f64, i32, [f64; 2]> = KdTree::new(2);
        tree.add([1.0, 1.0], 1).unwrap();
        tree.add([0.5, 0.5], 2).unwrap();
        tree.add([2.0, 2.0], 3).unwrap();

        // Test bounding box that includes first two points
        let result = tree.bounding_box(&[0.0, 0.0], &[1.5, 1.5]).unwrap();
        assert_eq!(result.len(), 2);

        // Test bounding box that includes only one point
        let result = tree.bounding_box(&[1.0, 1.0], &[1.0, 1.0]).unwrap();
        assert_eq!(result.len(), 1);

        // Test bounding box that includes no points
        let result = tree.bounding_box(&[2.5, 2.5], &[3.0, 3.0]).unwrap();
        assert_eq!(result.len(), 0);
    }
}
