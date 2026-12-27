use alloc::{boxed::Box, collections::BinaryHeap, vec, vec::Vec};
use core::fmt;
use core::mem::MaybeUninit;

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
    #[inline]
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
        let mut curr = self;
        loop {
            for ((min, max), &x) in curr.bounds.iter_mut().zip(point.as_ref()) {
                if x < *min {
                    *min = x;
                }
                if x > *max {
                    *max = x;
                }
            }
            curr.size += 1;
            if let Node::Leaf(entries) = &mut curr.node {
                entries.push((point, data));
                if entries.len() > curr.capacity {
                    curr.split();
                }
                return;
            }
            let Node::Stem { split, children } = &mut curr.node else {
                unreachable!()
            };
            curr = &mut children[split.side(point.as_ref())];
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
        let dims = self.bounds.len();
        let Node::Leaf(entries) = &mut self.node else {
            unreachable!()
        };
        let mut left_entries = core::mem::take(entries);
        let mut right_entries = Vec::with_capacity(self.capacity.max(left_entries.len().div_ceil(2)));
        let mut left_bounds = vec![(A::max_value(), A::min_value()); dims].into_boxed_slice();
        let mut right_bounds = vec![(A::max_value(), A::min_value()); dims].into_boxed_slice();
        for entry in left_entries.extract_if(.., |(point, _)| split.side(point.as_ref()) != 0) {
            update_bounds(&mut right_bounds, entry.0.as_ref());
            right_entries.push(entry);
        }
        for (point, _) in &left_entries {
            update_bounds(&mut left_bounds, point.as_ref());
        }
        let left = Self {
            capacity: self.capacity,
            size: left_entries.len(),
            bounds: left_bounds,
            node: Node::Leaf(left_entries),
        };
        let right = Self {
            capacity: self.capacity,
            size: right_entries.len(),
            bounds: right_bounds,
            node: Node::Leaf(right_entries),
        };
        self.node = Node::Stem {
            split,
            children: Box::new([left, right]),
        };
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
        if num == 1 {
            let visitor = self.visit(point, distance, radius, NearestOne { best: None });
            return Ok(match visitor.best {
                Some(hit) => vec![hit],
                None => Vec::new(),
            });
        }
        let init_cap = if radius.is_infinite() { num } else { num.min(64) };
        let mut best = self
            .visit(
                point,
                distance,
                radius,
                NearestK {
                    best: Vec::with_capacity(init_cap),
                    num,
                },
            )
            .best;
        let mut end = best.len();
        while end > 1 {
            end -= 1;
            best.swap(0, end);
            heap_sift_down(&mut best[..end], 0);
        }
        Ok(best)
    }

    /// Return all matches in arbitrary order, including points at `radius`.
    pub fn within<F>(&self, point: &[A], radius: A, distance: &F) -> Result<Vec<(A, &T)>, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        Ok(self.visit(point, distance, radius, WithinCollect(Vec::new())).0)
    }

    /// Count matches without collecting them.
    pub fn within_count<F>(&self, point: &[A], radius: A, distance: &F) -> Result<usize, ErrorKind>
    where
        F: Fn(&[A], &[A]) -> A,
    {
        self.check_point(point)?;
        Ok(self.visit(point, distance, radius, WithinCount(0)).0)
    }

    #[inline]
    fn visit<'a, F, V>(&'a self, point: &[A], distance: &F, limit: A, visitor: V) -> V
    where
        F: Fn(&[A], &[A]) -> A,
        V: QueryVisitor<'a, A, T>,
    {
        match point {
            [x0, x1] => self.visit_fixed(&[*x0, *x1], distance, limit, visitor),
            [x0, x1, x2] => self.visit_fixed(&[*x0, *x1, *x2], distance, limit, visitor),
            [x0, x1, x2, x3] => self.visit_fixed(&[*x0, *x1, *x2, *x3], distance, limit, visitor),
            [x0, x1, x2, x3, x4, x5, x6, x7] => {
                self.visit_fixed(&[*x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7], distance, limit, visitor)
            }
            _ => self.visit_dynamic(point, distance, limit, visitor),
        }
    }

    #[inline(never)]
    fn visit_fixed<'a, F, V, const D: usize>(&'a self, point: &[A; D], distance: &F, mut limit: A, mut visitor: V) -> V
    where
        F: Fn(&[A], &[A]) -> A,
        V: QueryVisitor<'a, A, T>,
    {
        let mut pending = SmallStack::<(A, &'a Self), STACK_DEPTH>::new();
        let mut curr = self;
        loop {
            match &curr.node {
                Node::Stem { split, children } => {
                    let near = split.side(point);
                    let far = &children[1 - near];
                    if far.size > 0 {
                        let lower = distance_to_space_fixed(point, &far.bounds, distance);
                        if lower <= limit {
                            pending.push((lower, far));
                        }
                    }
                    curr = &children[near];
                }
                Node::Leaf(entries) => {
                    visitor.visit_leaf(point.as_slice(), entries, distance, &mut limit);
                    // A nearer leaf may have tightened the cutoff since this subtree was queued.
                    loop {
                        let Some((lower, next)) = pending.pop() else {
                            return visitor;
                        };
                        if lower <= limit {
                            curr = next;
                            break;
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn visit_dynamic<'a, F, V>(&'a self, point: &[A], distance: &F, mut limit: A, mut visitor: V) -> V
    where
        F: Fn(&[A], &[A]) -> A,
        V: QueryVisitor<'a, A, T>,
    {
        let dims = point.len();
        let mut stack_buf = [A::zero(); STACK_DIMS];
        let mut heap_buf = if dims > STACK_DIMS {
            vec![A::zero(); dims]
        } else {
            Vec::new()
        };
        let scratch = if dims <= STACK_DIMS {
            &mut stack_buf[..dims]
        } else {
            &mut heap_buf[..dims]
        };
        let mut pending = SmallStack::<(A, &'a Self), STACK_DEPTH>::new();
        let mut curr = self;
        loop {
            match &curr.node {
                Node::Stem { split, children } => {
                    let near = split.side(point);
                    let far = &children[1 - near];
                    if far.size > 0 {
                        clamp_into(point, &far.bounds, scratch);
                        let lower = distance(point, scratch);
                        if lower <= limit {
                            pending.push((lower, far));
                        }
                    }
                    curr = &children[near];
                }
                Node::Leaf(entries) => {
                    visitor.visit_leaf(point, entries, distance, &mut limit);
                    // A nearer leaf may have tightened the cutoff since this subtree was queued.
                    loop {
                        let Some((lower, next)) = pending.pop() else {
                            return visitor;
                        };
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
            root: Some(self),
            pending: BinaryHeap::new(),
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
            root: Some(self),
            pending: BinaryHeap::new(),
            evaluated: BinaryHeap::new(),
            scratch: Vec::new(),
        })
    }

    /// Return values inside the closed, axis-aligned box in arbitrary order.
    pub fn bounding_box(&self, min: &[A], max: &[A]) -> Result<Vec<&T>, ErrorKind> {
        self.check_point(min)?;
        self.check_point(max)?;
        if self.size == 0 || min.iter().zip(max).any(|(&lo, &hi)| lo > hi) {
            return Ok(Vec::new());
        }
        Ok(match (min, max) {
            ([lo0, lo1], [hi0, hi1]) => self.bounding_box_fixed(&[*lo0, *lo1], &[*hi0, *hi1]),
            ([lo0, lo1, lo2], [hi0, hi1, hi2]) => self.bounding_box_fixed(&[*lo0, *lo1, *lo2], &[*hi0, *hi1, *hi2]),
            _ => self.bounding_box_dynamic(min, max),
        })
    }

    #[inline(never)]
    fn bounding_box_fixed<const D: usize>(&self, min: &[A; D], max: &[A; D]) -> Vec<&T> {
        let mut matches: Vec<&T> = Vec::new();
        let mut pending = SmallStack::<&Self, STACK_DEPTH>::new();
        pending.push(self);
        while let Some(curr) = pending.pop() {
            match &curr.node {
                Node::Leaf(entries) => {
                    matches.reserve(entries.len());
                    let mut len = matches.len();
                    let dst = matches.as_mut_ptr();
                    for (point, value) in entries {
                        let coords = point.as_ref();
                        let mut inside = coords.len() == D;
                        if inside {
                            for i in 0..D {
                                inside &= (min[i] <= coords[i]) & (coords[i] <= max[i]);
                            }
                        }
                        // SAFETY: `reserve(entries.len())` guarantees capacity for every element
                        // in `entries`, and `&T` is `Copy`.
                        unsafe {
                            dst.add(len).write(value);
                        }
                        len += usize::from(inside);
                    }
                    // SAFETY: all elements in `0..len` were initialized above.
                    unsafe {
                        matches.set_len(len);
                    }
                }
                Node::Stem { split, children } => {
                    let axis = split.axis;
                    let [left, right] = children.as_ref();
                    if left.size > 0
                        && min[axis] <= left.bounds[axis].1
                        && bounds_intersect_fixed(&left.bounds, min, max)
                    {
                        pending.push(left);
                    }
                    if right.size > 0
                        && max[axis] >= right.bounds[axis].0
                        && bounds_intersect_fixed(&right.bounds, min, max)
                    {
                        pending.push(right);
                    }
                }
            }
        }
        matches
    }

    #[inline(never)]
    fn bounding_box_dynamic(&self, min: &[A], max: &[A]) -> Vec<&T> {
        let mut matches = Vec::new();
        let mut pending = SmallStack::<&Self, STACK_DEPTH>::new();
        pending.push(self);
        while let Some(curr) = pending.pop() {
            match &curr.node {
                Node::Leaf(entries) => {
                    for (point, value) in entries {
                        if point
                            .as_ref()
                            .iter()
                            .zip(min)
                            .zip(max)
                            .all(|((&x, &lo), &hi)| lo <= x && x <= hi)
                        {
                            matches.push(value);
                        }
                    }
                }
                Node::Stem { split, children } => {
                    let axis = split.axis;
                    let [left, right] = children.as_ref();
                    if left.size > 0 && min[axis] <= left.bounds[axis].1 && bounds_intersect(&left.bounds, min, max) {
                        pending.push(left);
                    }
                    if right.size > 0 && max[axis] >= right.bounds[axis].0 && bounds_intersect(&right.bounds, min, max)
                    {
                        pending.push(right);
                    }
                }
            }
        }
        matches
    }

    #[inline]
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

const STACK_DIMS: usize = 16;
const STACK_DEPTH: usize = 64;

struct SmallStack<T: Copy, const N: usize> {
    inline: [MaybeUninit<T>; N],
    len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> SmallStack<T, N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [const { MaybeUninit::uninit() }; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: T) {
        if self.len < N {
            self.inline[self.len].write(item);
            self.len += 1;
        } else {
            self.overflow.push(item);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if !self.overflow.is_empty() {
            self.overflow.pop()
        } else if self.len > 0 {
            self.len -= 1;
            // SAFETY: `self.inline[..self.len]` was initialized by `push`, and `T: Copy`.
            Some(unsafe { self.inline[self.len].assume_init() })
        } else {
            None
        }
    }
}

#[inline(always)]
fn update_bounds<A: FloatCore>(bounds: &mut [(A, A)], coords: &[A]) {
    for ((min, max), &x) in bounds.iter_mut().zip(coords) {
        if x < *min {
            *min = x;
        }
        if x > *max {
            *max = x;
        }
    }
}

#[inline(always)]
fn heap_sift_up<A: FloatCore, T: Copy>(heap: &mut [(A, T)], mut idx: usize) {
    let item = heap[idx];
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if item.0 > heap[parent].0 {
            heap[idx] = heap[parent];
            idx = parent;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

#[inline(always)]
fn heap_sift_down<A: FloatCore, T: Copy>(heap: &mut [(A, T)], mut idx: usize) {
    let len = heap.len();
    let item = heap[idx];
    loop {
        let mut child = (idx << 1) + 1;
        if child >= len {
            break;
        }
        let right = child + 1;
        if right < len && heap[right].0 >= heap[child].0 {
            child = right;
        }
        if heap[child].0 > item.0 {
            heap[idx] = heap[child];
            idx = child;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

#[inline(always)]
fn heap_replace_root<A: FloatCore, T: Copy>(heap: &mut [(A, T)], item: (A, T)) {
    let len = heap.len();
    let mut hole = 0;
    loop {
        let mut child = (hole << 1) + 1;
        if child >= len {
            break;
        }
        let right = child + 1;
        if right < len && heap[right].0 >= heap[child].0 {
            child = right;
        }
        heap[hole] = heap[child];
        hole = child;
    }
    while hole > 0 {
        let parent = (hole - 1) >> 1;
        if item.0 > heap[parent].0 {
            heap[hole] = heap[parent];
            hole = parent;
        } else {
            break;
        }
    }
    heap[hole] = item;
}

trait QueryVisitor<'a, A, T> {
    fn visit_leaf<U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A>(
        &mut self,
        point: &[A],
        entries: &'a [(U, T)],
        distance: &F,
        limit: &mut A,
    );
}

struct NearestOne<'a, A, T> {
    best: Option<(A, &'a T)>,
}

impl<'a, A: FloatCore, T> QueryVisitor<'a, A, T> for NearestOne<'a, A, T> {
    #[inline(always)]
    fn visit_leaf<U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A>(
        &mut self,
        point: &[A],
        entries: &'a [(U, T)],
        distance: &F,
        limit: &mut A,
    ) {
        let mut lim = *limit;
        for (p, value) in entries {
            let dist = distance(point, p.as_ref());
            if dist <= lim && (self.best.is_none() || dist < lim) {
                self.best = Some((dist, value));
                lim = dist;
            }
        }
        *limit = lim;
    }
}

struct NearestK<'a, A, T> {
    best: Vec<(A, &'a T)>,
    num: usize,
}

impl<'a, A: FloatCore, T> QueryVisitor<'a, A, T> for NearestK<'a, A, T> {
    #[inline(always)]
    fn visit_leaf<U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A>(
        &mut self,
        point: &[A],
        entries: &'a [(U, T)],
        distance: &F,
        limit: &mut A,
    ) {
        let mut lim = *limit;
        for (p, value) in entries {
            let dist = distance(point, p.as_ref());
            if dist <= lim {
                if self.best.len() < self.num {
                    let idx = self.best.len();
                    self.best.push((dist, value));
                    heap_sift_up(&mut self.best, idx);
                    if self.best.len() == self.num {
                        lim = self.best[0].0;
                    }
                } else if dist < self.best[0].0 {
                    heap_replace_root(&mut self.best, (dist, value));
                    lim = self.best[0].0;
                }
            }
        }
        *limit = lim;
    }
}

struct WithinCollect<'a, A, T>(Vec<(A, &'a T)>);

impl<'a, A: FloatCore, T> QueryVisitor<'a, A, T> for WithinCollect<'a, A, T> {
    #[inline(always)]
    fn visit_leaf<U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A>(
        &mut self,
        point: &[A],
        entries: &'a [(U, T)],
        distance: &F,
        limit: &mut A,
    ) {
        let lim = *limit;
        self.0.reserve(entries.len());
        let mut len = self.0.len();
        let dst = self.0.as_mut_ptr();
        for (p, value) in entries {
            let dist = distance(point, p.as_ref());
            // SAFETY: `reserve(entries.len())` guarantees capacity for every element in `entries`.
            // `(A, &'a T)` is `Copy`, so leaving the final rejected write past `len` cannot leak.
            unsafe {
                dst.add(len).write((dist, value));
            }
            len += usize::from(dist <= lim);
        }
        // SAFETY: all elements in `0..len` were initialized before `len` was incremented.
        unsafe {
            self.0.set_len(len);
        }
    }
}

struct WithinCount(usize);

impl<'a, A: FloatCore, T> QueryVisitor<'a, A, T> for WithinCount {
    #[inline(always)]
    fn visit_leaf<U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A>(
        &mut self,
        point: &[A],
        entries: &'a [(U, T)],
        distance: &F,
        limit: &mut A,
    ) {
        let lim = *limit;
        let mut count = self.0;
        for (p, _) in entries {
            count += usize::from(distance(point, p.as_ref()) <= lim);
        }
        self.0 = count;
    }
}

#[inline(always)]
fn bounds_intersect_fixed<A: FloatCore, const D: usize>(bounds: &[(A, A)], min: &[A; D], max: &[A; D]) -> bool {
    if let Ok(bounds) = <&[(A, A); D]>::try_from(bounds) {
        (0..D).all(|i| min[i] <= bounds[i].1 && bounds[i].0 <= max[i])
    } else {
        bounds_intersect(bounds, min, max)
    }
}

#[inline]
fn bounds_intersect<A: FloatCore>(bounds: &[(A, A)], min: &[A], max: &[A]) -> bool {
    bounds
        .iter()
        .zip(min)
        .zip(max)
        .all(|((&(bmin, bmax), &lo), &hi)| lo <= bmax && bmin <= hi)
}

#[inline]
fn clamp_coord<A: FloatCore>(x: A, (min, max): (A, A)) -> A {
    let clamped = if x > min { x } else { min };
    if clamped < max { clamped } else { max }
}

#[inline]
fn clamp_into<A: FloatCore>(point: &[A], bounds: &[(A, A)], dst: &mut [A]) {
    for ((slot, &x), &bound) in dst.iter_mut().zip(point).zip(bounds) {
        *slot = clamp_coord(x, bound);
    }
}

#[inline(always)]
fn distance_to_space_fixed<A: FloatCore, const D: usize>(
    point: &[A; D],
    bounds: &[(A, A)],
    distance: &impl Fn(&[A], &[A]) -> A,
) -> A {
    debug_assert_eq!(bounds.len(), D);
    if let Ok(bounds) = <&[(A, A); D]>::try_from(bounds) {
        let clamped: [A; D] = core::array::from_fn(|i| clamp_coord(point[i], bounds[i]));
        distance(point.as_slice(), clamped.as_slice())
    } else {
        let mut clamped = [A::zero(); D];
        let len = D.min(bounds.len());
        clamp_into(&point[..len], &bounds[..len], &mut clamped[..len]);
        distance(point.as_slice(), &clamped[..len])
    }
}

#[cfg(test)]
fn distance_to_space<A: FloatCore>(
    point: &[A],
    bounds: &[(A, A)],
    distance: &impl Fn(&[A], &[A]) -> A,
    scratch: &mut Vec<A>,
) -> A {
    match point {
        [x0, x1] if bounds.len() == 2 => distance_to_space_fixed(&[*x0, *x1], bounds, distance),
        [x0, x1, x2] if bounds.len() == 3 => distance_to_space_fixed(&[*x0, *x1, *x2], bounds, distance),
        [x0, x1, x2, x3] if bounds.len() == 4 => distance_to_space_fixed(&[*x0, *x1, *x2, *x3], bounds, distance),
        [x0, x1, x2, x3, x4, x5, x6, x7] if bounds.len() == 8 => {
            distance_to_space_fixed(&[*x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7], bounds, distance)
        }
        _ => {
            let len = point.len().min(bounds.len());
            if len <= STACK_DIMS {
                let mut buf = [A::zero(); STACK_DIMS];
                let clamped = &mut buf[..len];
                clamp_into(&point[..len], &bounds[..len], clamped);
                distance(point, clamped)
            } else {
                if scratch.len() != len {
                    scratch.resize(len, A::zero());
                }
                clamp_into(&point[..len], &bounds[..len], scratch);
                distance(point, scratch)
            }
        }
    }
}

// === Lazy nearest queries ===

// Both iterators descend through disjoint children. Only the borrow of each node and value differs.
macro_rules! nearest_iter {
    ($name:ident $(, $mutable:tt)?) => {
        pub struct $name<'a, A: FloatCore, T, U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A> {
            point: &'a [A],
            distance: &'a F,
            radius: A,
            root: Option<&'a $($mutable)? KdTree<A, T, U>>,
            pending: BinaryHeap<HeapElement<A, &'a $($mutable)? KdTree<A, T, U>>>,
            evaluated: BinaryHeap<HeapElement<A, &'a $($mutable)? T>>,
            scratch: Vec<A>,
        }

        impl<'a, A: FloatCore, T, U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A> $name<'a, A, T, U, F> {
            #[inline(never)]
            fn next_fixed<const D: usize>(&mut self, point: &[A; D]) -> Option<(A, &'a $($mutable)? T)> {
                // Negated distances make both heaps pop the closest item first.
                loop {
                    let mut curr = if let Some(root) = self.root.take() {
                        if self.radius.is_nan() || A::zero() > self.radius {
                            break;
                        }
                        root
                    } else {
                        let Some(next) = self.pending.peek() else {
                            break;
                        };
                        if -next.distance > self.radius
                            || self.evaluated.peek().is_some_and(|e| e.distance > next.distance)
                        {
                            break;
                        }
                        self.pending.pop().unwrap().element
                    };
                    loop {
                        match & $($mutable)? curr.node {
                            Node::Stem { split, children } => {
                                let [left, right] = & $($mutable)? **children;
                                let (near, far) = if split.side(point) == 0 { (left, right) } else { (right, left) };
                                if far.size > 0 {
                                    let lower = distance_to_space_fixed(point, &far.bounds, self.distance);
                                    if lower <= self.radius {
                                        if self.pending.capacity() == 0 {
                                            self.pending.reserve(16);
                                        }
                                        self.pending.push(HeapElement {
                                            distance: -lower,
                                            element: far,
                                        });
                                    }
                                }
                                curr = near;
                            }
                            Node::Leaf(entries) => {
                                self.evaluated.reserve(entries.len());
                                for (p, value) in entries {
                                    let dist = (self.distance)(point.as_slice(), p.as_ref());
                                    if dist <= self.radius {
                                        self.evaluated.push(HeapElement {
                                            distance: -dist,
                                            element: value,
                                        });
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                self.evaluated.pop().map(|item| (-item.distance, item.element))
            }

            #[inline(never)]
            fn next_dynamic(&mut self) -> Option<(A, &'a $($mutable)? T)> {
                // Negated distances make both heaps pop the closest item first.
                loop {
                    let mut curr = if let Some(root) = self.root.take() {
                        if self.radius.is_nan() || A::zero() > self.radius {
                            break;
                        }
                        root
                    } else {
                        let Some(next) = self.pending.peek() else {
                            break;
                        };
                        if -next.distance > self.radius
                            || self.evaluated.peek().is_some_and(|e| e.distance > next.distance)
                        {
                            break;
                        }
                        self.pending.pop().unwrap().element
                    };
                    let dims = self.point.len();
                    if dims > STACK_DIMS && self.scratch.len() != dims {
                        self.scratch.resize(dims, A::zero());
                    }
                    let mut stack_buf = [A::zero(); STACK_DIMS];
                    loop {
                        match & $($mutable)? curr.node {
                            Node::Stem { split, children } => {
                                let [left, right] = & $($mutable)? **children;
                                let (near, far) =
                                    if split.side(self.point) == 0 { (left, right) } else { (right, left) };
                                if far.size > 0 {
                                    let clamped = if dims <= STACK_DIMS {
                                        &mut stack_buf[..dims]
                                    } else {
                                        &mut self.scratch[..dims]
                                    };
                                    clamp_into(self.point, &far.bounds, clamped);
                                    let lower = (self.distance)(self.point, clamped);
                                    if lower <= self.radius {
                                        if self.pending.capacity() == 0 {
                                            self.pending.reserve(16);
                                        }
                                        self.pending.push(HeapElement {
                                            distance: -lower,
                                            element: far,
                                        });
                                    }
                                }
                                curr = near;
                            }
                            Node::Leaf(entries) => {
                                self.evaluated.reserve(entries.len());
                                for (p, value) in entries {
                                    let dist = (self.distance)(self.point, p.as_ref());
                                    if dist <= self.radius {
                                        self.evaluated.push(HeapElement {
                                            distance: -dist,
                                            element: value,
                                        });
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

        impl<'a, A: FloatCore, T, U: AsRef<[A]>, F: Fn(&[A], &[A]) -> A> Iterator for $name<'a, A, T, U, F> {
            type Item = (A, &'a $($mutable)? T);

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                if self.root.is_none()
                    && self.pending.peek().is_none_or(|next| {
                        -next.distance > self.radius
                            || self.evaluated.peek().is_some_and(|e| e.distance > next.distance)
                    })
                {
                    return self.evaluated.pop().map(|item| (-item.distance, item.element));
                }
                match self.point {
                    [x0, x1] => self.next_fixed(&[*x0, *x1]),
                    [x0, x1, x2] => self.next_fixed(&[*x0, *x1, *x2]),
                    [x0, x1, x2, x3] => self.next_fixed(&[*x0, *x1, *x2, *x3]),
                    [x0, x1, x2, x3, x4, x5, x6, x7] => {
                        self.next_fixed(&[*x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7])
                    }
                    _ => self.next_dynamic(),
                }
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
