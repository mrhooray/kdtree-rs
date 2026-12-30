# kdtree [![rust](https://github.com/mrhooray/kdtree-rs/actions/workflows/rust.yaml/badge.svg)](https://github.com/mrhooray/kdtree-rs/actions/workflows/rust.yaml) [![crates.io](https://img.shields.io/crates/v/kdtree.svg)](https://crates.io/crates/kdtree) [![docs](https://docs.rs/kdtree/badge.svg)](https://docs.rs/kdtree) [![license](https://img.shields.io/crates/l/kdtree.svg?maxAge=2592000)](https://github.com/mrhooray/kdtree-rs#license)

> K-dimensional tree in Rust for fast geospatial indexing and nearest neighbors lookup

- [Crate](https://crates.io/crates/kdtree)
- [Documentation](https://docs.rs/kdtree)
- [Usage](#usage)
- [Benchmark](#benchmark)
- [License](#license)

## Usage

Add `kdtree` to `Cargo.toml`

```toml
[dependencies]
kdtree = "0.9.0"
```

`kdtree` works in `std` and `no_std` applications without extra features.
`no_std` targets need a global allocator, including when using `serialize`.

If you're upgrading from 0.9, `f32` and `f64` calls are unchanged. Generic
callers need `T: num_traits::float::FloatCore` instead of `T: num_traits::Float`.
Keep both bounds if your code also needs `Float` methods.

Add points to kdtree and query nearest n points with distance function

```rust
use kdtree::KdTree;
use kdtree::ErrorKind;
use kdtree::distance::squared_euclidean;

let a: ([f64; 2], usize) = ([0f64, 0f64], 0);
let b: ([f64; 2], usize) = ([1f64, 1f64], 1);
let c: ([f64; 2], usize) = ([2f64, 2f64], 2);
let d: ([f64; 2], usize) = ([3f64, 3f64], 3);

let dimensions = 2;
let mut kdtree = KdTree::new(dimensions);

kdtree.add(&a.0, a.1).unwrap();
kdtree.add(&b.0, b.1).unwrap();
kdtree.add(&c.0, c.1).unwrap();
kdtree.add(&d.0, d.1).unwrap();

assert_eq!(kdtree.size(), 4);
assert_eq!(
    kdtree.nearest(&a.0, 0, &squared_euclidean).unwrap(),
    vec![]
);
assert_eq!(
    kdtree.nearest(&a.0, 1, &squared_euclidean).unwrap(),
    vec![(0f64, &0)]
);
assert_eq!(
    kdtree.nearest(&a.0, 2, &squared_euclidean).unwrap(),
    vec![(0f64, &0), (2f64, &1)]
);
assert_eq!(
    kdtree.nearest(&a.0, 3, &squared_euclidean).unwrap(),
    vec![(0f64, &0), (2f64, &1), (8f64, &2)]
);
assert_eq!(
    kdtree.nearest(&a.0, 4, &squared_euclidean).unwrap(),
    vec![(0f64, &0), (2f64, &1), (8f64, &2), (18f64, &3)]
);
assert_eq!(
    kdtree.nearest(&a.0, 5, &squared_euclidean).unwrap(),
    vec![(0f64, &0), (2f64, &1), (8f64, &2), (18f64, &3)]
);
assert_eq!(
    kdtree.nearest(&b.0, 4, &squared_euclidean).unwrap(),
    vec![(0f64, &1), (2f64, &0), (2f64, &2), (8f64, &3)]
);
```

## Migrating from 0.8

- `nearest_within_radius`, `iter_nearest_within_radius`, and `iter_nearest_within_radius_mut` now take `r` instead of `Some(r)`. For `None`, use `nearest`, `iter_nearest`, or `iter_nearest_mut` instead.
- Bounded and unbounded iterators now share the types `NearestIter` and `NearestIterMut`.
- If you enabled `serde` or `serde_derive` on `kdtree` in `Cargo.toml`, use `features = ["serialize"]` instead.
- The `serialize` format changed. Rebuild trees from the original points and values before saving in 0.9; 0.8 snapshots cannot be loaded directly.

## Benchmark

Criterion estimates on Apple M4 with 3D points, leaf capacity 16, and squared Euclidean distance:

| Operation | Points | Time |
| --- | ---: | ---: |
| Insert one point | 1,024 | 30 ns |
| Find 8 nearest neighbors | 1,024 | 306 ns |
| Find up to 8 neighbors within 0.02 | 1,024 | 215 ns |
| Collect matches within 0.1 | 2,048 | 812 ns |
| Collect matches within 0.2 | 2,048 | 1,457 ns |
| Count matches within 0.1 | 2,048 | 486 ns |
| Count matches within 0.2 | 2,048 | 908 ns |

```sh
cargo bench --bench bench -- '^bench_' --quick
```

Thanks [Eh2406](https://github.com/Eh2406) for various fixes and perf improvements.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
