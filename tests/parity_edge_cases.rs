use kdtree::KdTree;
use kdtree::distance::squared_euclidean;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn manhattan(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).sum()
}

fn chebyshev(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max)
}

fn weighted_l2(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| {
            let d = *x - *y;
            ((i + 1) as f64) * d * d
        })
        .sum()
}

fn assert_query_parity<F>(dims: usize, n: usize, capacity: usize, seed: u64, radius: f64, distance: &F)
where
    F: Fn(&[f64], &[f64]) -> f64,
{
    let mut rng = Rng::new(seed);
    let points: Vec<(Vec<f64>, usize)> = (0..n)
        .map(|id| ((0..dims).map(|_| rng.next_f64()).collect(), id))
        .collect();
    let queries: Vec<Vec<f64>> = (0..8).map(|_| (0..dims).map(|_| rng.next_f64()).collect()).collect();

    let mut tree = KdTree::with_capacity(dims, capacity);
    for (p, id) in &points {
        tree.add(p.clone(), *id).unwrap();
    }

    for q in &queries {
        let mut expected_all: Vec<(f64, usize)> = points.iter().map(|(p, id)| (distance(q, p), *id)).collect();
        expected_all.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for k in [0, 1, 2, 5, 16, n + 4] {
            let got: Vec<(f64, usize)> = tree
                .nearest(q, k, distance)
                .unwrap()
                .into_iter()
                .map(|(d, &id)| (d, id))
                .collect();
            assert_eq!(got.len(), k.min(n), "dims={dims} k={k}");
            for (g, e) in got.iter().zip(expected_all.iter()) {
                assert_eq!(g.0.to_bits(), e.0.to_bits(), "dims={dims} k={k}");
                assert_eq!(g.1, e.1, "dims={dims} k={k}");
            }
        }

        let expected_within: Vec<(f64, usize)> = expected_all.iter().copied().filter(|&(d, _)| d <= radius).collect();

        for k in [0, 1, 4, 32] {
            let got: Vec<(f64, usize)> = tree
                .nearest_within_radius(q, k, radius, distance)
                .unwrap()
                .into_iter()
                .map(|(d, &id)| (d, id))
                .collect();
            let want = &expected_within[..k.min(expected_within.len())];
            assert_eq!(got.len(), want.len(), "dims={dims} k={k} radius={radius}");
            for (g, e) in got.iter().zip(want) {
                assert_eq!(g.0.to_bits(), e.0.to_bits());
                assert_eq!(g.1, e.1);
            }
        }

        let mut got_within: Vec<(f64, usize)> = tree
            .within(q, radius, distance)
            .unwrap()
            .into_iter()
            .map(|(d, &id)| (d, id))
            .collect();
        got_within.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(got_within, expected_within, "within mismatch dims={dims}");
        assert_eq!(
            tree.within_count(q, radius, distance).unwrap(),
            expected_within.len(),
            "within_count mismatch dims={dims}"
        );

        let iter_all: Vec<(f64, usize)> = tree
            .iter_nearest(q, distance)
            .unwrap()
            .take(12)
            .map(|(d, &id)| (d, id))
            .collect();
        assert_eq!(iter_all, expected_all[..12.min(n)], "iter_nearest mismatch dims={dims}");

        let iter_rad: Vec<(f64, usize)> = tree
            .iter_nearest_within_radius(q, radius, distance)
            .unwrap()
            .map(|(d, &id)| (d, id))
            .collect();
        assert_eq!(
            iter_rad, expected_within,
            "iter_nearest_within_radius mismatch dims={dims}"
        );
    }
}

#[test]
fn parity_across_low_medium_and_high_dimensions() {
    // Covers fixed-D paths (2, 3, 4, 8), stack-buffer path (1, 5, 16), and heap-scratch path (17, 24, 32).
    for &(dims, radius) in &[
        (1, 0.2),
        (2, 0.15),
        (3, 0.25),
        (4, 0.4),
        (5, 0.6),
        (8, 1.2),
        (16, 2.8),
        (17, 3.0),
        (24, 4.5),
        (32, 6.0),
    ] {
        assert_query_parity(dims, 120, 8, 1000 + dims as u64, radius, &squared_euclidean);
    }
}

#[test]
fn parity_with_custom_non_euclidean_metrics() {
    for &(dims, l1_r, linf_r, wl2_r) in &[
        (2, 0.5, 0.35, 0.3),
        (3, 0.9, 0.45, 0.8),
        (8, 2.8, 0.65, 5.0),
        (24, 8.5, 0.75, 45.0),
    ] {
        assert_query_parity(dims, 100, 8, 2000 + dims as u64, l1_r, &manhattan);
        assert_query_parity(dims, 100, 8, 3000 + dims as u64, linf_r, &chebyshev);
        assert_query_parity(dims, 100, 8, 4000 + dims as u64, wl2_r, &weighted_l2);
    }
}

#[test]
fn bounding_box_parity_across_dimensions_and_inverted_bounds() {
    for dims in [1, 2, 3, 4, 8, 24] {
        let mut rng = Rng::new(5000 + dims as u64);
        let points: Vec<(Vec<f64>, usize)> = (0..150)
            .map(|id| ((0..dims).map(|_| rng.next_f64()).collect(), id))
            .collect();
        let mut tree = KdTree::with_capacity(dims, 8);
        for (p, id) in &points {
            tree.add(p.clone(), *id).unwrap();
        }

        let min = vec![0.2; dims];
        let max = vec![0.8; dims];
        let mut expected: Vec<usize> = points
            .iter()
            .filter(|(p, _)| p.iter().all(|&x| (0.2..=0.8).contains(&x)))
            .map(|&(_, id)| id)
            .collect();
        expected.sort_unstable();

        let mut got: Vec<usize> = tree.bounding_box(&min, &max).unwrap().into_iter().copied().collect();
        got.sort_unstable();
        assert_eq!(got, expected, "bounding_box mismatch dims={dims}");

        // Inverted box must return empty.
        assert!(tree.bounding_box(&max, &min).unwrap().is_empty());
    }
}

#[test]
fn empty_tree_and_degenerate_radii_and_nan_distance() {
    let empty: KdTree<f64, usize, [f64; 3]> = KdTree::new(3);
    assert!(
        empty
            .nearest(&[0.0, 0.0, 0.0], 5, &squared_euclidean)
            .unwrap()
            .is_empty()
    );
    assert!(
        empty
            .nearest_within_radius(&[0.0, 0.0, 0.0], 5, 1.0, &squared_euclidean)
            .unwrap()
            .is_empty()
    );
    assert!(
        empty
            .within(&[0.0, 0.0, 0.0], 1.0, &squared_euclidean)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        empty.within_count(&[0.0, 0.0, 0.0], 1.0, &squared_euclidean).unwrap(),
        0
    );
    assert!(
        empty
            .iter_nearest(&[0.0, 0.0, 0.0], &squared_euclidean)
            .unwrap()
            .next()
            .is_none()
    );
    assert!(
        empty
            .bounding_box(&[-1.0, -1.0, -1.0], &[1.0, 1.0, 1.0])
            .unwrap()
            .is_empty()
    );

    let mut tree = KdTree::with_capacity(2, 2);
    for i in 0..10 {
        tree.add([i as f64, 0.0], i).unwrap();
    }

    // NaN and negative radii yield no matches for non-negative distances.
    for bad_radius in [f64::NAN, -1.0] {
        assert!(
            tree.nearest_within_radius(&[0.0, 0.0], 1, bad_radius, &squared_euclidean)
                .unwrap()
                .is_empty()
        );
        assert!(
            tree.nearest_within_radius(&[0.0, 0.0], 4, bad_radius, &squared_euclidean)
                .unwrap()
                .is_empty()
        );
        assert!(
            tree.within(&[0.0, 0.0], bad_radius, &squared_euclidean)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            tree.within_count(&[0.0, 0.0], bad_radius, &squared_euclidean).unwrap(),
            0
        );
        assert!(
            tree.iter_nearest_within_radius(&[0.0, 0.0], bad_radius, &squared_euclidean)
                .unwrap()
                .next()
                .is_none()
        );
        assert!(
            tree.iter_nearest_within_radius_mut(&[0.0, 0.0], bad_radius, &squared_euclidean)
                .unwrap()
                .next()
                .is_none()
        );
    }

    // Distance function returning NaN must not poison heap or panic.
    let nan_metric = |_: &[f64], _: &[f64]| f64::NAN;
    assert!(tree.nearest(&[0.0, 0.0], 1, &nan_metric).unwrap().is_empty());
    assert!(tree.nearest(&[0.0, 0.0], 4, &nan_metric).unwrap().is_empty());
    assert!(tree.within(&[0.0, 0.0], 10.0, &nan_metric).unwrap().is_empty());
    assert_eq!(tree.within_count(&[0.0, 0.0], 10.0, &nan_metric).unwrap(), 0);
    assert!(tree.iter_nearest(&[0.0, 0.0], &nan_metric).unwrap().next().is_none());
}

#[test]
fn zero_dimensional_tree_works() {
    let mut tree: KdTree<f64, usize, [f64; 0]> = KdTree::with_capacity(0, 2);
    tree.add([], 10).unwrap();
    tree.add([], 20).unwrap();
    tree.add([], 30).unwrap();
    assert_eq!(tree.size(), 3);
    assert_eq!(tree.nearest(&[], 2, &squared_euclidean).unwrap().len(), 2);
    assert_eq!(tree.within_count(&[], 0.0, &squared_euclidean).unwrap(), 3);
    assert_eq!(tree.bounding_box(&[], &[]).unwrap().len(), 3);
}

#[test]
fn equidistant_ties_and_empty_subtree_after_removal() {
    let mut tree = KdTree::with_capacity(2, 2);
    let ring = [
        ([1.0, 0.0], 1usize),
        ([-1.0, 0.0], 2),
        ([0.0, 1.0], 3),
        ([0.0, -1.0], 4),
        ([1.0, 0.0], 5),
        ([10.0, 10.0], 6),
        ([11.0, 11.0], 7),
    ];
    for &(p, id) in &ring {
        tree.add(p, id).unwrap();
    }

    for k in [1, 2, 4, 5] {
        let hits = tree.nearest(&[0.0, 0.0], k, &squared_euclidean).unwrap();
        assert_eq!(hits.len(), k);
        assert!(hits.iter().all(|&(d, _)| d == 1.0));
    }
    assert_eq!(tree.within_count(&[0.0, 0.0], 1.0, &squared_euclidean).unwrap(), 5);

    // Empty out the far subtree completely and verify queries still match.
    assert_eq!(tree.remove(&[10.0, 10.0], &6).unwrap(), 1);
    assert_eq!(tree.remove(&[11.0, 11.0], &7).unwrap(), 1);
    assert_eq!(tree.size(), 5);
    assert_eq!(tree.nearest(&[10.0, 10.0], 5, &squared_euclidean).unwrap().len(), 5);
    assert_eq!(tree.iter_nearest(&[10.0, 10.0], &squared_euclidean).unwrap().count(), 5);
    assert_eq!(tree.bounding_box(&[-2.0, -2.0], &[2.0, 2.0]).unwrap().len(), 5);
}

#[test]
fn deep_skewed_tree_exceeding_inline_stack_depth() {
    // Exponentially spaced coordinates force a chain of splits deeper than STACK_DEPTH (64).
    let n = 80usize;
    let mut tree = KdTree::with_capacity(2, 1);
    for i in 0..n {
        let x = 2.0_f64.powi(i as i32);
        tree.add([x, 0.0], i).unwrap();
    }

    let q = [0.0, 0.0];
    let nearest = tree.nearest(&q, 5, &squared_euclidean).unwrap();
    let ids: Vec<usize> = nearest.iter().map(|&(_, &id)| id).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);

    let nearest1 = tree.nearest(&q, 1, &squared_euclidean).unwrap();
    assert_eq!(nearest1, vec![(1.0, &0)]);

    let mut within_ids: Vec<usize> = tree
        .within(&q, 256.0, &squared_euclidean)
        .unwrap()
        .into_iter()
        .map(|(_, &id)| id)
        .collect();
    within_ids.sort_unstable();
    assert_eq!(within_ids, vec![0, 1, 2, 3, 4]);
    assert_eq!(tree.within_count(&q, 256.0, &squared_euclidean).unwrap(), 5);

    let mut bbox_ids: Vec<usize> = tree
        .bounding_box(&[0.0, -1.0], &[16.0, 1.0])
        .unwrap()
        .into_iter()
        .copied()
        .collect();
    bbox_ids.sort_unstable();
    assert_eq!(bbox_ids, vec![0, 1, 2, 3, 4]);
}

#[test]
fn squared_euclidean_matches_reference_across_dimensions() {
    let mut rng = Rng::new(9999);
    for dims in 0..=40 {
        let a: Vec<f64> = (0..dims).map(|_| rng.next_f64() * 10.0 - 5.0).collect();
        let b: Vec<f64> = (0..dims).map(|_| rng.next_f64() * 10.0 - 5.0).collect();
        let reference: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .fold(0.0, |acc, v| acc + v);
        let got = squared_euclidean(&a, &b);
        if dims <= 3 {
            assert_eq!(got.to_bits(), reference.to_bits(), "dims={dims}");
        } else {
            let ulps = got.to_bits().abs_diff(reference.to_bits());
            assert!(ulps <= 16, "dims={dims} ulps={ulps} got={got} ref={reference}");
        }

        // Exact integer coordinates must agree bit-for-bit across every dimension.
        let ai: Vec<f64> = (0..dims).map(|i| i as f64).collect();
        let bi: Vec<f64> = (0..dims).map(|i| (i * 2) as f64).collect();
        let ref_i: f64 = ai
            .iter()
            .zip(&bi)
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .fold(0.0, |acc, v| acc + v);
        assert_eq!(
            squared_euclidean(&ai, &bi).to_bits(),
            ref_i.to_bits(),
            "int dims={dims}"
        );
    }
}
