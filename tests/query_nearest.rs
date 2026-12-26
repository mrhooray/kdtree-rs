mod common;

use common::{POINT_A, POINT_B, POINTS, basic_tree};
use kdtree::distance::squared_euclidean;
use kdtree::{ErrorKind, KdTree};

fn assert_ordered_usize(results: Vec<(f64, &usize)>, expected: &[(f64, usize)]) {
    assert_eq!(results.into_iter().map(|(d, v)| (d, *v)).collect::<Vec<_>>(), expected);
}

#[test]
fn nearest_queries_match_expected() {
    assert_nearest_queries(basic_tree());
}

#[test]
fn nearest_supports_vec_points() {
    let mut tree = KdTree::with_capacity(2, 2);
    for (point, value) in POINTS {
        tree.add(point.to_vec(), value).unwrap();
    }
    assert_nearest_queries(tree);
}

fn assert_nearest_queries<U: AsRef<[f64]>>(tree: KdTree<f64, usize, U>) {
    assert_eq!(tree.size(), 4);

    assert_ordered_usize(tree.nearest(&POINT_A.0, 0, &squared_euclidean).unwrap(), &[]);
    assert_ordered_usize(tree.nearest(&POINT_A.0, 1, &squared_euclidean).unwrap(), &[(0f64, 0)]);
    assert_ordered_usize(
        tree.nearest(&POINT_A.0, 2, &squared_euclidean).unwrap(),
        &[(0f64, 0), (2f64, 1)],
    );
    assert_ordered_usize(
        tree.nearest(&POINT_A.0, 3, &squared_euclidean).unwrap(),
        &[(0f64, 0), (2f64, 1), (8f64, 2)],
    );
    assert_ordered_usize(
        tree.nearest(&POINT_A.0, 4, &squared_euclidean).unwrap(),
        &[(0f64, 0), (2f64, 1), (8f64, 2), (18f64, 3)],
    );
    assert_ordered_usize(
        tree.nearest(&POINT_A.0, 5, &squared_euclidean).unwrap(),
        &[(0f64, 0), (2f64, 1), (8f64, 2), (18f64, 3)],
    );
    assert_ordered_usize(
        tree.nearest(&POINT_B.0, 4, &squared_euclidean).unwrap(),
        &[(0f64, 1), (2f64, 0), (2f64, 2), (8f64, 3)],
    );
}

#[test]
fn iter_nearest_matches_batch() {
    let tree = basic_tree();
    let collected: Vec<_> = tree.iter_nearest(&POINT_A.0, &squared_euclidean).unwrap().collect();
    assert_ordered_usize(collected, &[(0f64, 0), (2f64, 1), (8f64, 2), (18f64, 3)]);
}

#[test]
fn iter_nearest_mut_applies_updates() {
    let mut tree = basic_tree();
    let (dist, value) = tree
        .iter_nearest_mut(&POINT_A.0, &squared_euclidean)
        .unwrap()
        .next()
        .unwrap();
    assert_eq!(dist, 0f64);
    *value = 10;

    let collected: Vec<_> = tree.iter_nearest(&POINT_A.0, &squared_euclidean).unwrap().collect();
    assert_ordered_usize(collected, &[(0f64, 10), (2f64, 1), (8f64, 2), (18f64, 3)]);
}

#[test]
fn nearest_includes_points_at_radius() {
    let tree = basic_tree();
    let bounded = tree
        .nearest_within_radius(&POINT_A.0, 4, 2.0, &squared_euclidean)
        .unwrap();
    assert_ordered_usize(bounded, &[(0.0, 0), (2.0, 1)]);
}

#[test]
fn nearest_within_radius_respects_limit() {
    let tree = basic_tree();
    let filtered = tree
        .nearest_within_radius(&POINT_A.0, 4, 1.5, &squared_euclidean)
        .unwrap();
    assert_eq!(filtered, vec![(0f64, &0)]);
}

#[test]
fn nearest_within_radius_returns_empty_for_zero_k() {
    let tree = basic_tree();
    let filtered = tree
        .nearest_within_radius(&POINT_A.0, 0, 1.5, &squared_euclidean)
        .unwrap();
    assert!(filtered.is_empty());
}

#[test]
fn iter_nearest_within_radius_collects_results() {
    let tree = basic_tree();
    let collected: Vec<_> = tree
        .iter_nearest_within_radius(&POINT_B.0, 3.0, &squared_euclidean)
        .unwrap()
        .collect();
    assert_ordered_usize(collected, &[(0f64, 1), (2f64, 0), (2f64, 2)]);
}

#[test]
fn iter_nearest_within_radius_mut_changes_only_within_radius() {
    let mut tree = basic_tree();
    {
        let mut iter = tree
            .iter_nearest_within_radius_mut(&POINT_A.0, 0.5, &squared_euclidean)
            .unwrap();
        let (dist, value) = iter.next().unwrap();
        assert_eq!(dist, 0f64);
        *value = 42;
        assert!(iter.next().is_none());
    }
    let collected = tree.nearest(&POINT_A.0, 2, &squared_euclidean).unwrap();
    assert_eq!(collected[0], (0f64, &42));
    assert_eq!(collected[1], (2f64, &1));
}

#[test]
fn bounded_queries_match_linear_scan_across_subtrees() {
    let points = [[-6., 1.], [3., 2.], [-1., 0.], [1., 3.], [0., -2.], [4., 4.], [2., 1.]];
    let mut tree = KdTree::with_capacity(2, 1);
    for (id, point) in points.iter().enumerate() {
        tree.add(*point, id).unwrap();
    }

    let query = [0.0, 0.0];
    for radius in [0.0, 1.0, 10.0, 40.0] {
        let mut expected: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(id, p)| (squared_euclidean(&query, p), id))
            .filter(|&(dist, _)| dist <= radius)
            .collect();
        expected.sort_by(|a, b| f64::total_cmp(&a.0, &b.0));

        for k in [0, 1, 3, 10] {
            let hits = tree
                .nearest_within_radius(&query, k, radius, &squared_euclidean)
                .unwrap();
            assert_ordered_usize(hits, &expected[..k.min(expected.len())]);
        }
        let iter = tree
            .iter_nearest_within_radius(&query, radius, &squared_euclidean)
            .unwrap();
        assert_ordered_usize(iter.collect(), &expected);
        let iter = tree
            .iter_nearest_within_radius_mut(&query, radius, &squared_euclidean)
            .unwrap();
        assert_ordered_usize(iter.map(|(dist, id)| (dist, &*id)).collect(), &expected);
        let mut hits = tree.within(&query, radius, &squared_euclidean).unwrap();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_ordered_usize(hits, &expected);
        assert_eq!(
            tree.within_count(&query, radius, &squared_euclidean).unwrap(),
            expected.len()
        );
    }
}

#[test]
fn handles_wrong_dimension() {
    let point = ([0f64], 0f64);
    let mut tree = KdTree::with_capacity(2, 1);

    assert_eq!(tree.add(&point.0, point.1), Err(ErrorKind::WrongDimension));
    assert_eq!(
        tree.nearest(&point.0, 1, &squared_euclidean),
        Err(ErrorKind::WrongDimension)
    );
}

#[test]
fn handles_non_finite_coordinate() {
    let point_a = ([f64::NAN, f64::NAN], 0f64);
    let point_b = ([f64::INFINITY, f64::INFINITY], 0f64);
    let mut tree = KdTree::with_capacity(2, 1);

    assert_eq!(tree.add(&point_a.0, point_a.1), Err(ErrorKind::NonFiniteCoordinate));
    assert_eq!(tree.add(&point_b.0, point_b.1), Err(ErrorKind::NonFiniteCoordinate));
    assert_eq!(
        tree.nearest(&point_a.0, 1, &squared_euclidean),
        Err(ErrorKind::NonFiniteCoordinate)
    );
    assert_eq!(
        tree.nearest(&point_b.0, 1, &squared_euclidean),
        Err(ErrorKind::NonFiniteCoordinate)
    );
}

#[test]
fn handles_pending_order() {
    let item1 = ([0f64], 1);
    let item2 = ([100f64], 2);
    let item3 = ([45f64], 3);
    let item4 = ([55f64], 4);

    let mut tree = KdTree::with_capacity(1, 2);
    tree.add(&item1.0, item1.1).unwrap();
    tree.add(&item2.0, item2.1).unwrap();
    tree.add(&item3.0, item3.1).unwrap();
    tree.add(&item4.0, item4.1).unwrap();

    assert_ordered_usize(
        tree.nearest(&[50f64], 2, &squared_euclidean).unwrap(),
        &[(25f64, 3), (25f64, 4)],
    );
}
