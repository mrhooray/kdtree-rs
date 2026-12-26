use kdtree::distance::squared_euclidean;
use kdtree::{ErrorKind, KdTree};

#[test]
fn zero_capacity_tree_rejects_insertions() {
    let mut tree: KdTree<f64, i32, [f64; 2]> = KdTree::with_capacity(2, 0);
    assert_eq!(tree.add([0.0, 0.0], 1), Err(ErrorKind::ZeroCapacity));
    assert_eq!(tree.size(), 0);
    assert!(tree.nearest(&[0.0, 0.0], 1, &squared_euclidean).unwrap().is_empty());
}

#[test]
fn removal_preserves_other_values_at_the_same_point() {
    let mut tree = KdTree::with_capacity(2, 1);
    for x in [0.0, 1.0, 2.0] {
        for value in [1, 1, 2] {
            tree.add([x, x], value).unwrap();
        }
    }
    assert_eq!(tree.size(), 9);
    let point = [1.0, 1.0];
    assert_eq!(tree.remove(&point, &1).unwrap(), 2);
    assert_eq!(tree.remove(&point, &1).unwrap(), 0);
    assert_eq!(tree.size(), 7);
    assert_eq!(tree.bounding_box(&point, &point).unwrap(), [&2]);
    assert_eq!(tree.remove(&point, &2).unwrap(), 1);
    assert_eq!(tree.within_count(&point, 0.0, &squared_euclidean).unwrap(), 0);
    tree.add(point, 3).unwrap();
    assert_eq!(tree.nearest(&point, 1, &squared_euclidean).unwrap(), [(0.0, &3)]);
}

#[test]
fn cloning_preserves_existing_data() {
    let mut original: KdTree<f64, i32, [f64; 2]> = KdTree::new(2);
    original.add([0.0, 0.0], 1).unwrap();
    original.add([1.0, 1.0], 2).unwrap();

    let mut cloned = original.clone();
    cloned.add([2.0, 2.0], 3).unwrap();

    assert_eq!(original.size(), 2);
    assert_eq!(cloned.size(), 3);
}

#[test]
fn splitting_handles_extreme_bounds() {
    let mut tree = KdTree::with_capacity(1, 1);
    tree.add([f64::MIN], 1).unwrap();
    tree.add([f64::MAX], 2).unwrap();
    assert_eq!(tree.bounding_box(&[0.0], &[f64::MAX]).unwrap(), [&2]);
    // Values that previously exposed floating-point edge cases.
    let cases = [
        (0.47945351705599926, 0.479_453_517_055_999_3),
        (-0.479_453_517_055_999_3, -0.47945351705599926),
    ];

    for (low, high) in cases {
        let mut tree = KdTree::with_capacity(1, 2);
        tree.add([low], ()).unwrap();
        tree.add([high], ()).unwrap();
        tree.add([low], ()).unwrap();
        tree.add([high], ()).unwrap();
        assert_eq!(tree.remove(&[low], &()).unwrap(), 2);
        assert_eq!(tree.remove(&[low], &()).unwrap(), 0);
        assert_eq!(tree.size(), 2);
        assert_eq!(tree.bounding_box(&[high], &[high]).unwrap().len(), 2);
    }
}
