#[cfg(feature = "serialize")]
mod serialization_tests {
    use kdtree::KdTree;

    #[test]
    fn empty_tree() {
        let kdtree = KdTree::<f64, String, [f64; 2]>::new(2);

        let serialized = serde_json::to_string(&kdtree).unwrap();
        let deserialized_tree: KdTree<f64, String, [f64; 2]> = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized_tree.size(), 0);
    }

    #[test]
    fn tree_with_one_element() {
        let mut kdtree = KdTree::<f64, String, [f64; 2]>::new(2);
        kdtree.add([0.0, 0.0], "test point".to_string()).unwrap();

        let serialized = serde_json::to_string(&kdtree).unwrap();
        let deserialized_tree: KdTree<f64, String, [f64; 2]> = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized_tree.size(), 1);
    }

    #[test]
    fn malformed_child_bounds_use_zip_semantics() {
        // A deserialized tree may carry child bounds shorter than the point length.
        // The query must not panic and must match the clamp-over-zip behavior.
        // Use a length-tolerant closure equivalent to squared_euclidean without its debug
        // length assertion, which master also trips on malformed bounds.
        let distance = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .fold(0.0, |acc, d| acc + d)
        };

        let mut tree = KdTree::with_capacity(8, 1);
        tree.add([0.0_f64; 8], 0_u64).unwrap();
        tree.add([10.0_f64; 8], 1_u64).unwrap();
        let mut value = serde_json::to_value(&tree).unwrap();
        // children[1] is the far child for a query near the origin.
        value["node"]["Stem"]["children"][1]["bounds"] = serde_json::json!([]);
        let malformed: KdTree<f64, u64, [f64; 8]> = serde_json::from_value(value).unwrap();
        let got: Vec<(f64, u64)> = malformed
            .nearest(&[0.0_f64; 8], 2, &distance)
            .unwrap()
            .into_iter()
            .map(|(d, v)| (d, *v))
            .collect();
        assert_eq!(got, [(0.0, 0), (800.0, 1)]);
        assert_eq!(malformed.within_count(&[0.0_f64; 8], 800.0, &distance).unwrap(), 2);

        let mut tree = KdTree::with_capacity(3, 1);
        tree.add([0.0_f64; 3], 0_u64).unwrap();
        tree.add([10.0_f64; 3], 1_u64).unwrap();
        let mut value = serde_json::to_value(&tree).unwrap();
        value["node"]["Stem"]["children"][1]["bounds"] = serde_json::json!([[0.0, 0.0]]);
        let malformed: KdTree<f64, u64, [f64; 3]> = serde_json::from_value(value).unwrap();
        let got: Vec<(f64, u64)> = malformed
            .nearest(&[0.0_f64; 3], 2, &distance)
            .unwrap()
            .into_iter()
            .map(|(d, v)| (d, *v))
            .collect();
        assert_eq!(got, [(0.0, 0), (300.0, 1)]);
        assert_eq!(malformed.within(&[0.0_f64; 3], 0.0, &distance).unwrap().len(), 1);
    }

    #[test]
    fn split_tree_preserves_boundary_points_and_removal() {
        let mut tree = KdTree::with_capacity(1, 1);
        tree.add([1.0_f32], 1_u8).unwrap();
        tree.add([1.0 + f32::EPSILON], 2).unwrap();
        tree.add([0.0], 3).unwrap();

        let serialized = serde_json::to_string(&tree).unwrap();
        let mut restored: KdTree<f32, u8, [f32; 1]> = serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored.bounding_box(&[1.0], &[1.0]).unwrap(), [&1]);
        assert_eq!(restored.remove(&[1.0], &1).unwrap(), 1);
        assert_eq!(restored.size(), 2);
    }
}
