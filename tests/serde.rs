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
