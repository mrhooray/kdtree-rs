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
    fn legacy_tree_finds_point_at_inclusive_split() {
        let serialized = r#"{
            "dimensions":1, "capacity":1, "size":2,
            "min_bounds":[1.0], "max_bounds":[1.0000001],
            "split_dimension":0, "split_value":1.0, "points":null, "bucket":null,
            "left":{
                "dimensions":1, "capacity":1, "size":1,
                "min_bounds":[1.0], "max_bounds":[1.0],
                "left":null, "right":null, "split_dimension":null, "split_value":null,
                "points":[[1.0]], "bucket":[1]
            },
            "right":{
                "dimensions":1, "capacity":1, "size":1,
                "min_bounds":[1.0000001], "max_bounds":[1.0000001],
                "left":null, "right":null, "split_dimension":null, "split_value":null,
                "points":[[1.0000001]], "bucket":[2]
            }
        }"#;
        let tree: KdTree<f32, u8, [f32; 1]> = serde_json::from_str(serialized).unwrap();
        assert_eq!(tree.bounding_box(&[1.0], &[1.0]).unwrap(), [&1]);
    }
}
