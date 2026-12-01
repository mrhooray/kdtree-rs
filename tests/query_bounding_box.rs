use kdtree::KdTree;

#[test]
fn bounding_box_returns_all_points_in_range() {
    let mut tree = KdTree::with_capacity(2, 2);
    for i in 0..10 {
        for j in 0..10 {
            let id = i.to_string() + &j.to_string();
            tree.add([i as f64, j as f64], id).unwrap();
        }
    }

    let within: Vec<String> = tree
        .bounding_box(&[4.0, 4.0], &[6.0, 6.0])
        .unwrap()
        .iter()
        .cloned()
        .cloned()
        .collect();
    assert_eq!(within.len(), 9);
    assert!(within.contains(&String::from("44")));
    assert!(within.contains(&String::from("45")));
    assert!(within.contains(&String::from("46")));
    assert!(within.contains(&String::from("54")));
    assert!(within.contains(&String::from("55")));
    assert!(within.contains(&String::from("56")));
    assert!(within.contains(&String::from("64")));
    assert!(within.contains(&String::from("65")));
    assert!(within.contains(&String::from("66")));
}

#[test]
fn bounding_box_consistent_after_min_bounds_expansion() {
    let mut tree = KdTree::with_capacity(2, 2);
    // Split occurs with min_bounds[0] == 1.0 and max_bounds[0] == 1.0 + f32::EPSILON,
    // so split_value == 1.0 == min_bounds[0] routes the two 1.0 points into the left child.
    tree.add([1.0_f32, 0.0], "a").unwrap();
    tree.add([1.0_f32, 0.0], "b").unwrap();
    tree.add([1.0_f32 + f32::EPSILON, 0.0], "c").unwrap();
    // Subsequent insertion below split_value expands min_bounds[0] to 0.0;
    // the split routing predicate must remain consistent with the original split.
    tree.add([0.0_f32, 0.0], "d").unwrap();

    let mut at_split: Vec<&str> = tree
        .bounding_box(&[1.0_f32, 0.0], &[1.0_f32, 0.0])
        .unwrap()
        .into_iter()
        .copied()
        .collect();
    at_split.sort();
    assert_eq!(at_split, vec!["a", "b"]);

    let mut all: Vec<&str> = tree
        .bounding_box(&[0.0_f32, 0.0], &[2.0_f32, 0.0])
        .unwrap()
        .into_iter()
        .copied()
        .collect();
    all.sort();
    assert_eq!(all, vec!["a", "b", "c", "d"]);
}
