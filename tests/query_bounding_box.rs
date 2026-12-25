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
fn bounding_box_finds_split_points_after_minimum_expands() {
    let mut tree = KdTree::with_capacity(1, 2);
    // The midpoint rounds down to 1.0, so both duplicates land on the left.
    tree.add([1.0_f32], "a").unwrap();
    tree.add([1.0_f32], "b").unwrap();
    tree.add([1.0 + f32::EPSILON], "c").unwrap();
    tree.add([0.0], "d").unwrap();

    let mut at_split = tree.bounding_box(&[1.0], &[1.0]).unwrap();
    at_split.sort_unstable();
    assert_eq!(at_split, [&"a", &"b"]);

    tree.add([1.0], "e").unwrap();
    let mut at_split = tree.bounding_box(&[1.0], &[1.0]).unwrap();
    at_split.sort_unstable();
    assert_eq!(at_split, [&"a", &"b", &"e"]);

    let mut all = tree.bounding_box(&[0.0], &[2.0]).unwrap();
    all.sort_unstable();
    assert_eq!(all, [&"a", &"b", &"c", &"d", &"e"]);
}
